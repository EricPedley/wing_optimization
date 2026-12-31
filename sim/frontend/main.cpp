// Tailsitter LOS flight sim front end.
// raylib rendering + SDL2 joystick, driving the in-process SimITL library
// (Betaflight SITL + TailsitterPhysics) exactly like the headless runner.

#include <cstdio>
#include <cstring>
#include <string>
#include <filesystem>
#include <algorithm>
#include <vector>
#include <cmath>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <raylib.h>
#include <raymath.h>
#include <SDL2/SDL.h>

#include "simitl.h"
#include "sim/state.h"
#include "util/vector_math.h"
#include "json.h"
#include "wingcfg.h"
#include "wingmesh.h"
#include "input.h"
#include "loscam.h"
#include "fpvcam.h"
#include "skybox.h"
#include "terrain.h"
#include "scenery.h"
#include "obstacles.h"
#include "flightlog.h"
#include <rlgl.h>

using namespace SimITL;

// -- file locations ----------------------------------------------------------
// Defaults are under the repo's sim/ folder, baked in at build time, so the
// binary runs from any working directory.  Paths given on the command line
// are taken as typed (relative to where you run it).
#ifndef WINGSIM_SIM_DIR             // set by CMakeLists.txt
#define WINGSIM_SIM_DIR ".."
#endif
static const std::string kSimDir = WINGSIM_SIM_DIR;
static std::string simPath(const std::string& rel) { return kSimDir + "/" + rel; }

// --wing takes a path, or the name of a sim/wings/*.json ("pod_abs")
static std::string resolveWing(const std::string& w) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(w, ec)) return w;
  const std::string named = simPath("wings/" + w + ".json");
  if (std::filesystem::is_regular_file(named, ec)) return named;
  fprintf(stderr, "no wing \"%s\": not a file, and no %s\navailable wings:",
          w.c_str(), named.c_str());
  std::vector<std::string> names;
  for (const auto& e : std::filesystem::directory_iterator(simPath("wings"), ec))
    if (e.path().extension() == ".json") names.push_back(e.path().stem().string());
  std::sort(names.begin(), names.end());
  for (const auto& n : names) fprintf(stderr, " %s", n.c_str());
  fprintf(stderr, "\n");
  exit(2);
}

// A wing with its own Betaflight config keeps it beside its json
// (sim/wings/pod_abs.json -> pod_abs.bin); empty if it has none.
static std::string ownEeprom(const std::string& wingJson) {
  std::filesystem::path p(wingJson);
  p.replace_extension(".bin");
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec) ? p.string() : std::string();
}

static bool samePath(const std::string& a, const std::string& b) {
  std::error_code ec;
  return !a.empty() && !b.empty() && std::filesystem::equivalent(a, b, ec);
}

// -- attitude helpers --------------------------------------------------------
// in.rotation rows-of-columns: columns are sim body axes in world coords.

// level flight, nose along +x world
static void levelAttitude(Vec3F rot[3]) {
  // aero level fwd: x_a=(1,0,0) y_a=(0,0,1) z_a=(0,-1,0)
  // sim axes: x_s=-y_a=(0,0,-1) y_s=-z_a=(0,1,0) z_s=x_a=(1,0,0)
  // columns => rows: [[0,0,1],[0,1,0],[-1,0,0]]
  rot[0] = { 0.0f, 0.0f, 1.0f};
  rot[1] = { 0.0f, 1.0f, 0.0f};
  rot[2] = {-1.0f, 0.0f, 0.0f};
}
// nose-up hover attitude (same as the headless runner's)
static void hoverAttitude(Vec3F rot[3]) {
  rot[0] = { 1.0f, 0.0f, 0.0f};
  rot[1] = { 0.0f, 0.0f, 1.0f};
  rot[2] = { 0.0f,-1.0f, 0.0f};
}

// motor output (0..1) above which a held aircraft is let go: idle is 0.055
// (motor_idle 5.5 %), so this is a few percent of real throttle
constexpr float kReleaseMotorOutput = 0.10f;

enum Preset { P_HAND = 0, P_HOVER, P_CRUISE, P_COUNT };
static const char* presetName[P_COUNT] = {"hand launch", "hover", "cruise"};

static void applyPreset(StateInput& in, int p) {
  in.position = {0, 0, 0};
  in.angularVelocity = {0, 0, 0};
  in.linearVelocity = {0, 0, 0};
  switch (p) {
  case P_HAND:
    in.position = {4.0f, 2.0f, 0.0f};
    in.linearVelocity = {9.0f, 0.0f, 0.0f};
    levelAttitude(in.rotation);
    break;
  case P_HOVER:
    in.position = {5.0f, 4.0f, 0.0f};
    hoverAttitude(in.rotation);
    break;
  case P_CRUISE:
    in.position = {-30.0f, 25.0f, 0.0f};
    in.linearVelocity = {15.0f, 0.0f, 0.0f};
    levelAttitude(in.rotation);
    break;
  }
}

// -- scene ------------------------------------------------------------------

static void drawGround() {
  DrawPlane({0, 0, 0}, {2000, 2000}, Color{52, 120, 52, 255});
  for (int i = -200; i <= 200; i += 5) {
    DrawLine3D({(float)i, 0.01f, -200}, {(float)i, 0.01f, 200},
               Color{45, 100, 45, 255});
    DrawLine3D({-200, 0.01f, (float)i}, {200, 0.01f, (float)i},
               Color{45, 100, 45, 255});
  }
}

static void drawShadow(const Vec3F& pos, float span, float groundY) {
  const float a = fminf(0.4f, 2.0f / fmaxf(pos.y - groundY, 0.3f));
  DrawCylinder({pos.x, groundY + 0.05f, pos.z}, span * 0.4f, span * 0.4f, 0.01f, 16,
               Fade(BLACK, a));
}

// "Windowed fullscreen": a fullscreen window at the desktop's own resolution,
// so the video mode never changes, but the window manager knows it is
// fullscreen (panels and docks stay behind it).  F11 goes back to a window.
static void toggleWindowedFullscreen() {
  if (!IsWindowFullscreen()) {
    const int mon = GetCurrentMonitor();
    SetWindowSize(GetMonitorWidth(mon), GetMonitorHeight(mon));
    ToggleFullscreen();
  } else {
    ToggleFullscreen();
    SetWindowSize(1280, 720);
  }
}

// -- wing selector -----------------------------------------------------------
// The wing the sim starts with (--wing), then every sim/wings/*.json: design
// variants of the same airframe (see sim/wing_variants.py).  A variant's
// optional "label" names it on the HUD.  --wing-filter keeps only the wings
// whose file name contains it, for flying a set against each other.

struct WingChoice { std::string label, path; };

static std::string wingLabel(const std::string& path, const char* fallback) {
  auto j = json::parseFile(path);
  return j.has("label") ? j.get("label").asString() : std::string(fallback);
}

static std::vector<WingChoice> findWings(const std::string& first, const std::string& dir,
                                         const std::string& filter) {
  std::vector<WingChoice> w{{wingLabel(first, "as built"), first}};
  std::vector<std::string> more;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec))
    if (e.path().extension() == ".json"
        && e.path().stem().string().find(filter) != std::string::npos)
      more.push_back(e.path().string());
  std::sort(more.begin(), more.end());
  for (const auto& m : more)
    if (!std::filesystem::equivalent(m, first, ec))
      w.push_back({wingLabel(m, std::filesystem::path(m).stem().c_str()), m});
  return w;
}

// -- RNN policy course ---------------------------------------------------------
// The mission the RNN firmware's eeprom carries, as sim/rl/puffer/wingsim_rnn.py
// writes it beside the eeprom: drawn as the gates in order, a line through
// them, and the sphere around the start the policy engages in.

struct RnnCourse {
  std::vector<Vector3> wp;
  float engageRadius = 8.0f;
  bool load(const std::string& path) {
    auto j = json::parseFile(path);
    for (const auto& p : j.get("waypoints").elements)
      if (p.elements.size() == 3)
        wp.push_back({(float)p.elements[0].asNumber(), (float)p.elements[1].asNumber(),
                      (float)p.elements[2].asNumber()});
    engageRadius = (float)j.get("engageRadius").asNumber(8.0);
    return !wp.empty();
  }
  // unit spheres on the GPU (after the window opens): one draw call a
  // marker, not raylib's immediate-mode DrawSphere's few thousand vertices
  Model ball{}, cage{};
  void upload() {
    if (wp.empty()) return;
    ball = LoadModelFromMesh(GenMeshSphere(1.0f, 10, 12));
    cage = LoadModelFromMesh(GenMeshSphere(1.0f, 8, 16));
  }
  void unload() {
    if (wp.empty()) return;
    UnloadModel(ball);
    UnloadModel(cage);
  }
  // next: the gate the policy is flying to (-1: not engaged on the lap)
  void draw(int next) const {
    if (wp.empty()) return;
    for (size_t i = 0; i + 1 < wp.size(); i++)
      DrawLine3D(wp[i], wp[i + 1], Color{255, 220, 60, 200});
    for (size_t i = 1; i < wp.size(); i++)
      DrawModel(ball, wp[i], (int)i == next ? 0.6f : 0.3f,
                (int)i == next ? Color{255, 60, 40, 255} : Color{255, 200, 40, 255});
    DrawModel(ball, wp[0], 0.5f, Color{60, 220, 255, 255});
    // (firmware that starts the lap from anywhere on the field: no sphere to fly into)
    if (engageRadius < 100.0f) DrawModelWires(cage, wp[0], engageRadius, Color{60, 220, 255, 90});
  }
};

// Betaflight's DEBUG_RNN slot 4 (rnn_policy.c engagement): active + 10 settled
// + 100 INS phase + 1000 task (0 waypoints, 1 acro, 2 return to home)
struct RnnState {
  int active, settled, phase, task;
  explicit RnnState(float d4) {
    const int v = (int)lrintf(d4);
    active = v % 10; settled = (v / 10) % 10; phase = (v / 100) % 10; task = (v / 1000) % 10;
  }
};

// -- main --------------------------------------------------------------------

int main(int argc, char** argv) {
  std::string wingPath = simPath("as_built.json");
  // empty = the wing's own <name>.bin if it has one, else sim/wing.bin
  // (built by sim/load_cli.py)
  std::string eeprom;
  bool eepromGiven = false;
  std::string calPath = simPath("frontend/calib.json");
  std::string wingFilter;
  std::string assetDir = simPath("assets");
  // equirectangular photo sphere from the pilot spot; see skybox.h
  std::string skyPath = simPath("assets/sky/placeholder_equirect.png");
  // --site NAME: a site built by sim/site_build.py in sim/assets/sites/NAME;
  // without it, the default site in sim/assets/terrain (sim/terrain.py)
  std::string siteName;
  bool skyGiven = false, terrainGiven = false;
  float skyHeading = 0.0f;
  // low-poly ground mesh from sim/terrain.py (USGS 3DEP elevation)
  std::string terrainPath = simPath("assets/terrain/local.bin");
  int preset = P_HAND;
  bool perfLog = false;   // --perf: print frame timing once a second
  bool vsync = true;      // --no-vsync: draw as fast as it can (the headroom, with --perf)
  int startView = 0;      // --view N: 1 LOS, 2 FPV forward, 3 FPV 45 deg, 4 FPV down
  std::string shotPath;   // --screenshot FILE: save a frame after 6 s and quit
  // one folder per armed flight: blackbox + sim truth -> flight.mcap
  std::string logDir = simPath("logs");
  // --rnn: the recurrent policy in the firmware runs (SimITL's RNN_POLICY=1:
  // its INS and the emulated u-blox M10); --no-gps: never a fix;
  // --course FILE: the mission to draw (sim/rl/puffer/wingsim_rnn.py)
  // --rth M: the firmware has RNN RTH on ch8, hovering M metres above home (its rnn_rth_alt)
  bool rnn = false, noGps = false;
  float rthAlt = 0.0f;
  std::string coursePath;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto val = [&](const char* n) {
      if (i + 1 >= argc) { fprintf(stderr, "--%s needs a value\n", n); exit(2); }
      return std::string(argv[++i]);
    };
    if (a == "--wing") wingPath = resolveWing(val("wing"));
    else if (a == "--wing-filter") wingFilter = val("wing-filter");
    else if (a == "--eeprom") { eeprom = val("eeprom"); eepromGiven = true; }
    else if (a == "--cal") calPath = val("cal");
    else if (a == "--preset")   // 1-based, same as the 1/2/3 keys
      preset = std::min(std::max(std::stoi(val("preset")) - 1, 0), P_COUNT - 1);
    else if (a == "--assets") assetDir = val("assets");
    else if (a == "--site") siteName = val("site");
    else if (a == "--sky") { skyPath = val("sky"); skyGiven = true; }
    else if (a == "--sky-heading") skyHeading = std::stof(val("sky-heading"));
    else if (a == "--no-sky") { skyPath.clear(); skyGiven = true; }
    else if (a == "--terrain") { terrainPath = val("terrain"); terrainGiven = true; }
    else if (a == "--no-terrain") { terrainPath.clear(); terrainGiven = true; }
    else if (a == "--logs") logDir = val("logs");
    else if (a == "--no-log") logDir.clear();
    else if (a == "--perf") perfLog = true;
    else if (a == "--no-vsync") vsync = false;
    else if (a == "--rnn") rnn = true;
    else if (a == "--no-gps") noGps = true;
    else if (a == "--course") coursePath = val("course");
    else if (a == "--rth") rthAlt = std::stof(val("rth"));
    else if (a == "--view")
      startView = std::min(std::max(std::stoi(val("view")) - 1, 0), (int)VIEW_COUNT - 1);
    else if (a == "--screenshot") shotPath = val("screenshot");
    else if (a == "--listaxes") {
      SDL_Init(SDL_INIT_JOYSTICK);
      const int n = SDL_NumJoysticks();
      printf("%d joystick(s)\n", n);
      for (int k = 0; k < n; k++) {
        SDL_Joystick* j = SDL_JoystickOpen(k);
        printf("%d: %s axes=%d\n", k, SDL_JoystickName(j),
               SDL_JoystickNumAxes(j));
        for (int i = 0; i < 300; i++) {
          SDL_JoystickUpdate();
          SDL_Delay(15);
          printf("  ");
          for (int ax = 0; ax < SDL_JoystickNumAxes(j); ax++)
            printf("[%d]=%+.2f ", ax, SDL_JoystickGetAxis(j, ax) / 32767.0f);
          printf("\r"); fflush(stdout);
        }
        printf("\n");
      }
      return 0;
    }
  }

  std::string siteDir = simPath("assets/terrain");
  if (!siteName.empty()) {
    siteDir = simPath("assets/sites/" + siteName);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(siteDir + "/site.json", ec)) {
      fprintf(stderr, "no site \"%s\" (%s/site.json); built sites:", siteName.c_str(),
              siteDir.c_str());
      for (const auto& e : std::filesystem::directory_iterator(simPath("assets/sites"), ec))
        if (std::filesystem::is_regular_file(e.path() / "site.json", ec))
          fprintf(stderr, " %s", e.path().filename().c_str());
      fprintf(stderr, "\n(build one with: uv run --no-project --with numpy --with pillow "
                      "python -m sim.site_build <name>)\n");
      return 2;
    }
    if (!skyGiven) skyPath = siteDir + "/sky.png";
    if (!terrainGiven) terrainPath = siteDir + "/local.bin";
    printf("site: %s\n", siteDir.c_str());
  }

  // ---- sim init -------------------------------------------------------------
  StateInit si{};
  loadWingConfigInto(wingPath, si);
  if (!eepromGiven) {
    eeprom = ownEeprom(wingPath);
    if (eeprom.empty()) eeprom = simPath("wing.bin");
  }
  const std::string eepromSource = eeprom;   // what Betaflight boots on, for M
  if (!eeprom.empty()) {
    printf("wing: %s\nBetaflight config: %s\n", wingPath.c_str(), eeprom.c_str());
    // Betaflight writes its eeprom file on save; fly on a copy so the
    // verified config in the repo never changes underneath us.
    const std::string runtime = simPath("frontend/wing_runtime.bin");
    std::error_code ec;
    std::filesystem::copy_file(eeprom, runtime,
        std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
      fprintf(stderr, "cannot read eeprom %s: %s\n", eeprom.c_str(),
              ec.message().c_str());
      return 1;
    }
    eeprom = runtime;
    std::fill(si.eepromName, si.eepromName + 512, 0);
    memcpy(si.eepromName, eeprom.c_str(), std::min(eeprom.size(), (size_t)511));
  }
  WingGeom wg = loadWingGeom(wingPath);
  const std::vector<WingChoice> wings = findWings(wingPath, simPath("wings"), wingFilter);
  size_t wingIdx = 0;
  // before simitl_init: the FC reads the blackbox path when it arms
  FlightLog flog;
  if (!logDir.empty()) flog.init(logDir);
  flog.wing = wings[wingIdx].label;
  // (read by SimITL's Betaflight glue on its first steps)
  if (rnn) setenv("RNN_POLICY", "1", 1);
  if (noGps) setenv("SIM_GPS_OFF", "1", 1);
  RnnCourse course;
  if (!coursePath.empty() && !course.load(coursePath)) {
    fprintf(stderr, "no waypoints in course %s\n", coursePath.c_str());
    return 2;
  }
  simitl_init(si);

  StateInput in{};
  in.delta = 0.001f;
  in.vbat = 4.2f;

  // ---- input ------------------------------------------------------------------
  SDL_Init(SDL_INIT_JOYSTICK | SDL_INIT_GAMECONTROLLER);
  SDL_Joystick* joy = nullptr;
  if (SDL_NumJoysticks() > 0) {
    joy = SDL_JoystickOpen(0);
    printf("joystick: %s (%d axes)\n", SDL_JoystickName(joy),
           SDL_JoystickNumAxes(joy));
  } else {
    printf("no joystick - keyboard: arrows pitch/roll, W/S throttle, "
           "A/D yaw, space = ch5 switch, E/F = ch6/ch7 3-position, G = ch8\n");
  }
  // radio = receiver: channels pass straight through to Betaflight
  InputMap imap;
  if (imap.load(calPath)) printf("channel calibration: %s\n", calPath.c_str());
  KeyboardRadio kbRadio;

  // ---- window -----------------------------------------------------------------
  // windowed fullscreen from creation: size 0 = the desktop's resolution, so
  // no video-mode change (a toggle sent before the first map is ignored by
  // some window managers)
  SetConfigFlags(FLAG_MSAA_4X_HINT | (vsync ? FLAG_VSYNC_HINT : 0) | FLAG_FULLSCREEN_MODE);
  InitWindow(0, 0, "wingsim - tailsitter LOS");
  HideCursor();   // over the window only; the wheel still zooms
  SetTargetFPS(vsync ? 120 : 0);
  // the terrain mesh reaches ~1.7 km (diagonal); raylib's default far plane is 1 km
  constexpr double kFarPlane = 5000.0;
  rlSetClipPlanes(0.1, kFarPlane);

  Camera3D cam{};
  cam.up = {0, 1, 0};
  cam.projection = CAMERA_PERSPECTIVE;
  LosCamera loscam;
  ViewMode view = (ViewMode)startView;
  if (view != VIEW_LOS) rlSetClipPlanes(kFpvNearPlane, kFarPlane);

  // ---- aircraft model -----------------------------------------------------------
  const Vector3 sun = sunDirection(siteLaunchHeading(siteDir + "/site.json"));
  GroundPhoto photo;
  {
    auto sj = json::parseFile(siteDir + "/site.json");
    if (sj.has("groundImage")) {
      photo.path = siteDir + "/" + sj.get("groundImage").asString();
      photo.x0 = (float)sj.get("groundX0").asNumber(0.0);
      photo.z0 = (float)sj.get("groundZ0").asNumber(0.0);
      photo.size = (float)sj.get("groundSize").asNumber(0.0);
    }
  }
  Terrain terrain;
  if (!terrainPath.empty() && !terrain.load(terrainPath, sun, photo))
    fprintf(stderr, "terrain %s not loaded; using flat ground\n", terrainPath.c_str());

  Runway runway;
  Scenery scenery;
  if (terrain.loaded) {
    runway.load(siteDir + "/features.json", terrain);
    if (!scenery.load(siteDir + "/scenery.bin"))
      fprintf(stderr, "no scenery.bin (houses, power lines, lights): "
                      "run sim/setup.sh\n");
  }

  // trees, fences, backstops, buildings (sites built by sim/site_build.py)
  Obstacles obstacles;
  if (obstacles.load(siteDir + "/obstacles.bin"))
    printf("obstacles: %zu trees, %zu fence panels, %zu buildings\n",
           obstacles.ell.size(), obstacles.walls.size(), obstacles.prisms.size());

  Skybox sky;
  if (!skyPath.empty() && !sky.load(skyPath, skyHeading))
    fprintf(stderr, "sky image %s not loaded; using the plain ground\n",
            skyPath.c_str());

  const Shader aircraftShader = loadAircraftShader(sun);   // survives wing switches
  AircraftModels aircraft;
  if (!loadAircraft(assetDir, wg, aircraftShader, aircraft)) return 1;

  // props: blades + a blur disc that fades in with rpm, and the motor bells,
  // placed at the wing's own motor stations (rebuilt on a wing switch)
  PropModels props = loadProps(wg);

  RenderTexture2D pip = LoadRenderTexture(1, 1);   // sized on first use
  course.upload();

  bool crashed = false;
  bool showHelp = true;
  float wingMsgTimer = 0.0f;   // "disarm to switch wings" notice
  float tuneMsgTimer = 0.0f;   // "this wing has its own tune" notice
  std::string tuneMsg;

  // Launch hold: after a (re)launch the aircraft stays at the preset pose,
  // as if held in the hand, until Betaflight is armed and driving the motors
  // above idle.  Then it is let go with the preset's launch velocity.  This
  // watches Betaflight's outputs, not particular RC channels.
  bool held = true;
  Vec3F launchVel{0.0f, 0.0f, 0.0f};
  auto launch = [&]() {
    applyPreset(in, preset);
    in.position.y += terrain.heightAt(in.position.x, in.position.z);   // presets are AGL
    launchVel = in.linearVelocity;
    in.linearVelocity = {0.0f, 0.0f, 0.0f};
    in.angularVelocity = {0.0f, 0.0f, 0.0f};
    held = true;
    crashed = false;
    loscam.reset(cam, {in.position.x, in.position.y, in.position.z});
    // fresh pack: SimITL's Repair refills the battery (and cools the motors)
    simitl_command(CommandType::Repair);
  };
  launch();
  StateInput vs = in;   // the render thread's copy of the sim's state, per frame
  Vector3 home{};       // where it was last armed: the FC takes home there
  bool homeSet = false, wasArmed = false;

  // ---- the physics thread ------------------------------------------------------
  // SimITL steps (1 ms each) in a thread of its own, paced to the wall clock,
  // so the physics and the drawing run side by side instead of adding up.
  // Everything the two share -- in, held, crashed, launchVel, the flight log
  // and every simitl_* call -- is under simMx; the render thread copies what
  // it draws once a frame.
  std::mutex simMx;
  std::atomic<bool> simRun{true};
  StateOutput simOut = simitl_get_state();   // the latest step's output
  double simBusy = 0.0;                      // s spent stepping since the last frame
  int simDropped = 0;                        // backlogs dropped (slower than real time)
  auto stepOnce = [&]() {
    const float h = in.delta;
    simitl_update(in);
    const StateOutput o = simitl_get_state();
    if (held && o.armed &&
        fmaxf(o.motorOutput[0], o.motorOutput[1]) > kReleaseMotorOutput) {
      held = false;
      in.linearVelocity = launchVel;
    } else if (crashed || held) {
      // frozen (on the ground, or in the hand); the FC keeps running
      in.angularVelocity = {0.0f, 0.0f, 0.0f};
      in.linearVelocity = {0.0f, 0.0f, 0.0f};
    } else {
      const quat q{o.orientation.x, o.orientation.y,
                   o.orientation.z, o.orientation.w};
      copy(in.rotation, quat_to_mat3(q));
      in.angularVelocity = o.angularVelocity;
      in.linearVelocity  = o.linearVelocity;
      in.position.x += o.linearVelocity.x * h;
      in.position.y += o.linearVelocity.y * h;
      in.position.z += o.linearVelocity.z * h;
      // the ground and the obstacles, every step
      if (in.position.y < terrain.heightAt(in.position.x, in.position.z) + 0.05f
          || obstacles.hit(in.position.x, in.position.y, in.position.z))
        crashed = true;
    }
    if (!logDir.empty()) flog.step(in, o, held, crashed);
    simOut = o;
  };
  std::thread simThread([&]() {
    using clk = std::chrono::steady_clock;
    const double h = in.delta;
    const auto t0 = clk::now();
    double simT = 0.0;   // s of sim time stepped
    while (simRun.load(std::memory_order_relaxed)) {
      const double wall = std::chrono::duration<double>(clk::now() - t0).count();
      if (simT + h > wall) {
        std::this_thread::sleep_for(std::chrono::duration<double>(simT + h - wall));
        continue;
      }
      std::lock_guard<std::mutex> g(simMx);
      // more than 0.1 s behind: this machine cannot run the sim in real time.
      // Drop the backlog (the sim runs slow-motion) rather than race to catch up.
      if (wall - simT > 0.1) { simT = wall - h; simDropped++; }
      const auto b0 = clk::now();
      // a few steps per lock, so the render thread never waits long for it
      for (int k = 0; k < 4 && simT + h <= wall; k++, simT += h) stepOnce();
      simBusy += std::chrono::duration<double>(clk::now() - b0).count();
    }
  });
  float propAngle[2] = {0, 0};
  // frame timing, averaged over ~0.5 s for the HUD (and --perf)
  double tSimAcc = 0, tDrawAcc = 0, tFrameAcc = 0, tPrev = GetTime();
  int nAcc = 0, behindAcc = 0;
  float simMs = 0, drawMs = 0, frameMs = 0;
  bool simBehind = false;

  while (!WindowShouldClose()) {
    const float dt = fminf(GetFrameTime(), 0.05f);

    // ---- input --------------------------------------------------------------
    // The radio goes to Betaflight exactly as a receiver would deliver it.
    // Arming, boot grace and throttle-low checks are Betaflight's own; a
    // crash only freezes the airframe, it does not touch the sticks.
    SDL_JoystickUpdate();
    float rc[RC_CHANNELS];
    if (joy) imap.fillRc(joy, rc);
    else     kbRadio.fillRc(rc, dt);
    {
      int p = -1;
      if (IsKeyPressed(KEY_ONE))   p = P_HAND;
      if (IsKeyPressed(KEY_TWO))   p = P_HOVER;
      if (IsKeyPressed(KEY_THREE)) p = P_CRUISE;
      if (IsKeyPressed(KEY_R))     p = preset;
      if (p >= 0) {
        std::lock_guard<std::mutex> g(simMx);
        preset = p;
        launch();
      }
    }
    if (IsKeyPressed(KEY_H))     showHelp = !showHelp;
    if (IsKeyPressed(KEY_V)) {
      view = (ViewMode)((view + 1) % VIEW_COUNT);
      // FPV mounts sit millimetres off the airframe
      rlSetClipPlanes(view == VIEW_LOS ? 0.1 : kFpvNearPlane, kFarPlane);
      if (view == VIEW_LOS) loscam.reset(cam, {vs.position.x, vs.position.y, vs.position.z});
    }
    // next wing model: swaps the airframe physics in place (Betaflight keeps
    // running on the same config) and relaunches.  Disarmed only, so a
    // flight log is always one wing.
    if (IsKeyPressed(KEY_M) && wings.size() > 1) {
      std::lock_guard<std::mutex> g(simMx);
      if (simOut.armed) {
        wingMsgTimer = 2.0f;
      } else {
        wingIdx = (wingIdx + 1) % wings.size();
        StateInit next = si;
        loadWingConfigInto(wings[wingIdx].path, next);
        memcpy(next.eepromName, si.eepromName, sizeof(si.eepromName));   // the runtime copy
        si = next;
        simitl_reinit_physics(si);
        wg = loadWingGeom(wings[wingIdx].path);
        unloadAircraft(aircraft);                      // this wing's own model
        if (!loadAircraft(assetDir, wg, aircraftShader, aircraft)) std::_Exit(1);
        unloadProps(props);
        props = loadProps(wg);
        flog.wing = wings[wingIdx].label;
        printf("wing: %s (%s)\n", wings[wingIdx].label.c_str(), wings[wingIdx].path.c_str());
        // Betaflight cannot reload its config in-process: a wing with its
        // own tune flies here on the one the sim started with
        const std::string own = ownEeprom(wings[wingIdx].path);
        tuneMsgTimer = 0.0f;
        if (!own.empty() && !samePath(own, eepromSource)) {
          const std::string stem = std::filesystem::path(wings[wingIdx].path).stem().string();
          tuneMsg = "flying on the starting wing's Betaflight config, not " + stem
                  + "'s own tune. For that, restart: wingsim --wing " + stem;
          tuneMsgTimer = 6.0f;
          printf("%s\n", tuneMsg.c_str());
        }
        launch();
      }
    }
    wingMsgTimer = fmaxf(0.0f, wingMsgTimer - dt);
    tuneMsgTimer = fmaxf(0.0f, tuneMsgTimer - dt);
    if (IsKeyPressed(KEY_F11))   toggleWindowedFullscreen();
    if (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD))      loscam.zoomIn();
    if (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) loscam.zoomOut();
    const float wheel = GetMouseWheelMove();
    if (wheel > 0) loscam.zoomIn();
    if (wheel < 0) loscam.zoomOut();
    // ---- the physics thread's state, for this frame --------------------------
    StateOutput out;
    bool heldV, crashedV;
    {
      std::lock_guard<std::mutex> g(simMx);
      for (int i = 0; i < RC_CHANNELS; i++) in.rcData[i] = rc[i];
      vs = in;
      out = simOut;
      heldV = held;
      crashedV = crashed;
      tSimAcc += simBusy;
      simBusy = 0.0;
      behindAcc += simDropped;
      simDropped = 0;
    }
    for (int i = 0; i < 2; i++) {
      const int dir = (i == 0) ? 1 : -1;  // right +1 / left -1 (counter-rot.)
      propAngle[i] += out.motorRpm[i] * 2.0f * (float)M_PI / 60.0f * dt * dir;
    }
    if (out.armed && !wasArmed) {
      home = {vs.position.x, vs.position.y, vs.position.z};
      homeSet = true;
    }
    wasArmed = out.armed;
    const float groundY = terrain.heightAt(vs.position.x, vs.position.z);

    // ---- model transforms --------------------------------------------------------
    const Matrix bodyM = bodyMatrix(vs.rotation, vs.position);
    aircraft.body.transform = bodyM;
    aircraft.elevon[0].transform =
        elevonTransform(bodyM, wg.hingePtL, wg.hingeAxL, out.elevonDeg[0]);
    aircraft.elevon[1].transform =
        elevonTransform(bodyM, wg.hingePtR, wg.hingeAxR, out.elevonDeg[1]);
    for (int i = 0; i < 2; i++) {
      props.prop[i].transform =
          bodyChild(bodyM, props.at[i], MatrixRotateZ(propAngle[i]));
      props.blur[i].transform = props.prop[i].transform;
      props.motor[i].transform =
          bodyChild(bodyM, props.at[i], MatrixIdentity());
    }

    if (view == VIEW_LOS)
      loscam.update(cam, {vs.position.x, vs.position.y, vs.position.z}, dt);
    else
      fpvCamera(cam, bodyM, fpvMount(view, aircraft.bounds),
                (float)GetScreenWidth(), (float)GetScreenHeight());

    auto drawAircraft = [&]() {
      DrawModel(aircraft.body, {0, 0, 0}, 1.0f, WHITE);
      DrawModel(aircraft.elevon[0], {0, 0, 0}, 1.0f, WHITE);
      DrawModel(aircraft.elevon[1], {0, 0, 0}, 1.0f, WHITE);
    };

    // ---- draw ----------------------------------------------------------------------
    const double tDraw0 = GetTime();
    BeginDrawing();
    ClearBackground(Color{135, 175, 210, 255});

    BeginMode3D(cam);
    sky.draw(cam);
    // ground: the terrain mesh if there is one; else a photo sphere already
    // shows the ground; else the flat plane
    if (terrain.loaded) { terrain.draw(); runway.draw(); scenery.draw(); }
    else if (!sky.loaded) drawGround();
    drawShadow(vs.position, wg.span, groundY);
    drawAircraft();
    rlDisableBackfaceCulling();
    for (int i = 0; i < 2; i++) {
      DrawModel(props.motor[i], {0, 0, 0}, 1.0f, WHITE);
      // blades fade and a blur disc appears as the prop spins up; at full
      // rpm individual blades would only alias at the frame rate
      const float spin = fminf(1.0f, fabsf(out.motorRpm[i]) / 8000.0f);
      DrawModel(props.prop[i], {0, 0, 0}, 1.0f, Fade(WHITE, 1.0f - 0.75f * spin));
      if (spin > 0.05f)
        DrawModel(props.blur[i], {0, 0, 0}, 1.0f, Fade(WHITE, 0.35f * spin));
    }
    rlEnableBackfaceCulling();
    DrawCylinder({0, 0.85f, 0}, 0.25f, 0.2f, 1.7f, 12, DARKBLUE);
    {
      const RnnState rs(out.fcDebug[4]);
      course.draw(rnn && rs.active && rs.task == 0 ? (int)lrintf(out.fcDebug[5]) : -1);
      // home is where it was armed; the hover point is above it
      if (rthAlt > 0.0f && homeSet) {
        const Color hc = rs.active && rs.task == 2 ? Color{255, 60, 200, 255} : Color{255, 60, 200, 120};
        DrawLine3D(home, {home.x, home.y + rthAlt, home.z}, hc);
        DrawSphereWires({home.x, home.y + rthAlt, home.z}, 1.0f, 6, 8, hc);
      }
    }
    scenery.drawTranslucent();
    EndMode3D();

    // CRRCSim model-view window: same eye, aimed straight at the aircraft,
    // FOV just fitting it, 15 % of the screen, translucent white backdrop.
    // (CRRCSim puts it top-left; top-right here keeps it off the HUD text.)
    const float dist = Vector3Length(Vector3Subtract(
        {vs.position.x, vs.position.y, vs.position.z}, loscam.pilot));
    float insetFov = 0.0f;
    if (view == VIEW_LOS && loscam.modelView(dist, 0.5f * wg.span, insetFov)) {
      const int iw = (int)(GetScreenWidth() * LosCamera::kModelViewSize);
      const int ih = (int)(GetScreenHeight() * LosCamera::kModelViewSize);
      if (pip.texture.width != iw || pip.texture.height != ih) {
        UnloadRenderTexture(pip);
        pip = LoadRenderTexture(iw, ih);
      }
      BeginTextureMode(pip);
      ClearBackground(Color{255, 255, 255, 128});
      Camera3D camPip = cam;
      camPip.target = {vs.position.x, vs.position.y, vs.position.z};
      camPip.fovy = 2.0f * atanf(tanf(0.5f * insetFov * DEG2RAD)
                                 * (float)ih / (float)iw) * RAD2DEG;
      BeginMode3D(camPip);
      drawAircraft();
      EndMode3D();
      EndTextureMode();
      const float x = (float)(GetScreenWidth() - iw);
      DrawTextureRec(pip.texture, {0, 0, (float)iw, -(float)ih}, {x, 0.0f}, WHITE);
    }

    DrawFPS(10, 10);
    // (sim: the physics thread's stepping per frame, beside the drawing; draw:
    // the render thread's CPU, which includes waiting for vsync)
    DrawText(TextFormat("frame %.1f ms: sim %.1f, draw %.1f", frameMs, simMs, drawMs),
             100, 12, 16, simBehind ? ORANGE : WHITE);
    if (simBehind)
      DrawText("physics slower than real time on this machine (plug in the charger?)",
               420, 12, 16, ORANGE);
    DrawText(TextFormat("preset: %s   (1=hand 2=hover 3=cruise, R reset)   wing: %s%s   view: %s",
                        presetName[preset], wings[wingIdx].label.c_str(),
                        wings.size() > 1 ? "  (M to switch)" : "", viewName[view]),
             10, 34, 16, WHITE);
    if (wingMsgTimer > 0.0f)
      DrawText("disarm to switch wings", 320, 240, 24, ORANGE);
    if (tuneMsgTimer > 0.0f)
      DrawText(tuneMsg.c_str(), 10, 58, 20, ORANGE);
    // the loaded (terminal) voltage: what the motors and the FC see, not the
    // open-circuit voltage the pack recovers to at rest
    DrawText(TextFormat("armed:%d  batt(loaded):%.2fV  alt:%.1f  spd:%.1f m/s",
                        (int)out.armed, out.batteryVoltage,
                        vs.position.y,
                        Vector3Length({vs.linearVelocity.x,
                                       vs.linearVelocity.y,
                                       vs.linearVelocity.z})),
             10, 54, 16, WHITE);
    DrawText(TextFormat("elevL %+5.1f deg  elevR %+5.1f deg",
                        out.elevonDeg[0], out.elevonDeg[1]),
             10, 74, 14, LIGHTGRAY);
    // what Betaflight receives, and why it won't arm (0 = armable)
    DrawText(TextFormat("ch1-8 %+.2f %+.2f %+.2f %+.2f | %+.2f %+.2f %+.2f %+.2f"
                        "   arming disabled 0x%08x",
                        vs.rcData[0], vs.rcData[1], vs.rcData[2], vs.rcData[3],
                        vs.rcData[4], vs.rcData[5], vs.rcData[6], vs.rcData[7],
                        (unsigned)out.armingDisableFlags),
             10, 92, 14, YELLOW);
    if (rnn) {
      // the policy's state, and while the switch asks for it but it is off, why
      const RnnState rs(out.fcDebug[4]);
      static const char* phaseName[4] = {"gyro calibrating", "?", "finding heading (fly around)", "aligned"};
      const float sw = vs.rcData[5];
      const bool wantRth = rthAlt > 0.0f && vs.rcData[7] > 0.4f;   // over ch6
      const char* want = wantRth ? "RETURN HOME" : sw > 0.4f ? "WAYPOINTS" : (sw > -0.4f ? "ACRO" : "off");
      std::string line = TextFormat("RNN switch (%s): %s   policy: %s   INS: %s%s%s",
          rthAlt > 0.0f ? "ch6, ch8" : "ch6", want,
          rs.active ? (rs.task == 2 ? "RETURN HOME engaged" : rs.task == 1 ? "ACRO engaged" : "WAYPOINTS engaged") : "off",
          phaseName[std::min(rs.phase, 3)], rs.phase == 3 ? (rs.settled ? ", settled" : ", settling") : "",
          noGps ? "   (no GPS)" : "");
      Color c = rs.active ? GREEN : WHITE;
      if (!course.wp.empty()) {
        const Vector3 p{vs.position.x, vs.position.y, vs.position.z};
        const float d = Vector3Distance(p, course.wp[0]);
        line += TextFormat("   start %.0f m%s", d, d <= course.engageRadius ? " (in range)" : "");
      }
      if (rthAlt > 0.0f && homeSet)
        line += TextFormat("   home %.0f m away, %+.0f m up", hypotf(vs.position.x - home.x, vs.position.z - home.z),
                           vs.position.y - home.y);
      if (!rs.active && wantRth) {
        c = ORANGE;
        if (!out.armed) line += "  -- arm first";
        else if (rs.phase != 3) line += "  -- needs the INS aligned";
        else if (!rs.settled) line += "  -- needs the INS settled";
        else line += "  -- refused earlier: flip ch8 low and high again";
      } else if (!rs.active && sw > 0.4f) {
        c = ORANGE;
        if (rs.phase != 3) line += "  -- needs the INS aligned";
        else if (!rs.settled) line += "  -- needs the INS settled";
        else if (!course.wp.empty() && Vector3Distance({vs.position.x, vs.position.y, vs.position.z},
                                                       course.wp[0]) > course.engageRadius)
          line += "  -- fly into the start sphere, then flip ch6 low and high";
        else line += "  -- refused earlier: flip ch6 low and high again";
      } else if (!rs.active && sw > -0.4f) {
        c = ORANGE;
        line += out.armed ? "  -- flip ch6 low and back to engage" : "  -- arm first";
      }
      DrawText(line.c_str(), 10, 110, 16, c);
    }
    if (crashedV)
      DrawText("CRASHED - press 1/2/3 or R to relaunch", 320, 200, 30, RED);
    else if (heldV)
      DrawText(out.armed ? "HELD - add throttle to launch"
                         : "HELD - arm, then add throttle to launch",
               320, 200, 26, YELLOW);
    if (showHelp) {
      int y = GetScreenHeight() - 90;
      DrawText("keys: 1/2/3 launch presets  R reset  M wing  V view  H help  +/- zoom  F11 window", 10, y,
               14, WHITE); y += 18;
      DrawText(joy ? "joystick active"
                   : "keyboard: arrows pitch/roll, W/S thr, A/D yaw, SPACE ch5, E/F ch6/ch7 3-pos, G ch8",
               10, y, 14, WHITE);
    }
    tDrawAcc += GetTime() - tDraw0;   // CPU side only; GPU time lands in the swap
    EndDrawing();
    if (!shotPath.empty() && GetTime() > 6.0) {
      Image shot = LoadImageFromScreen();   // TakeScreenshot ignores directories
      ExportImage(shot, shotPath.c_str());
      UnloadImage(shot);
      printf("screenshot: %s\n", shotPath.c_str());
      break;
    }
    {
      const double t = GetTime();
      tFrameAcc += t - tPrev;
      tPrev = t;
      if (++nAcc >= 30 || tFrameAcc > 0.5) {
        simMs = float(1e3 * tSimAcc / nAcc);
        drawMs = float(1e3 * tDrawAcc / nAcc);
        frameMs = float(1e3 * tFrameAcc / nAcc);
        simBehind = behindAcc > 0;
        if (perfLog)
          printf("perf: %.0f fps  frame %.1f ms  sim %.1f ms  draw %.1f ms%s\n",
                 1e3 / frameMs, frameMs, simMs, drawMs, simBehind ? "  (sim behind)" : "");
        tSimAcc = tDrawAcc = tFrameAcc = 0; nAcc = behindAcc = 0;
      }
    }
  }

  simRun = false;
  simThread.join();
  flog.close();
  simitl_stop();
  UnloadRenderTexture(pip);
  course.unload();
  UnloadShader(aircraftShader);
  sky.unload();
  runway.unload();
  scenery.unload();
  terrain.unload();
  CloseWindow();
  if (joy) SDL_JoystickClose(joy);
  SDL_Quit();
  // Skip static destructors: SimITL's Sim singleton joins its websocket
  // thread there, which can sit in libwebsockets' poll() for up to ~30 s.
  fflush(stdout);
  fflush(stderr);
  std::_Exit(0);
}
