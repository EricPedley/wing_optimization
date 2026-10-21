// Headless check of the per-flight logging (flightlog.h): boots the SITL,
// arms, flies a few scripted stick inputs in cruise, disarms, and lets the
// FlightLog start sim/bbl2mcap.py exactly as the front end does.
//
//   ./build/test_flightlog --logs /tmp/wing_logs [--eeprom ../wing.bin]

#include <cstdio>
#include <cstring>
#include <string>
#include <filesystem>

#include "simitl.h"
#include "sim/state.h"
#include "util/vector_math.h"
#include "wingcfg.h"
#include "flightlog.h"

using namespace SimITL;

int main(int argc, char** argv) {
  std::string wingPath = "../as_built.json", eeprom = "../wing.bin", logDir = "../logs";
  std::string switchTo;   // --switch: swap to this wing before arming, as the M key does
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--logs") logDir = argv[i + 1];
    else if (a == "--eeprom") eeprom = argv[i + 1];
    else if (a == "--wing") wingPath = argv[i + 1];
    else if (a == "--switch") switchTo = argv[i + 1];
  }
  StateInit si{};
  loadWingConfigInto(wingPath, si);
  const std::string runtime = std::filesystem::temp_directory_path() / "test_flightlog_eeprom.bin";
  std::filesystem::copy_file(eeprom, runtime, std::filesystem::copy_options::overwrite_existing);
  std::fill(si.eepromName, si.eepromName + 512, 0);
  memcpy(si.eepromName, runtime.c_str(), std::min(runtime.size(), (size_t)511));

  FlightLog flog;
  flog.init(logDir);
  simitl_init(si);

  StateInput in{};
  in.delta = 0.001f;
  in.vbat = 4.2f;
  // level cruise, nose +x, 12 m/s, 50 m up
  in.rotation[0] = {0.0f, 0.0f, 1.0f};
  in.rotation[1] = {0.0f, 1.0f, 0.0f};
  in.rotation[2] = {-1.0f, 0.0f, 0.0f};
  in.position = {0.0f, 50.0f, 0.0f};

  bool wasArmed = false;
  flog.wing = "start";
  for (float t = 0.0f; t < 18.0f; t += in.delta) {
    if (!switchTo.empty() && t >= 3.0f && t < 3.0f + in.delta) {
      StateInit next = si;
      loadWingConfigInto(switchTo, next);
      memcpy(next.eepromName, si.eepromName, sizeof(si.eepromName));
      si = next;
      simitl_reinit_physics(si);
      simitl_command(CommandType::Repair);   // fresh pack, as the front end's launch()
      flog.wing = switchTo;
    }
    for (int i = 0; i < 8; i++) in.rcData[i] = 0.0f;
    in.rcData[2] = -1.0f;
    in.rcData[4] = (t >= 5.5f && t < 16.0f) ? 1.0f : -1.0f;      // arm, then disarm
    if (wasArmed && t < 16.0f) in.rcData[2] = -0.62f;             // ~cruise throttle
    if (t >= 8.0f && t < 8.4f) in.rcData[0] = 0.6f;               // roll stab
    if (t >= 10.0f && t < 10.4f) in.rcData[1] = -0.5f;            // pull
    if (t >= 12.0f && t < 12.3f) in.rcData[3] = 0.4f;             // yaw stab
    const bool held = t < 5.5f;
    if (held) {
      in.angularVelocity = {0.0f, 0.0f, 0.0f};
      in.linearVelocity = {12.0f, 0.0f, 0.0f};
    }
    simitl_update(in);
    const StateOutput o = simitl_get_state();
    if (o.armed) wasArmed = true;
    if (!held) {
      const quat q{o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w};
      copy(in.rotation, quat_to_mat3(q));
      in.angularVelocity = o.angularVelocity;
      in.linearVelocity = o.linearVelocity;
      in.position.x += o.linearVelocity.x * in.delta;
      in.position.y += o.linearVelocity.y * in.delta;
      in.position.z += o.linearVelocity.z * in.delta;
    }
    flog.step(in, o, held, false);
  }
  flog.close();
  simitl_stop();
  printf("armed during the run: %d\n", (int)wasArmed);
  // skip static destructors (SimITL's websocket thread join can stall ~30 s)
  fflush(stdout);
  std::_Exit(wasArmed ? 0 : 1);
}
