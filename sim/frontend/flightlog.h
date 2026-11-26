#pragma once
// Per-flight logging.  Each arm gets a folder under sim/logs/:
//   fc.bbl     Betaflight's own blackbox (SITL SERIAL device; the path is
//              handed over in SIMITL_BLACKBOX_PATH before the FC arms)
//   truth.bin  the sim's ground truth at every 1 ms physics step
// and on disarm (or exit) sim/bbl2mcap.py merges them into flight.mcap for
// Foxglove.  Both logs share the FC clock: the blackbox "time" field is the
// SITL's micros, and every truth row carries the same clock.
//
// truth.bin: one JSON header line ({"columns": [...], "fc_us0": ...,
// "wall_start": ...}), then little-endian float32 rows.

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>
#include <filesystem>

#include "simitl.h"
#include "sim/state.h"

#ifndef WINGSIM_REPO_ROOT          // set by CMakeLists.txt
#define WINGSIM_REPO_ROOT "../.."
#endif

struct FlightLog {
  std::string root;           // sim/logs
  std::string next;           // folder the FC's next log goes to
  std::string current;        // folder of the flight in progress
  std::string wing;           // which wing model is flying (front end's label)
  FILE* truth = nullptr;
  uint64_t fcUs0 = 0;
  bool wasArmed = false;
  bool pendingRename = false;   // armed, waiting for the FC to open fc.bbl
  std::string stamp;
  std::vector<float> row;

  static const std::vector<const char*>& columns() {
    static const std::vector<const char*> c = {
      "t",                                    // s since arm (FC clock)
      "pos_x", "pos_y", "pos_z",              // sim world: x launch heading, y up, z right (m)
      "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22",  // body->world rows
      "vel_x", "vel_y", "vel_z",              // world, m/s
      "omega_x", "omega_y", "omega_z",        // world, rad/s
      "airspeed", "alpha", "beta",            // m/s, deg, deg
      "aero_fx", "aero_fy", "aero_fz",        // aero frame (x fwd, y right, z down), N
      "aero_mx", "aero_my", "aero_mz",        // strip aero moment about CG, N m
      "prop_mx", "prop_my", "prop_mz",        // thrust arms + reaction + gyro, N m
      "elevon_mx", "elevon_my", "elevon_mz",  // the elevons' share of aero_m*, N m
      "thrust_r", "thrust_l", "rpm_r", "rpm_l",
      "elevon_l", "elevon_r",                 // deg
      "motor_out_0", "motor_out_1",
      "stalled_l", "stalled_r", "num_strips",
      "vbat",
      "rc0", "rc1", "rc2", "rc3", "rc4", "rc5", "rc6", "rc7",
      "fc_gyro_0", "fc_gyro_1", "fc_gyro_2",
      "fc_pidsum_0", "fc_pidsum_1", "fc_pidsum_2",
      "fc_att_roll", "fc_att_pitch", "fc_att_yaw",
      "held", "crashed",
    };
    return c;
  }

  // root: sim/logs (created).  Points the FC at the first flight's folder.
  void init(const std::string& logRoot) {
    std::error_code ec;
    std::filesystem::create_directories(logRoot, ec);
    root = std::filesystem::absolute(logRoot, ec).lexically_normal().string();
    prepareNext();
  }

  void prepareNext() {
    next = root + "/.next";
    std::error_code ec;
    std::filesystem::remove_all(next, ec);
    std::filesystem::create_directories(next, ec);
    setenv("SIMITL_BLACKBOX_PATH", (next + "/fc.bbl").c_str(), 1);
  }

  // once per physics step, after simitl_update
  void step(const StateInput& in, const StateOutput& o,
            bool held, bool crashed) {
    const bool armed = o.armed != 0;
    if (armed && !wasArmed) begin(o);
    if (!armed && wasArmed) end();
    wasArmed = armed;
    if (pendingRename && std::filesystem::exists(next + "/fc.bbl")) nameFlight();
    if (!truth) return;

    row.clear();
    auto put = [&](double v) { row.push_back((float)v); };
    put((double)(o.fcMicros - fcUs0) * 1e-6);
    put(in.position.x); put(in.position.y); put(in.position.z);
    for (int i = 0; i < 3; i++) {
      put(in.rotation[i].x); put(in.rotation[i].y); put(in.rotation[i].z);
    }
    put(o.linearVelocity.x); put(o.linearVelocity.y); put(o.linearVelocity.z);
    put(o.angularVelocity.x); put(o.angularVelocity.y); put(o.angularVelocity.z);
    put(o.airspeed); put(o.alphaDeg); put(o.betaDeg);
    for (int k = 0; k < 3; k++) put(o.aeroForce[k]);
    for (int k = 0; k < 3; k++) put(o.aeroMoment[k]);
    for (int k = 0; k < 3; k++) put(o.propMoment[k]);
    for (int k = 0; k < 3; k++) put(o.elevonMoment[k]);
    put(o.thrustN[0]); put(o.thrustN[1]); put(o.motorRpm[0]); put(o.motorRpm[1]);
    put(o.elevonDeg[0]); put(o.elevonDeg[1]);
    put(o.motorOutput[0]); put(o.motorOutput[1]);
    put(o.stalledStrips[0]); put(o.stalledStrips[1]); put(o.numStrips);
    put(o.batteryVoltage);
    for (int i = 0; i < 8; i++) put(in.rcData[i]);
    for (int k = 0; k < 3; k++) put(o.fcGyro[k]);
    for (int k = 0; k < 3; k++) put(o.fcPidSum[k]);
    for (int k = 0; k < 3; k++) put(o.fcAttitude[k]);
    put(held ? 1.0 : 0.0); put(crashed ? 1.0 : 0.0);
    fwrite(row.data(), sizeof(float), row.size(), truth);
  }

  // closes the flight in progress (exit while armed); converts it
  void close() { if (truth) end(); }

 private:
  // The FC opens .next/fc.bbl a few ms after it arms, so the folder keeps
  // that name until the file exists; then it is renamed for the flight (open
  // files follow the rename) and the FC is pointed at a fresh .next.
  void nameFlight() {
    std::string dst = root + "/" + stamp;
    for (int k = 1; std::filesystem::exists(dst); k++)
      dst = root + "/" + stamp + "_" + std::to_string(k);
    std::error_code ec;
    std::filesystem::rename(next, dst, ec);
    pendingRename = false;
    if (ec) {   // keep logging in .next; do not clear it under the open files
      fprintf(stderr, "flight log: %s\n", ec.message().c_str());
      return;
    }
    current = dst;
    prepareNext();
    printf("logging flight to %s\n", current.c_str());
  }

  void begin(const StateOutput& o) {
    char buf[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(buf, sizeof buf, "%Y%m%d_%H%M%S", std::localtime(&now));
    stamp = buf;
    current = next;
    pendingRename = true;

    fcUs0 = o.fcMicros;
    truth = fopen((current + "/truth.bin").c_str(), "wb");
    if (!truth) { fprintf(stderr, "flight log: cannot write %s\n", current.c_str()); return; }
    std::string hdr = "{\"columns\": [";
    const auto& c = columns();
    for (size_t i = 0; i < c.size(); i++)
      hdr += std::string(i ? ", \"" : "\"") + c[i] + "\"";
    hdr += "], \"fc_us0\": " + std::to_string(fcUs0)
         + ", \"wall_start\": " + std::to_string((long long)now)
         + ", \"wing\": \"" + wing + "\"}\n";
    fputs(hdr.c_str(), truth);
  }

  void end() {
    if (truth) { fclose(truth); truth = nullptr; }
    if (pendingRename) nameFlight();   // the FC never opened a log
    if (current.empty()) return;
    // the converter waits for Betaflight to finish and close fc.bbl
    // --no-project: bbl2mcap needs only numpy and foxglove, not the project's
    // optimizer stack (jax, CUDA, ...), which `uv run` would otherwise install
    const std::string cmd = "cd \"" WINGSIM_REPO_ROOT "\" && uv run --no-project --with numpy "
        "--with foxglove-sdk python -m "
        "sim.bbl2mcap \"" + current + "\" --wait > \"" + current + "/convert.log\" 2>&1 &";
    if (std::system(cmd.c_str()) != 0)
      fprintf(stderr, "flight log: could not start the converter\n");
    current.clear();
  }
};
