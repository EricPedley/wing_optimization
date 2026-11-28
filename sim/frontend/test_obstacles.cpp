// Crash checks against a site's obstacles.bin (sim/site_build.py):
//   test_obstacles sim/assets/sites/cherry_chase/obstacles.bin
#include <cmath>
#include <cstdio>
#include "obstacles.h"

static int fails = 0;
static void check(bool ok, const char* what) {
  printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) fails++;
}

int main(int argc, char** argv) {
  Obstacles o;
  if (argc < 2 || !o.load(argv[1])) { fprintf(stderr, "cannot load obstacles\n"); return 2; }
  check(!o.cyl.empty() && !o.walls.empty() && !o.prisms.empty(), "has trees, fences and buildings");

  const auto& t = o.ell[0];
  check(o.hit(t.x, t.y, t.z), "tree crown centre is a crash");
  check(!o.hit(t.x, t.y + t.rv * 1.2f, t.z), "just above the crown is free");
  const auto& c = o.cyl[0];
  check(o.hit(c.x, 0.5f * (c.y0 + c.y1), c.z), "tree trunk is a crash");

  const auto& w = o.walls[0];
  const float mx = 0.5f * (w.x0 + w.x1), mz = 0.5f * (w.z0 + w.z1);
  check(o.hit(mx, w.y1 - 0.3f, mz), "fence panel below its top rail is a crash");
  check(!o.hit(mx, w.y1 + 0.5f, mz), "half a metre above the fence is free");
  const float ux = w.x1 - w.x0, uz = w.z1 - w.z0, L = std::sqrt(ux * ux + uz * uz);
  check(!o.hit(mx - uz / L * 1.0f, w.y1 - 0.3f, mz + ux / L * 1.0f), "a metre beside the fence is free");

  const auto& p = o.prisms[0];
  float cx = 0, cz = 0;
  for (size_t i = 0; i < p.xz.size(); i += 2) { cx += p.xz[i]; cz += p.xz[i + 1]; }
  cx /= p.xz.size() / 2; cz /= p.xz.size() / 2;
  check(o.hit(cx, 0.5f * (p.y0 + p.y1), cz), "inside a building is a crash");
  check(!o.hit(cx, p.y1 + 1.0f, cz), "a metre above its roof is free");

  // the presets fly from in front of the pilot, over open field
  check(!o.hit(4, 2, 0) && !o.hit(5, 4, 0) && !o.hit(-30, 25, 0), "launch presets start clear");
  for (float x = 5; x <= 60; x += 5)
    if (o.hit(x, 3, 0)) { check(false, "open field ahead of the pilot at 3 m"); break; }
    else if (x == 60) check(true, "60 m of open field ahead of the pilot at 3 m");
  printf(fails ? "%d failed\n" : "all passed\n", fails);
  return fails ? 1 : 0;
}
