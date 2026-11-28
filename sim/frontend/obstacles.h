#pragma once
// What the aircraft crashes into besides the ground: trees, fences,
// backstops and buildings, from a site's obstacles.bin (sim/site_build.py).
// Sim axes (+x launch heading, +z pilot's right, +y up), metres.
//
//   int32 nCyl, nEll, nWall, nPrism
//   nCyl   x (x, z, y0, y1, r)                vertical cylinders (trunks)
//   nEll   x (x, y, z, rh, rv)                ellipsoids (tree crowns)
//   nWall  x (x0, z0, x1, z1, y0, y1, half)   thin walls (fences, backstops)
//   nPrism x (int32 n, y0, y1, n x (x, z))    extruded footprints (buildings)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct Obstacles {
  struct Cyl { float x, z, y0, y1, r; };
  struct Ell { float x, y, z, rh, rv; };
  struct Wall { float x0, z0, x1, z1, y0, y1, half; };
  struct Prism { float y0, y1; std::vector<float> xz; };
  std::vector<Cyl> cyl;
  std::vector<Ell> ell;
  std::vector<Wall> walls;
  std::vector<Prism> prisms;

  bool load(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    int32_t n[4];
    bool ok = fread(n, 4, 4, f) == 4 && n[0] >= 0 && n[1] >= 0 && n[2] >= 0 && n[3] >= 0;
    if (ok) {
      cyl.resize(n[0]); ell.resize(n[1]); walls.resize(n[2]);
      ok = fread(cyl.data(), sizeof(Cyl), cyl.size(), f) == cyl.size()
        && fread(ell.data(), sizeof(Ell), ell.size(), f) == ell.size()
        && fread(walls.data(), sizeof(Wall), walls.size(), f) == walls.size();
      for (int i = 0; ok && i < n[3]; i++) {
        int32_t k;
        Prism p;
        ok = fread(&k, 4, 1, f) == 1 && k >= 3 && fread(&p.y0, 4, 1, f) == 1
          && fread(&p.y1, 4, 1, f) == 1;
        if (ok) {
          p.xz.resize(2 * (size_t)k);
          ok = fread(p.xz.data(), 4, p.xz.size(), f) == p.xz.size();
          prisms.push_back(std::move(p));
        }
      }
    }
    fclose(f);
    if (!ok) { cyl.clear(); ell.clear(); walls.clear(); prisms.clear(); }
    return ok;
  }

  // is the point (the aircraft's CG) inside anything?
  bool hit(float x, float y, float z) const {
    for (const Cyl& c : cyl)
      if (y >= c.y0 && y <= c.y1 && (x - c.x) * (x - c.x) + (z - c.z) * (z - c.z) <= c.r * c.r)
        return true;
    for (const Ell& e : ell) {
      const float dx = (x - e.x) / e.rh, dy = (y - e.y) / e.rv, dz = (z - e.z) / e.rh;
      if (dx * dx + dy * dy + dz * dz <= 1.0f) return true;
    }
    for (const Wall& w : walls) {
      if (y < w.y0 || y > w.y1) continue;
      const float ux = w.x1 - w.x0, uz = w.z1 - w.z0;
      const float len2 = ux * ux + uz * uz;
      float t = len2 > 0 ? ((x - w.x0) * ux + (z - w.z0) * uz) / len2 : 0.0f;
      t = fminf(1.0f, fmaxf(0.0f, t));
      const float dx = x - (w.x0 + t * ux), dz = z - (w.z0 + t * uz);
      if (dx * dx + dz * dz <= w.half * w.half) return true;
    }
    for (const Prism& p : prisms) {
      if (y < p.y0 || y > p.y1) continue;
      bool in = false;
      const size_t k = p.xz.size() / 2;
      for (size_t i = 0, j = k - 1; i < k; j = i++) {
        const float xi = p.xz[2 * i], zi = p.xz[2 * i + 1];
        const float xj = p.xz[2 * j], zj = p.xz[2 * j + 1];
        if ((zi > z) != (zj > z) && x < xj + (z - zj) * (xi - xj) / (zi - zj)) in = !in;
      }
      if (in) return true;
    }
    return false;
  }
};
