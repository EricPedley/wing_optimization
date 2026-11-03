#pragma once
// On-board FPV cameras, alongside the LOS view (loscam.h).  V cycles
// LOS -> forward FPV -> 45 deg down FPV -> downward FPV.
//
// The lens is a 147 deg diagonal FOV, rendered as an ordinary rectilinear
// perspective, so it is stretched toward the corners rather than barrel
// distorted like a real FPV camera.  Mounts are in the sim body frame (x port,
// y dorsal, z nose), placed just outside the body mesh's bounds so the near
// plane never cuts into the airframe.

#include <cmath>
#include <raylib.h>
#include <raymath.h>

enum ViewMode { VIEW_LOS = 0, VIEW_FPV_FWD, VIEW_FPV_45, VIEW_FPV_DOWN, VIEW_COUNT };
static const char* viewName[VIEW_COUNT] = {"line of sight", "FPV forward",
                                           "FPV 45 deg down", "FPV down"};

constexpr float kFpvDiagFovDeg = 147.0f;
constexpr float kFpvNearPlane = 0.01f;   // m; the airframe is centimetres away

// raylib's fovy is vertical: the half-diagonal's tangent, scaled to the height
inline float fovyFromDiagonal(float diagDeg, float w, float h) {
  const float t = tanf(0.5f * diagDeg * DEG2RAD) * h / sqrtf(w * w + h * h);
  return 2.0f * atanf(t) * RAD2DEG;
}

struct FpvMount { Vector3 at, look, up; };   // sim body frame

// Forward: at the nose, looking along it, dorsal up.  45 deg: at the nose,
// tilted halfway from forward toward the belly.  Down: under the belly at the
// CG, looking down, nose at the top of the image.
inline FpvMount fpvMount(ViewMode v, const BoundingBox& body) {
  const float gap = 0.005f, s = sqrtf(0.5f);
  if (v == VIEW_FPV_DOWN)
    return {{0.0f, body.min.y - gap, 0.0f}, {0, -1, 0}, {0, 0, 1}};
  if (v == VIEW_FPV_45)
    return {{0.0f, 0.0f, body.max.z + gap}, {0, -s, s}, {0, s, s}};
  return {{0.0f, 0.0f, body.max.z + gap}, {0, 0, 1}, {0, 1, 0}};
}

inline void fpvCamera(Camera3D& cam, const Matrix& body, const FpvMount& m,
                      float w, float h) {
  const Vector3 o = Vector3Transform({0, 0, 0}, body);
  cam.position = Vector3Transform(m.at, body);
  cam.target = Vector3Transform(Vector3Add(m.at, m.look), body);
  cam.up = Vector3Subtract(Vector3Transform(m.up, body), o);
  cam.fovy = fovyFromDiagonal(kFpvDiagFovDeg, w, h);
  cam.projection = CAMERA_PERSPECTIVE;
}
