# CFD of the airframe

Steady RANS (OpenFOAM v2406, simpleFoam, k-omega SST with Spalding wall functions) of the flown
airframe, `sim/wings/pod_abs_trim.json`, props off, at 11 m/s.  The aim is design-based aero
coefficients to compare `sim/wing_jax.py` against, and to use as its prior, alongside the
flight-data fit (`sim/sysid/`).

## Pipeline

| step | file | where |
|---|---|---|
| CAD of the airframe (the printed exterior) | `sim/wing_cad.py` | local |
| exterior surfaces in the aero body frame about the CG, elevons turned on their hinge | `sim/cfd/geometry.py` | local |
| meshes and runs, in priority order (`QUEUE`) | `sim/cfd/plan.py`, `sim/cfd/case.py` | local |
| the queue, one job at a time in docker (`opencfd/openfoam-default:2406`) | `sim/cfd/queue.py`, `sim/cfd/foam.sh` | host |
| forces -> coefficients, and the same flows through wing_jax | `sim/cfd/collect.py` | local |

```sh
uv run --with build123d --with shapely --with trimesh --with manifold3d \
    python -m sim.cfd.plan sim/wings/pod_abs_trim.json RUN_ROOT
rsync -a --exclude geometry/cad RUN_ROOT/ HOST:cfd/
ssh HOST 'cd cfd && nohup python3 queue.py QUEUE 12 > queue.log 2>&1 &'
rsync -a --include '*/' --include 'FLOW' --include 'MESH' --include 'DONE' --include '*.dat' \
    --exclude '*' HOST:cfd/ RUN_ROOT/
JAX_PLATFORMS=cpu uv run python -m sim.cfd.collect RUN_ROOT
```

Notes:

- **Frame:** body frame about the config's CG (x nose, y right wing, z belly): `wing_jax.forces_moments`'
  frame and point.  The flow direction is set by the freestream (freestream BCs on every face of a
  +-1.5 m cube), so one mesh serves every alpha and beta.
- **Elevons:** each is a separate patch, turned about the config's `hinge` line (the physics' hinge,
  the line wing_cad cuts the elevons on).  Positive is trailing edge down.
- **Coefficients:** wing_jax's reference area (the strips' area, S = 0.03014 m^2), span
  b = 0.2864 m, and c = S/b = 0.1052 m.  Lift and drag are wind-axis; Cl, Cm and Cn are body-axis
  roll, pitch and yaw.
- **Body:** the nose, body, wingtips, covers, motor mounts and motors, unioned into one closed
  surface.  The props are off.
- **Docker on the host:** the daemon is rootless, so the container runs as its root, which is the
  user on the host.  The image's entrypoint changes directory, so `queue.py` bypasses it and
  sources OpenFOAM's bashrc itself.
- **Low Reynolds number:** at 11 m/s, Re is about 75k on the mean chord.  A fully turbulent SST
  model misses laminar separation bubbles and transition: expect drag to be high, and lift and
  moment near stall to be uncertain.  Linear-range slopes and moments are what it is best at.

## Meshes

| level | base cell | surface level (cell size) | elevons | layers | cells | mesh time (12 cores) |
|---|---|---|---|---|---|---|
| coarse | 0.1 m | 6-7 (1.6-0.8 mm) | 7 (0.8 mm) | 3 | 0.83 M | 1.6 min |
| medium | 0.1 m | 7 (0.8 mm) | 7-8 | 3 | | |

Coarse mesh: 3 of 2.6 M faces are flagged skewed by checkMesh.  Layer coverage is 75 % on the body
and 87 % on the elevons.  simpleFoam takes about 0.9 s per iteration on 12 cores, and the forces
need several hundred iterations to settle.

## Log

- 2026-12-17 16:20: test run, coarse mesh, alpha 4, 300 iterations.  Not converged: the pitch
  moment still swings 4-10 mN m.  Lift is 0.89 N (CL about 0.40; the weight is 0.75 N), with a
  nose-up pitch moment.  The campaign runs 1000 iterations and averages the last 200.
- 2026-12-17 16:27: campaign started on Eros (`~/code/flap_simulation-wt/_shared/cfd_1216`), 27 jobs.
- 16:46: alpha 4, neutral elevons, 1000 iterations (18 min).  Converged: over the 100-iteration
  blocks from 300 on, the pitch moment holds at 7.0 +- 0.3 mN m and lift at 0.89 N.  Roll and yaw
  wander by about 0.5 mN m, the noise floor for the asymmetric cases.  CFD vs wing_jax: CL 0.394 vs
  0.547, CD 0.099 vs 0.097, Cm +0.030 vs +0.009.  CFD has less lift and more nose-up moment at
  neutral elevons, the direction the flight trim (+10 deg TE down) asks for.
- 16:50: queued three rate cases (SRFSimpleFoam, alpha 4): pull-up q = +5 and -5 rad/s, and roll
  about the flight path at p = 8 rad/s.  30 jobs in all, about 8.5 h.
- 17:20: alpha 0, 4, 8 done (neutral elevons, coarse mesh).  CFD Cm is nearly flat in alpha
  (+0.032, +0.030, +0.029): dCm/dCL = -0.012, a static margin of about +1.2 % of c, slightly
  stable.  wing_jax goes +0.0035, +0.0094, +0.0126: dCm/dCL = +0.035, about 3.5 % unstable.  CFD's
  lift slope is lower (CL 0.266, 0.394, 0.482 vs 0.343, 0.547, 0.605).  Both agree with the flight
  data: near-neutral pitch stability, and a nose-up Cm0 (about +0.03) that needs trailing-edge-down
  elevon to trim.  At alpha 8 the roll moment wanders (sd 1.6 mN m, mean Cl 0.004): asymmetric
  separation is starting.
- 18:30: alpha -4 and 12 neutral, and +10/+10 at alpha 2.  Cm(alpha) is strongly nonlinear:
  -0.004 at -4, then +0.032, +0.030, +0.029, +0.024 from 0 to 12.  So the airframe is unstable
  between -4 and 0 and neutral to slightly stable above.  +10 deg symmetric elevon at alpha 2: CL
  +0.14 (0.474 against about 0.33 neutral), but Cm hardly moves (+0.031 against about +0.031).
  Per patch: each elevon carries 0.06 N and -2.1 mN m (34 mm aft of the CG) as expected, but the
  body gains 0.22 N and +3 mN m (about 14 mm ahead of the CG), cancelling the elevons' pitch.
- 19:10: diagnostic runs keeping the wall fields (`sim/cfd/surface.py`; KEEP in a run directory).
  Reversed flow (fraction of the area):

  | case | body upper | body lower | elevon upper | elevon lower |
  |---|---|---|---|---|
  | alpha 4, elevons 0 | 10 % | 36 % | 0 % | 32-36 % |
  | alpha 2, elevons +10/+10 | 10 % | 14 % | 1 % | 59-63 % |

  The inboard panels (y 20-90 mm) separate on their **lower** surface at alpha 4, from about
  x = +25 mm back to the elevons (`separation_a4_d0.png`).  The inboard lower surface is strongly
  concave: the panels droop to +14 mm (belly side) at the inboard trailing edge (+14.5 deg twist at
  the break, root camber).  Deflecting the elevons down reattaches most of the body's lower surface
  (the 0.22 N "body" lift gain) but separates the elevons' own lower surface from the hinge line
  (`separation_a2_d10.png`).  So the elevon's net pitch power rests on separated flow at the hinge
  and on the inboard lower surface.  A fully turbulent coarse RANS predicts that poorly (hinge gap
  geometry, transition at Re 75k); treat the elevon pitch numbers as uncertain.  The separation on
  that concave lower surface is plausibly real at this Reynolds number, though, and wing_jax's
  attached-flow strips can't represent it.
- 20:00: differential elevon cases and +10/+10 at alpha 6.  Signs: +Cl is roll right (left elevon
  down lifts the left wing) and -Cn is nose left, so this is adverse yaw.

  | case | Cl CFD / wing_jax | Cn CFD / wing_jax | Cn/Cl CFD / wing_jax |
  |---|---|---|---|
  | +-10 at 0 droop, alpha 2 | 0.0334 / 0.0215 | -0.0042 / -0.0025 | -0.13 / -0.12 |
  | +-10 at 0 droop, alpha 6 | 0.0223 / 0.0220 | -0.0053 / -0.0015 | -0.24 / -0.07 |
  | +-10 at +10 droop (+20/0), alpha 2 | 0.0298 / 0.0231 | -0.0092 / -0.0065 | -0.31 / -0.28 |

  Adverse yaw: CFD's is 1.4-3.5x wing_jax's, growing with both droop and alpha.  Roll power agrees
  at alpha 6 and is 1.5x wing_jax's at alpha 2.
  Symmetric +10 at alpha 6: Cm +0.0090 against about +0.030 neutral, dCm/ddelta = -0.0021/deg,
  twice wing_jax's (-0.0010/deg).  At alpha 2 it was about 0.  So the elevon's pitch power depends
  strongly on alpha, through the lower-surface separation it moves.  Trim from CFD at alpha about 6
  (CL about 0.45-0.5): +0.030 / 0.0021 = about +14 deg TE down, close to the flight's 9-15 deg
  (wing_jax trims at about 0-10 deg over CL 0.23-0.70).

- 2026-12-17 21:00 to 00:30, the rest of the queue (the session that ran it was cut off here;
  these entries were written 2026-12-18 from `queue.log` and `collect.py`):
  - **Neutral sweep, coarse:** Cm -0.004, +0.032, +0.046, +0.030, +0.026, +0.029, +0.023, +0.024,
    +0.025 at alpha -4, 0, 2 ... 14.  CL 0.094, 0.266, 0.349, 0.394, 0.431, 0.482, 0.471, 0.506,
    0.539.  The peak at 2 deg means the 18:30 and 20:00 entries' "about 0 at alpha 2" elevon
    pitch power was wrong: those took the neutral case at 2 deg as midway between 0 and 4 deg.
  - **Symmetric elevon pitch power, every neutral its own run** (dCm/deg, CFD / wing_jax):

    | alpha | +10/+10 | -10/-10 |
    |---|---|---|
    | 2 | -0.00158 / -0.00108 | -0.00057 / -0.00111 |
    | 6 | -0.00169 / -0.00107 | -0.00309 / -0.00108 |

    That's 0.5-2.9x wing_jax's and strongly asymmetric between TE up and TE down, as the
    separation moves.
  - **Medium mesh (2.8 M cells, 1 failed check):** alpha 0: CL 0.272, CD 0.049, Cm +0.0323
    (coarse 0.266, 0.053, +0.0320).  alpha 8: CL 0.533, CD 0.152, Cm +0.0427 (coarse 0.482, 0.154,
    +0.0294); the coarse run's wandering roll moment at 8 deg is gone.  Mesh-converged in the
    attached regime, not in the separated one.
  - **Sideslip, alpha 4, beta +-5:** Cl -0.0006 / +0.0003 (wing_jax +0.0016 / -0.0016), Cn about 0.
    The CFD's dihedral effect is near zero and of the opposite sign.
  - **Rate cases:** all three SRFSimpleFoam runs failed at the first iteration, because fvSchemes
    lacked `div((nuEff*dev2(T(grad(Urel)))))`.  Fixed in `case.py`; rerun 2026-12-18.

## Results

(filled in by collect.py runs; see `results_pod_abs_trim.json`)
