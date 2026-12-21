"""OpenFOAM cases for the airframe (sim/cfd/geometry.py surfaces): a snappyHexMesh mesh per elevon
setting, then a steady simpleFoam run per flow direction on it.

The flow is set by the freestream's direction (freestream BCs on every outer face, so one mesh
serves every alpha and beta): the air's velocity in the body frame is -V (cos a cos b, sin b,
sin a cos b) for the aircraft moving at angle of attack a, sideslip b.  Forces and moments are
reported about the origin (the CG) in the body frame (x nose, y right, z belly), per patch
(body, elevonL, elevonR) -- wing_jax.forces_moments' frame and point.
"""
import os
import shutil
import textwrap

import numpy as np

HDR = """FoamFile
{{
    version 2.0; format ascii; class {cls}; object {obj};
}}
"""
NU = 1.5e-5
RHO = 1.225


def _w(path, obj, body, cls="dictionary"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(HDR.format(cls=cls, obj=obj) + textwrap.dedent(body))


def freestream(V, alpha_deg, beta_deg=0.0):
    a, b = np.radians(alpha_deg), np.radians(beta_deg)
    return -V * np.array([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)])


# mesh levels: (base cell m, surface (min max), elevon, feature, near-wing box level, layers)
LEVELS = {
    "coarse": dict(base=0.1, surf=(6, 7), elev=(7, 7), feat=7, box=4, dist=5, layers=3),
    "medium": dict(base=0.1, surf=(7, 7), elev=(7, 8), feat=8, box=5, dist=6, layers=3),
    "fine":   dict(base=0.1, surf=(7, 8), elev=(8, 8), feat=8, box=5, dist=6, layers=4),
}
HALF = 1.5     # domain: a cube +-HALF m round the CG (span 0.31 m, chord 0.11 m)


def mesh_case(d, stl_dir, level="coarse", nproc=12):
    L = LEVELS[level]
    os.makedirs(os.path.join(d, "constant", "triSurface"), exist_ok=True)
    for n in ("body", "elevonL", "elevonR"):
        shutil.copy(os.path.join(stl_dir, n + ".stl"), os.path.join(d, "constant", "triSurface", n + ".stl"))
    n = int(round(2 * HALF / L["base"]))
    _w(f"{d}/system/blockMeshDict", "blockMeshDict", f"""
        convertToMeters 1;
        vertices ( (-{HALF} -{HALF} -{HALF}) ({HALF} -{HALF} -{HALF}) ({HALF} {HALF} -{HALF}) (-{HALF} {HALF} -{HALF})
                   (-{HALF} -{HALF} {HALF}) ({HALF} -{HALF} {HALF}) ({HALF} {HALF} {HALF}) (-{HALF} {HALF} {HALF}) );
        blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1) );
        boundary ( farfield {{ type patch; faces ( (0 3 2 1) (4 5 6 7) (0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2) ); }} );
        """)
    _w(f"{d}/system/surfaceFeatureExtractDict", "surfaceFeatureExtractDict", """
        body.stl    { extractionMethod extractFromSurface; includedAngle 150; writeObj no; }
        elevonL.stl { extractionMethod extractFromSurface; includedAngle 150; writeObj no; }
        elevonR.stl { extractionMethod extractFromSurface; includedAngle 150; writeObj no; }
        """)
    s, e = L["surf"], L["elev"]
    _w(f"{d}/system/snappyHexMeshDict", "snappyHexMeshDict", f"""
        castellatedMesh true; snap true; addLayers {'true' if L['layers'] else 'false'};
        geometry
        {{
            body.stl    {{ type triSurfaceMesh; name body; }}
            elevonL.stl {{ type triSurfaceMesh; name elevonL; }}
            elevonR.stl {{ type triSurfaceMesh; name elevonR; }}
            nearBox {{ type searchableBox; min (-0.30 -0.20 -0.08); max (0.12 0.20 0.08); }}
            wakeBox {{ type searchableBox; min (-0.60 -0.24 -0.14); max (0.16 0.24 0.14); }}
        }}
        castellatedMeshControls
        {{
            maxLocalCells 2000000; maxGlobalCells 20000000; minRefinementCells 10;
            maxLoadUnbalance 0.10; nCellsBetweenLevels 3;
            features ( {{ file "body.eMesh"; level {L['feat']}; }} {{ file "elevonL.eMesh"; level {L['feat']}; }}
                       {{ file "elevonR.eMesh"; level {L['feat']}; }} );
            refinementSurfaces
            {{
                body    {{ level ({s[0]} {s[1]}); patchInfo {{ type wall; }} }}
                elevonL {{ level ({e[0]} {e[1]}); patchInfo {{ type wall; }} }}
                elevonR {{ level ({e[0]} {e[1]}); patchInfo {{ type wall; }} }}
            }}
            resolveFeatureAngle 30;
            refinementRegions
            {{
                nearBox {{ mode inside; levels ((1e15 {L['box']})); }}
                wakeBox {{ mode inside; levels ((1e15 {L['box'] - 1})); }}
                body    {{ mode distance; levels ((0.012 {L['dist']})); }}
                elevonL {{ mode distance; levels ((0.012 {L['dist']})); }}
                elevonR {{ mode distance; levels ((0.012 {L['dist']})); }}
            }}
            locationInMesh (1.1001 1.1003 1.1007);
            allowFreeStandingZoneFaces true;
        }}
        snapControls
        {{
            nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;
            nFeatureSnapIter 15; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap true;
        }}
        addLayersControls
        {{
            relativeSizes true;
            layers {{ "(body|elevonL|elevonR)" {{ nSurfaceLayers {L['layers']}; }} }}
            expansionRatio 1.25; finalLayerThickness 0.4; minThickness 0.1; nGrow 0;
            featureAngle 120; slipFeatureAngle 30; nRelaxIter 5; nSmoothSurfaceNormals 1;
            nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.5;
            maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0;
            nLayerIter 50;
        }}
        meshQualityControls
        {{
            maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80;
            minVol 1e-16; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001;
            minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
            relaxed {{ maxNonOrtho 75; }}
        }}
        mergeTolerance 1e-6;
        """)
    _common(d, nproc)
    _w(f"{d}/system/controlDict", "controlDict", """
        application snappyHexMesh; startFrom latestTime; startTime 0; stopAt endTime; endTime 1;
        deltaT 1; writeControl timeStep; writeInterval 1; purgeWrite 0; writeFormat binary;
        writePrecision 8; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
        """)


def _common(d, nproc):
    _w(f"{d}/system/decomposeParDict", "decomposeParDict", f"""
        numberOfSubdomains {nproc}; method scotch;
        """)
    _w(f"{d}/system/fvSchemes", "fvSchemes", """
        ddtSchemes { default steadyState; }
        gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
        divSchemes
        {
            default none;
            div(phi,U) bounded Gauss linearUpwindV grad(U);
            div(phi,k) bounded Gauss upwind;
            div(phi,omega) bounded Gauss upwind;
            div((nuEff*dev2(T(grad(U))))) Gauss linear;
            div(div(phi,U)) Gauss linear;
        }
        laplacianSchemes { default Gauss linear limited corrected 0.33; }
        interpolationSchemes { default linear; }
        snGradSchemes { default limited corrected 0.33; }
        wallDist { method meshWave; }
        """)
    _w(f"{d}/system/fvSolution", "fvSolution", """
        solvers
        {
            p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; }
            Phi { $p; }
            "(U|k|omega)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; }
        }
        SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-5; U 1e-6; "(k|omega)" 1e-6; } }
        potentialFlow { nNonOrthogonalCorrectors 5; }
        relaxationFactors { equations { U 0.7; ".*" 0.5; } fields { p 0.3; } }
        """)


def run_case(d, mesh_dir, V=11.0, alpha=0.0, beta=0.0, iters=1200, nproc=12, Tu=0.01, turb="kOmegaSST"):
    """A flow on a mesh: constant/polyMesh copied from mesh_dir (its latest time / constant)."""
    U = freestream(V, alpha, beta)
    us = f"({U[0]:.6f} {U[1]:.6f} {U[2]:.6f})"
    k = 1.5 * (Tu * V) ** 2
    omega = k / (NU * 5.0)                   # eddy viscosity ratio 5 upstream
    _w(f"{d}/constant/transportProperties", "transportProperties", f"""
        transportModel Newtonian; nu {NU};
        """)
    _w(f"{d}/constant/turbulenceProperties", "turbulenceProperties", f"""
        simulationType RAS; RAS {{ RASModel {turb}; turbulence on; printCoeffs on; }}
        """)
    walls = '"(body|elevonL|elevonR)"'
    _w(f"{d}/0/U", "U", f"""
        dimensions [0 1 -1 0 0 0 0]; internalField uniform {us};
        boundaryField {{ farfield {{ type freestreamVelocity; freestreamValue uniform {us}; }}
                         {walls} {{ type noSlip; }} }}
        """, cls="volVectorField")
    _w(f"{d}/0/p", "p", """
        dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
        boundaryField { farfield { type freestreamPressure; freestreamValue uniform 0; }
                        "(body|elevonL|elevonR)" { type zeroGradient; } }
        """, cls="volScalarField")
    _w(f"{d}/0/k", "k", f"""
        dimensions [0 2 -2 0 0 0 0]; internalField uniform {k:.6g};
        boundaryField {{ farfield {{ type inletOutlet; inletValue uniform {k:.6g}; value uniform {k:.6g}; }}
                         {walls} {{ type kqRWallFunction; value uniform {k:.6g}; }} }}
        """, cls="volScalarField")
    _w(f"{d}/0/omega", "omega", f"""
        dimensions [0 0 -1 0 0 0 0]; internalField uniform {omega:.6g};
        boundaryField {{ farfield {{ type inletOutlet; inletValue uniform {omega:.6g}; value uniform {omega:.6g}; }}
                         {walls} {{ type omegaWallFunction; value uniform {omega:.6g}; }} }}
        """, cls="volScalarField")
    _w(f"{d}/0/nut", "nut", """
        dimensions [0 2 -1 0 0 0 0]; internalField uniform 0;
        boundaryField { farfield { type calculated; value uniform 0; }
                        "(body|elevonL|elevonR)" { type nutUSpaldingWallFunction; value uniform 0; } }
        """, cls="volScalarField")
    _common(d, nproc)
    fo = "\n".join(f"""
            forces_{p} {{ type forces; libs (forces); writeControl timeStep; writeInterval 1;
                          patches ({p}); rho rhoInf; rhoInf {RHO}; CofR (0 0 0); log false; }}"""
                   for p in ("body", "elevonL", "elevonR"))
    _w(f"{d}/system/controlDict", "controlDict", f"""
        application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iters};
        deltaT 1; writeControl timeStep; writeInterval {iters}; purgeWrite 1; writeFormat binary;
        writePrecision 8; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
        functions
        {{
            {fo}
            yPlus1 {{ type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }}
            wallShearStress1 {{ type wallShearStress; libs (fieldFunctionObjects); writeControl writeTime;
                                patches (body elevonL elevonR); }}
        }}
        """)
    os.makedirs(f"{d}/constant", exist_ok=True)
    with open(f"{d}/MESH", "w") as f:
        f.write(os.path.relpath(mesh_dir, d) + "\n")
    with open(f"{d}/FLOW", "w") as f:
        f.write(f"V {V} alpha {alpha} beta {beta} iters {iters} turb {turb}\n")


def srf_case(d, mesh_dir, V=11.0, alpha=4.0, rate="q", omega=5.0, iters=1000, nproc=12, Tu=0.01,
             turb="kOmegaSST"):
    """A steady rotation (SRFSimpleFoam): the body-frame flow of a steady pull-up (rate "q":
    rotation about body y at omega rad/s, the CG on a circle of radius V/omega) or a steady roll
    about the flight path (rate "p": about the velocity's direction, the CG on it -- a helix).
    The air at infinity is still in the inertial frame, so in the rotating frame its velocity is
    -Omega x (r - origin) (+ the freestream along the axis for the roll); the solver adds the
    Coriolis and centrifugal terms."""
    a = np.radians(alpha)
    v = V * np.array([np.cos(a), 0.0, np.sin(a)])            # the aircraft's velocity, body frame
    if rate == "q":
        axis = np.array([0.0, 1.0, 0.0])
        origin = np.cross(omega * axis, v) / omega ** 2      # -Omega x (0 - origin) = -v at the CG
        uinf = np.zeros(3)
    elif rate == "p":
        axis = v / V
        origin = np.zeros(3)
        uinf = -v
    else:
        raise ValueError(rate)
    rpm = omega * 60.0 / (2 * np.pi)
    us = f"({uinf[0]:.6f} {uinf[1]:.6f} {uinf[2]:.6f})"
    k = 1.5 * (Tu * V) ** 2
    om = k / (NU * 5.0)
    _w(f"{d}/constant/transportProperties", "transportProperties", f"transportModel Newtonian; nu {NU};\n")
    _w(f"{d}/constant/turbulenceProperties", "turbulenceProperties",
       f"simulationType RAS; RAS {{ RASModel {turb}; turbulence on; printCoeffs on; }}\n")
    _w(f"{d}/constant/SRFProperties", "SRFProperties", f"""
        SRFModel rpm;
        origin ({origin[0]:.6f} {origin[1]:.6f} {origin[2]:.6f});
        axis ({axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f});
        rpmCoeffs {{ rpm {rpm:.6f}; }}
        """)
    walls = '"(body|elevonL|elevonR)"'
    _w(f"{d}/0/Urel", "Urel", f"""
        dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);
        boundaryField {{ farfield {{ type SRFFreestreamVelocity; UInf {us}; relative no; value uniform (0 0 0); }}
                         {walls} {{ type noSlip; }} }}
        """, cls="volVectorField")
    _w(f"{d}/0/p", "p", """
        dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
        boundaryField { farfield { type outletInlet; outletValue uniform 0; value uniform 0; }
                        "(body|elevonL|elevonR)" { type zeroGradient; } }
        """, cls="volScalarField")
    for f, val, wall in (("k", k, "kqRWallFunction"), ("omega", om, "omegaWallFunction")):
        dim = "[0 2 -2 0 0 0 0]" if f == "k" else "[0 0 -1 0 0 0 0]"
        _w(f"{d}/0/{f}", f, f"""
            dimensions {dim}; internalField uniform {val:.6g};
            boundaryField {{ farfield {{ type inletOutlet; phi phi; inletValue uniform {val:.6g}; value uniform {val:.6g}; }}
                             {walls} {{ type {wall}; value uniform {val:.6g}; }} }}
            """, cls="volScalarField")
    _w(f"{d}/0/nut", "nut", """
        dimensions [0 2 -1 0 0 0 0]; internalField uniform 0;
        boundaryField { farfield { type calculated; value uniform 0; }
                        "(body|elevonL|elevonR)" { type nutUSpaldingWallFunction; value uniform 0; } }
        """, cls="volScalarField")
    _common(d, nproc)
    # SRFSimpleFoam's divergence term is div(phi,Urel)
    with open(f"{d}/system/fvSchemes") as f:
        s = f.read().replace("div(phi,U) bounded Gauss linearUpwindV grad(U);",
                             "div(phi,Urel) bounded Gauss linearUpwindV grad(Urel);")
    s = s.replace("grad(U) cellLimited", "grad(Urel) cellLimited")
    s = s.replace("div((nuEff*dev2(T(grad(U)))))", "div((nuEff*dev2(T(grad(Urel)))))")
    with open(f"{d}/system/fvSchemes", "w") as f:
        f.write(s)
    with open(f"{d}/system/fvSolution") as f:
        s = f.read().replace('"(U|k|omega)"', '"(Urel|k|omega)"').replace("equations { U 0.7;", "equations { Urel 0.7;")
    s = s.replace("residualControl { p 1e-5; U 1e-6;", "residualControl { p 1e-5; Urel 1e-6;")
    with open(f"{d}/system/fvSolution", "w") as f:
        f.write(s)
    fo = "\n".join(f"""
            forces_{p} {{ type forces; libs (forces); writeControl timeStep; writeInterval 1; U Urel;
                          patches ({p}); rho rhoInf; rhoInf {RHO}; CofR (0 0 0); log false; }}"""
                   for p in ("body", "elevonL", "elevonR"))
    _w(f"{d}/system/controlDict", "controlDict", f"""
        application SRFSimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iters};
        deltaT 1; writeControl timeStep; writeInterval {iters}; purgeWrite 1; writeFormat binary;
        writePrecision 8; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
        functions {{ {fo} }}
        """)
    with open(f"{d}/MESH", "w") as f:
        f.write(os.path.relpath(mesh_dir, d) + "\n")
    with open(f"{d}/FLOW", "w") as f:
        f.write(f"V {V} alpha {alpha} beta 0 iters {iters} turb {turb} rate {rate} omega {omega}\n")
