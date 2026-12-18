#!/bin/bash
# Inside the OpenFOAM container, in a case directory (sim/cfd/case.py):
#   foam.sh mesh NPROC   blockMesh, features, snappyHexMesh in parallel -> constant/polyMesh
#   foam.sh run NPROC    the mesh named in ./MESH, potentialFoam then simpleFoam in parallel;
#                        keeps postProcessing/ and the logs, drops the fields
set -e
cmd=$1; np=${2:-12}
MPI="mpirun -np $np --oversubscribe --allow-run-as-root"
if [ "$cmd" = mesh ]; then
    blockMesh > log.blockMesh 2>&1
    surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1
    decomposePar -force > log.decomposePar 2>&1
    $MPI snappyHexMesh -overwrite -parallel > log.snappyHexMesh 2>&1
    reconstructParMesh -constant > log.reconstructParMesh 2>&1
    rm -rf processor*
    checkMesh -constant > log.checkMesh 2>&1 || true
    grep -E "^ *cells:|Mesh OK|Failed" log.checkMesh || true
elif [ "$cmd" = run ]; then
    mesh=$(cat MESH)
    rm -rf constant/polyMesh && cp -r "$mesh/constant/polyMesh" constant/polyMesh
    decomposePar -force > log.decomposePar 2>&1
    app=$(sed -n 's/^ *application *\([A-Za-z]*\);.*/\1/p' system/controlDict)
    if [ "$app" = simpleFoam ]; then
        $MPI potentialFoam -parallel -writep > log.potentialFoam 2>&1 || true
    fi
    $MPI $app -parallel > log.$app 2>&1
    if [ -f KEEP ]; then        # a diagnostic run: keep the fields, and the walls' shear and pressure as VTK
        reconstructPar -latestTime > log.reconstructPar 2>&1 || true
        foamToVTK -latestTime -patches '(body elevonL elevonR)' -no-internal > log.foamToVTK 2>&1 || true
    else
        reconstructPar -latestTime -fields '(yPlus)' > log.reconstructPar 2>&1 || true
    fi
    rm -rf processor* constant/polyMesh
fi
