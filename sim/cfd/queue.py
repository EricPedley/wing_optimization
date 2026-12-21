"""Run the CFD job queue on the host with docker: each line of QUEUE is `mesh DIR` or `run DIR`
(relative to the queue's directory), run in order, one at a time, NPROC cores each; a job is done
when DIR/DONE exists (so a restarted queue skips it), FAILED on an error.  Lines may be appended
while it runs.

    nohup python3 queue.py QUEUE [NPROC] > queue.log 2>&1 &
"""
import os
import subprocess
import sys
import time

IMAGE = "opencfd/openfoam-default:2406"
BASHRC = "/usr/lib/openfoam/openfoam2406/etc/bashrc"
here = os.path.dirname(os.path.abspath(sys.argv[1]))
nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
foam = os.path.join(os.path.dirname(os.path.abspath(__file__)), "foam.sh")


def jobs():
    return [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]


while True:
    todo = [j for j in jobs() if not any(os.path.exists(os.path.join(here, j[1], f)) for f in ("DONE", "FAILED"))]
    if not todo:
        break
    kind, d = todo[0]
    t0 = time.time()
    print(time.strftime("%H:%M:%S"), kind, d, flush=True)
    # (rootless docker: the container's root is this user on the host.  The image's entrypoint
    # changes directory, so it is bypassed and OpenFOAM's environment sourced here.)
    r = subprocess.run(["docker", "run", "--rm", "-e", "HOME=/tmp", "--entrypoint", "bash",
                        "-v", f"{here}:/cfd", "-v", f"{foam}:/foam.sh:ro", IMAGE, "-c",
                        f"source {BASHRC}; cd /cfd/{d} && /foam.sh {kind} {nproc}"],
                       capture_output=True, text=True)
    ok = r.returncode == 0
    open(os.path.join(here, d, "DONE" if ok else "FAILED"), "w").write(r.stdout + r.stderr)
    print(time.strftime("%H:%M:%S"), "  ", "done" if ok else "FAILED", f"{(time.time() - t0) / 60:.1f} min",
          r.stdout.strip()[-300:], r.stderr.strip()[-300:], flush=True)
