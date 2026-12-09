#!/bin/bash
# Production run of the reference scenario at 25 moments, all four cases, on
# the cluster -- the residual hierarchy is too slow and too memory-hungry for the
# Mac above n ~ 10 (measured: 4 h with no output and 2.3 M pageouts at N = 25).
#
#   oathpass rsync -av --exclude .git --exclude output <repo>/ :mkct-res/
#   hpc-job submit -c 4 --mem 200G --time 12:00:00 tools/residual-run.sh
#
# --mem is mandatory: Slurm defaults to 10 GB and the run needs ~10 GB per
# case at N = 25 (measured 9.77 GB, OOM-killed at 3 h 09 m).
#
# It expects the *working tree* at ~/mkct-res on the cluster (a run that must
# precede a release cannot use the frozen binary) and the environment at
# ~/envs/moments.  The anharmonic cases take the exact quartic residual
# hierarchy (the driver's default); the harmonic cases are bit-identical to the
# stored archive and are the node's parity check -- verify them before trusting
# the anharmonic arrays.
#
# No /usr/bin/time on these nodes (exit 127); peak RSS comes from sacct:
#   hpc-job show <id>   -> MaxRSS in the batch step.
set -euo pipefail
BIN=$HOME/envs/moments/bin
TAG=/tmp/mkct-full-${SLURM_JOB_ID:-$$}
mkdir -p "$TAG"
cd "$TAG"
export PYTHONPYCACHEPREFIX="$TAG/pycache"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-1} tid=${SLURM_JOB_ID:-none}"
echo "start=$(date -Is)"
"$BIN/python" -c "import numpy, scipy, mpmath; \
print('numpy', numpy.__version__, 'scipy', scipy.__version__, \
'mpmath', mpmath.__version__)"
"$BIN/python" "$HOME/mkct-res/source/moments.py" \
    -prefix A-base_line -nmax 25 -nproc 4 -njobs 1 \
    -config-dir "$HOME/mkct-res/source/config" \
    -outdir "$HOME/mkct-data-full"
echo "done=$(date -Is)"
ls -l "$HOME/mkct-data-full"
