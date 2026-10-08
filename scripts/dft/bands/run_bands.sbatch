#!/bin/bash
# Band structures on the cluster, WITHOUT jobflow-remote: one array task per
# structure listed in $BANDS_ROOT/index.json (written by write_inputs.py). Each
# task runs the SCF, sets NBANDS and links the CHGCAR, runs the non-SCF band
# step, and calls analyze_bands.py, all in one allocation. One failure does not
# block the rest.
#
# Submit from the repo root, after write_inputs.py:
#
#   . site.env
#   N=$(python -c "import json;print(len(json.load(open('$BANDS_ROOT/index.json'))['structures']))")
#   sbatch -p "$PART_DFT" -t "$TIME_DFT" --array=0-$((N-1)) --export=ALL \
#          -o "$LOG_DIR/bands_%A_%a.log" scripts/dft/bands/run_bands.sbatch
#
# Array index i runs the i-th entry of index.json. (./submit.sh is not used for
# this job: it would impose TIME_CPU, and these runs may need longer.)
#
# VASP runs UNDER CUSTODIAN (run_vasp_custodian.py -> atomate2's run_vasp with
# DEFAULT_HANDLERS). The handlers may rewrite the INCAR mid-run (e.g. reduce
# SIGMA or round NBANDS to the parallel layout), so read executed values from
# each run directory's own INCAR, not from preview/.
#
# Site settings come from site.env: ENV_DFT (conda env, environment_dft.yml),
# CONDA_SH, DFT_MODULES, VASP_BIN, BANDS_ROOT, PART_DFT, TIME_DFT.
#
# PARTITION: list every partition that can give a whole node (PART_DFT), so
# SLURM starts on whichever frees one first. On an OverSubscribe=NO partition a
# job gets a WHOLE node, so compare whole free nodes and queue depth, not idle
# cores.
#
# RANKS ARE CHOSEN AT RUN TIME from the node actually landed on: the job asks
# for a whole node (--nodes=1 --exclusive) and uses $SLURM_CPUS_ON_NODE, floored
# to a multiple of KPAR x NCORE = 64 (128 -> NPAR 2, 64 -> NPAR 1). A node that
# cannot supply 64 ranks is refused here rather than left for VASP to abort on.
# To pin it instead:  NRANKS_OVERRIDE=64 sbatch --export=ALL ...
#
#SBATCH --job-name=sc2dscg_bands
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=%x_%A_%a.log
#SBATCH --error=%x_%A_%a.log

set -uo pipefail

# Site configuration. Anything already in the environment wins, so
# `BANDS_ROOT=... sbatch --export=ALL ...` still overrides site.env.
# sbatch COPIES this script to a spool directory before running it, so its own
# location is useless; use SC2DSCG_ROOT (exported from site.env), else the
# submit directory (repo root, or scripts/dft/bands).
_sub="${SLURM_SUBMIT_DIR:-$PWD}"
for _cand in "${SC2DSCG_ROOT:-}/site.env" "$_sub/site.env" "$_sub/../../../site.env"; do
    if [ -f "$_cand" ]; then
        # shellcheck disable=SC1090
        . "$_cand"
        break
    fi
done
if [ -z "${SC2DSCG_ROOT:-}" ]; then
    if [ -f "$_sub/scripts/dft/bands/run_vasp_custodian.py" ]; then
        SC2DSCG_ROOT="$_sub"
    else
        SC2DSCG_ROOT="$(cd "$_sub/../../.." 2>/dev/null && pwd)"
    fi
fi
BANDS_ROOT="${BANDS_ROOT:-$SC2DSCG_ROOT/runs/bands}"
HERE="${BANDS_DIR:-$SC2DSCG_ROOT/scripts/dft/bands}"
for f in run_vasp_custodian.py write_inputs.py analyze_bands.py; do
    [ -f "$HERE/$f" ] || {
        echo "ERROR: $HERE/$f not found. Export SC2DSCG_ROOT (site.env) or set"
        echo "       BANDS_DIR to the directory holding the band scripts."
        exit 1; }
done
[ -f "$BANDS_ROOT/index.json" ] || {
    echo "ERROR: $BANDS_ROOT/index.json not found -- run write_inputs.py first."; exit 1; }
VASP="${VASP_BIN:-vasp_std}"      # absolute path belongs in site.env, not here
command -v "$VASP" >/dev/null 2>&1 || [ -x "$VASP" ] || {
    echo "ERROR: VASP binary '$VASP' not found. Set VASP_BIN in site.env."; exit 1; }
NBANDS_FACTOR="${NBANDS_FACTOR:-1.5}"

# `set -u` is off for the environment block: system bashrc, conda and lmod init
# scripts read unset variables, which would kill the job before it starts.
set +u
if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    . "$CONDA_SH"
else
    # shellcheck disable=SC1090
    source ~/.bashrc
fi
conda activate "${ENV_DFT:-sc2dscg-dft}"
# shellcheck disable=SC2086
[ -n "${DFT_MODULES:-}" ] && module load $DFT_MODULES
set -u

command -v mpirun >/dev/null || { echo "ERROR: mpirun not on PATH after the "\
"module loads; the environment block did not take effect."; exit 1; }
command -v python >/dev/null || { echo "ERROR: python not on PATH after conda "\
"activate."; exit 1; }

# Which structure is this array task? The i-th entry of index.json.
M=$(python -c "
import json, sys
e = json.load(open('$BANDS_ROOT/index.json'))['structures']
i = int('${SLURM_ARRAY_TASK_ID:-0}')
sys.exit('array index %d out of range: index.json lists %d structures' % (i, len(e))) if i >= len(e) else print(e[i]['motif'])
") || exit 1

# ---- 0. how many ranks does THIS node give us? --------------------------
# KPAR x NCORE from bands_settings.py; VASP requires ranks to be a multiple.
GRANULARITY=64
CPUS="${SLURM_CPUS_ON_NODE:-0}"
if [ -n "${NRANKS_OVERRIDE:-}" ]; then
    NRANKS="$NRANKS_OVERRIDE"
elif [ "$CPUS" -ge "$GRANULARITY" ]; then
    NRANKS=$(( CPUS / GRANULARITY * GRANULARITY ))
else
    echo "ERROR: this node reports $CPUS CPUs, fewer than KPAR*NCORE=$GRANULARITY."
    echo "       VASP would abort on the rank layout. Re-submit to a partition"
    echo "       with at least $GRANULARITY cores per node."
    exit 1
fi
if [ $(( NRANKS % GRANULARITY )) -ne 0 ]; then
    echo "ERROR: NRANKS=$NRANKS is not a multiple of KPAR*NCORE=$GRANULARITY."
    exit 1
fi

echo "=== $M  ($(date))  node ${SLURM_JOB_NODELIST} in ${SLURM_JOB_PARTITION}"
echo "=== node has $CPUS CPUs -> using $NRANKS MPI ranks (NPAR $(( NRANKS / GRANULARITY )))"

SCF="$BANDS_ROOT/$M/scf"
BND="$BANDS_ROOT/$M/bands"
[ -f "$SCF/INCAR" ] || { echo "ERROR: $SCF/INCAR missing -- run write_inputs.py"; exit 1; }

# ---- 1. SCF -------------------------------------------------------------
# Skipped if a vasprun is already there, so a resubmitted array task does not
# silently redo an expensive step.
if [ -f "$SCF/vasprun.xml" ]; then
    echo "$M: SCF already done, skipping"
else
    echo "$M: SCF starting in $SCF"
    python "$HERE/run_vasp_custodian.py" --dir "$SCF" --vasp_bin "$VASP" \
           --ntasks "$NRANKS"
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$SCF/vasprun.xml" ]; then
        echo "$M: SCF FAILED (rc=$rc); see $SCF/vasp.out and $SCF/custodian.json"
        exit 1
    fi
    echo "$M: SCF done"
fi

# ---- 2. NBANDS + CHGCAR -------------------------------------------------
# Must happen between the two runs: the band step needs more empty bands than
# the SCF, as a multiple of whatever NBANDS VASP chose for the SCF.
python "$HERE/write_inputs.py" --set_nbands --motif "$M" \
       --out_root "$BANDS_ROOT" --nbands_factor "$NBANDS_FACTOR" || exit 1

# ---- 3. non-SCF band run ------------------------------------------------
# Skipped when already done, for the same reason as the SCF: re-submitting the
# array to add ONE new structure must not recompute the ones that finished.
if [ -f "$BND/vasprun.xml" ]; then
    echo "$M: band run already done, skipping"
else
    echo "$M: band run starting in $BND"
    python "$HERE/run_vasp_custodian.py" --dir "$BND" --vasp_bin "$VASP" \
           --ntasks "$NRANKS"
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$BND/vasprun.xml" ]; then
        echo "$M: band run FAILED (rc=$rc); see $BND/vasp.out and $BND/custodian.json"
        exit 1
    fi
    echo "$M: band run done ($(date))"
fi

# ---- 3b. did anything fold the path? -----------------------------------
# The band step runs at ISYM = -1, so this should always pass. Kept as a cheap
# guard: a band plot whose k-point count does not match the path is wrong in a
# way that looks plausible, so it is worth one check rather than trusting the
# INCAR to still say what we think it says.
WANT=$(sed -n '2p' "$BND/KPOINTS" | tr -d '[:space:]')
GOT=$(python -c "
import sys
from pymatgen.io.vasp.outputs import Vasprun
v=Vasprun('$BND/vasprun.xml', parse_projected_eigen=False, parse_potcar_file=False)
print(len(v.actual_kpoints))
" 2>/dev/null)
echo "$M: k-points requested=$WANT returned=$GOT"
if [ -n "$GOT" ] && [ "$WANT" != "$GOT" ]; then
    echo "$M: ERROR -- ISYM folded the band path ($WANT -> $GOT k-points)."
    echo "$M: The band structure is NOT usable. Re-run the band step with"
    echo "$M: ISYM = -1 (edit NONSCF_OVERRIDES in bands_settings.py)."
    exit 1
fi

# ---- 4. extract ---------------------------------------------------------
python "$HERE/analyze_bands.py" --run_dir "$BND" --scf_dir "$SCF" \
       --window -4 4 --plot --motif "$M" --out_dir "$HERE/results/$M"
echo "=== $M complete; results in $HERE/results/$M"
