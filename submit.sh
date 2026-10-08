#!/bin/bash
# Submit any script in scripts/ or eval/ using this site's configuration.
#
#   ./submit.sh scripts/train.sbatch --export=ALL,RUN_NAME=my_run [extra sbatch args...]
#
# Reads site.env for partitions, time limits and log directory and passes them
# on the sbatch command line, which OVERRIDES any #SBATCH directive in the
# script. That is why the tracked scripts carry no partition and (except the
# band-structure job's relative log names) no log path: those are the only
# genuinely site-specific parts of a job request.
#
# GPU vs CPU is decided by whether the script asks for a GRES; a script with a
# line `#SUBMIT profile=<name>` (train, gen, eval) uses PART_<NAME> / TIME_<NAME>
# from site.env instead, when set.
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$here/site.env" ] || { echo "site.env not found. Run: cp site.env.template site.env" >&2; exit 1; }
# Assign and export BEFORE sourcing: `VAR=x . file` makes VAR temporary in bash,
# so it would be gone again by the time we build the sbatch line below.
SC2DSCG_ROOT="$here"
export SC2DSCG_ROOT
# shellcheck disable=SC1091
. "$here/site.env"

[ $# -ge 1 ] || { echo "usage: $0 <script.sbatch> [sbatch args...]" >&2; exit 1; }
script="$1"; shift
[ -f "$script" ] || { echo "no such script: $script" >&2; exit 1; }
mkdir -p "$LOG_DIR"

if grep -qE '^#SBATCH.*--gres' "$script"; then
  part="$PART_GPU"; tlim="$TIME_GPU"; kind=GPU
else
  part="$PART_CPU"; tlim="$TIME_CPU"; kind=CPU
fi
# Optional stage profile (train, gen, eval, ...): `#SUBMIT profile=<name>` in the
# script selects PART_<NAME> / TIME_<NAME> from site.env; an unset one falls back
# to the GPU/CPU values above. SUBMIT_PROFILE=<name> in the environment overrides
# the script's own line (e.g. to run a GPU eval script under the gen settings).
profile="${SUBMIT_PROFILE:-$(sed -nE 's/^#SUBMIT[[:space:]]+profile=([A-Za-z0-9_]+).*/\1/p' "$script" | head -n1)}"
if [ -n "$profile" ]; then
  P="$(printf '%s' "$profile" | tr '[:lower:]' '[:upper:]')"
  pv="PART_$P"; tv="TIME_$P"
  part="${!pv:-$part}"; tlim="${!tv:-$tlim}"; kind="$kind/$profile"
fi
name="$(basename "$script" .sbatch)"

echo "submitting $script  [$kind]  -p $part  -t $tlim"
exec sbatch \
  -p "$part" -t "$tlim" \
  -o "$LOG_DIR/${name}_%j.log" -e "$LOG_DIR/${name}_%j.log" \
  --export=ALL,SC2DSCG_ROOT="$SC2DSCG_ROOT",CONDA_SH="$CONDA_SH",ENV_MAIN="$ENV_MAIN",ENV_MLIP="$ENV_MLIP",LOG_DIR="$LOG_DIR" \
  "$@" "$script"
