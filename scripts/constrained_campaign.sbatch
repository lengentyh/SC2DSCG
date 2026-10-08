#!/bin/bash
#SBATCH -J cgen_campaign
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 4-00:00:00
# Constrained-generation campaign: PER_LG structures for EVERY usable layer group of
# each motif (scripts/constrained_generation.py --per_lg, uniform LG weighting,
# bond_source data), optionally with the motif-presence control samples
# (PRESENCE_N unconstrained structures per compatible layer group, the input of
# eval/motif_presence/). A light CPU job: it keeps up to WORKERS GPU jobs of
# scripts/constrained_worker.sh alive, each pulling tasks until its time limit,
# and finally merges every motif into runs/eval_gen_<PREFIX>_<motif>.pt with
# exactly PER_LG per usable layer group (checked).
#
# Restartable: finished tasks are kept (W/done), so resubmitting with the same
# PREFIX continues where it stopped.
#
#   . ./site.env
#   sbatch -p "$PART_CPU" -t 4-00:00:00 \
#       --export=ALL,SC2DSCG_ROOT=$PWD,CKPT_DIR=$PWD/checkpoints/sc2dscg_ep329 \
#       scripts/constrained_campaign.sbatch
# Use plain sbatch with a long limit: ./submit.sh would impose TIME_CPU on the driver.
#
# Env: CKPT_DIR (required), CKPT_PATH (a specific .ckpt), LG_INFO (the model's
# sg_info.pt; default training_data/alex_2d_all80/sg_info.pt), MOTIFS (default
# cuprate lieb_tetra_au lieb_tetra_ag kagome), PER_LG (10000), CHUNK_PER_LG (100),
# BATCH (500), PREFIX (t10k), PRESENCE_N (1000; 0 = no presence samples),
# PRESENCE_BATCH (batch size of the presence samples, 250; PRESENCE_N must be a
# multiple of it), PRESENCE_OUT (runs/motif_presence/gen), WORKERS (4),
# GPU_PART / GPU_TIME / GPU_EXCL (default CGEN_GPU_PART, else PART_GEN, else PART_GPU /
# 01:00:00 / CGEN_GPU_EXCL from site.env), NEED_MIN (minutes a worker needs for one
# more task, 25), MAX_FAILS (3).
# Variables holding commas (GPU_EXCL, partition lists) cannot go through
# sbatch --export: set them in site.env or export them before submitting.
# (no set -u: conda's activate hooks read unset variables)
R="${SC2DSCG_ROOT:?}"; cd "$R"
. "$R/site.env"
. "$CONDA_SH"; conda activate "$ENV_MAIN"
: "${CKPT_DIR:?}"; : "${CKPT_PATH:=}"
: "${LG_INFO:=$R/training_data/alex_2d_all80/sg_info.pt}"
: "${MOTIFS:=cuprate lieb_tetra_au lieb_tetra_ag kagome}"
: "${PER_LG:=10000}"; : "${CHUNK_PER_LG:=100}"; : "${BATCH:=500}"; : "${PREFIX:=t10k}"
: "${PRESENCE_N:=1000}"; : "${PRESENCE_BATCH:=250}"; : "${PRESENCE_OUT:=$R/runs/motif_presence/gen}"
: "${WORKERS:=4}"; : "${GPU_PART:=${CGEN_GPU_PART:-${PART_GEN:-$PART_GPU}}}"; : "${GPU_TIME:=01:00:00}"; : "${GPU_EXCL:=${CGEN_GPU_EXCL:-}}"
: "${NEED_MIN:=25}"; : "${MAX_FAILS:=3}"
W="$R/runs/constrained_campaign/$PREFIX"
mkdir -p "$W"/{claims,done,fails,out,logs}
export R W CKPT_DIR CKPT_PATH LG_INFO CHUNK_PER_LG BATCH PRESENCE_N PRESENCE_BATCH PRESENCE_OUT NEED_MIN
export PROJECT_ROOT="$R"
ts() { date '+%m-%d %H:%M:%S'; }
die() { echo "[$(ts)] FAILED: $*"; exit 1; }
[ $((PER_LG % CHUNK_PER_LG)) -eq 0 ] || die "PER_LG ($PER_LG) is not a multiple of CHUNK_PER_LG ($CHUNK_PER_LG)"
[ $((PRESENCE_N % PRESENCE_BATCH)) -eq 0 ] || die "PRESENCE_N is not a multiple of PRESENCE_BATCH"

# Usable groups come from the generator itself (never a hand-written list), and the
# presence groups from the motifs' compatible sets (union, each group once).
python - "$LG_INFO" "$W" $MOTIFS <<'PY' || die "usable layer groups"
import importlib.util as u, sys, torch
sys.path.insert(0, '.')
s = u.spec_from_file_location('cg', 'scripts/constrained_generation.py')
cg = u.module_from_spec(s); s.loader.exec_module(cg)
from sc2dscg.common import lg_motif_constraints as mc
info, W, motifs = sys.argv[1], sys.argv[2], sys.argv[3:]
a, b, c = torch.load(info)
comp = set()
with open(f'{W}/usable_lgs.txt', 'w') as f:
    for m in motifs:
        ds = cg.ConstrainedSampleDataset(m, None, a, b, c, lg_weighting='uniform', per_lg=1)
        f.write(m + ' ' + ' '.join(map(str, ds.lgs)) + '\n')
        comp |= {x['layergroup'] for x in mc.build_constraint_list_2d(m, verbose=False)}
open(f'{W}/presence_lgs.txt', 'w').write(' '.join(map(str, sorted(comp))) + '\n')
PY
echo "[$(ts)] usable layer groups:"; sed 's/^/    /' "$W/usable_lgs.txt"
echo "[$(ts)] presence layer groups: $(cat "$W/presence_lgs.txt")"
if [ ! -s "$W/tasks.txt" ]; then
  { if [ "$PRESENCE_N" -gt 0 ]; then for lg in $(cat "$W/presence_lgs.txt"); do echo "u $lg"; done; fi
    for m in $MOTIFS; do
      for i in $(seq -f %04g 0 $((PER_LG / CHUNK_PER_LG - 1))); do echo "c $m $i"; done
    done; } > "$W/tasks.txt"
fi
NT=$(wc -l < "$W/tasks.txt")
echo "[$(ts)] $NT tasks in $W/tasks.txt ($CHUNK_PER_LG per usable group per chunk), $WORKERS workers"

EXCL=(); [ -n "$GPU_EXCL" ] && EXCL=(--exclude="$GPU_EXCL")
WNAME="cgen_w_$PREFIX"
while :; do
  nd=$(ls "$W/done" | wc -l)
  for f in "$W"/fails/*; do
    [ -e "$f" ] && [ "$(wc -l < "$f")" -ge "$MAX_FAILS" ] && die "task $(basename "$f") failed $MAX_FAILS times (see $W/logs)"
  done
  for d in "$W"/claims/*; do   # claims of workers that died (time limit, node failure)
    [ -d "$d" ] || continue
    j=$(cat "$d/jobid" 2>/dev/null)
    st=$([ -n "$j" ] && sacct -n -X -j "$j" -o State 2>/dev/null | head -1 | awk '{print $1}')
    if [ -n "$st" ] && ! [[ "$st" =~ ^(RUNNING|PENDING|REQUEUED|COMPLETING|SUSPENDED)$ ]]; then
      echo "[$(ts)] releasing stale claim $(basename "$d") (job $j)"; echo "$j" >> "$W/fails/$(basename "$d")"; rm -rf "$d"
    fi
  done
  [ "$nd" -ge "$NT" ] && break
  nw=$(squeue -h -u "$USER" -n "$WNAME" | wc -l)
  if [ "$nw" -lt "$WORKERS" ] && [ $((NT - nd)) -gt "$nw" ]; then
    j=$(sbatch --parsable -p "$GPU_PART" -t "$GPU_TIME" --gres=gpu:1 -N 1 -n 1 -c 8 --mem=48G \
        "${EXCL[@]}" -J "$WNAME" -o "$W/logs/worker_%j.log" --export=ALL scripts/constrained_worker.sh) \
      && echo "[$(ts)] worker $j submitted ($nd/$NT done, $((nw + 1)) workers)"
    sleep 5; continue
  fi
  sleep 120
done
echo "[$(ts)] all $NT tasks done"

for m in $MOTIFS; do
  L="${PREFIX}_$m"; OUT="$R/runs/eval_gen_$L.pt"
  [ -s "$OUT" ] && { echo "[$(ts)] $OUT exists, skipping"; continue; }
  shards=$(ls "$W"/out/"$m"/c*/eval_gen_"$m".pt | sort)
  python scripts/merge_gen_pt.py --inputs $shards --out "$W/${m}_merged.pt" || die "merge $m"
  python eval/subsample_per_lg.py --in "$W/${m}_merged.pt" --out "$OUT" --per_lg "$PER_LG" || die "per-LG count of $m"
  python - "$OUT" "$PER_LG" "$m" "$W/usable_lgs.txt" <<'PY' || die "check $m"
import collections, sys, torch
out, n, m, usable = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
want = [int(x) for l in open(usable) for x in l.split()[1:] if l.split()[0] == m]
got = collections.Counter(int(x) for x in torch.load(out, weights_only=False)['spacegroups'].tolist())
print(f'{m}: ' + ' '.join(f'LG{k}:{v}' for k, v in sorted(got.items())))
sys.exit(0 if sorted(got) == sorted(want) and set(got.values()) == {n} else 1)
PY
  rm -f "$W/${m}_merged.pt"
  echo "[$(ts)] $L: $OUT"
done
echo "[$(ts)] campaign finished"
