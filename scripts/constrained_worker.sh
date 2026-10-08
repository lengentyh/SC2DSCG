#!/bin/bash
# GPU worker for scripts/constrained_campaign.sbatch (submitted by it; not run by hand).
# Claims tasks from $W/tasks.txt one at a time (atomic mkdir), runs them, marks them
# done, and stops when the job's remaining time is shorter than one task. Any number
# of workers can run at once on any partition: the claim is the only coordination, so
# a worker that dies costs exactly its current task (the driver releases the claim).
#
# Task lines:  c <motif> <idx>   constrained chunk: --per_lg CHUNK_PER_LG for that motif
#              u <lg>            unconstrained PRESENCE_N samples restricted to layer group <lg>
# Env (from the driver): W, R, CKPT_DIR, CKPT_PATH, LG_INFO, CHUNK_PER_LG, BATCH,
#                        PRESENCE_N, PRESENCE_BATCH, PRESENCE_OUT, NEED_MIN.
# (no set -u: conda's activate hooks read unset variables)
. "$R/site.env"
. "$CONDA_SH"; conda activate "$ENV_MAIN"
cd "$R"
export PROJECT_ROOT="$R" HYDRA_JOBS="$W/logs" WANDB_MODE=offline WANDB_DIR="$W/logs"
CKPT_ARGS=(); [ -n "$CKPT_PATH" ] && CKPT_ARGS=(--ckpt_path "$CKPT_PATH")

time_left() {   # seconds left in this job
  local l d=0 h=0 m=0 s=0 a b c
  l=$(squeue -h -j "$SLURM_JOB_ID" -o "%L" 2>/dev/null); [ -z "$l" ] && { echo 0; return; }
  case "$l" in *-*) d=${l%%-*}; l=${l#*-} ;; esac
  IFS=: read -r a b c <<<"$l"
  if [ -n "$c" ]; then h=$a; m=$b; s=$c; else m=$a; s=${b:-0}; fi
  echo $(( d*86400 + 10#$h*3600 + 10#$m*60 + 10#$s ))
}

echo "[worker $SLURM_JOB_ID] $(hostname) $SLURM_JOB_PARTITION $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
n=0
while :; do
  [ "$(time_left)" -lt $(( NEED_MIN * 60 )) ] && { echo "[worker] < ${NEED_MIN} min left, stopping after $n tasks"; break; }
  task=""
  while read -r kind a b; do
    key="${kind}_${a}${b:+_$b}"
    [ -e "$W/done/$key" ] || [ -e "$W/claims/$key" ] && continue
    if mkdir "$W/claims/$key" 2>/dev/null; then
      echo "$SLURM_JOB_ID" > "$W/claims/$key/jobid"; task="$kind $a $b"; break
    fi
  done < "$W/tasks.txt"
  [ -z "$task" ] && { echo "[worker] nothing left to claim, done after $n tasks"; break; }
  read -r kind a b <<<"$task"; key="${kind}_${a}${b:+_$b}"
  echo "[worker] START $key $(date -Is)"
  if [ "$kind" = c ]; then
    o="$W/out/$a/c$b"; mkdir -p "$o"; result="$o/eval_gen_$a.pt"; rm -f "$result"
    python scripts/constrained_generation.py --model_path "$CKPT_DIR" "${CKPT_ARGS[@]}" \
        --motifs "$a" --per_lg "$CHUNK_PER_LG" --lg_weighting uniform --bond_source data \
        --batch_size "$BATCH" --lg_info_path "$LG_INFO" --out_dir "$o" --label "${a}_c$b" \
        > "$W/logs/$key.log" 2>&1
  else
    mkdir -p "$PRESENCE_OUT"; result="$PRESENCE_OUT/eval_gen_lg$a.pt"; rm -f "$result"
    python scripts/generation.py --model_path "$CKPT_DIR" "${CKPT_ARGS[@]}" --dataset alex_2d \
        --out_dir "$PRESENCE_OUT" --num_batches_to_samples $(( PRESENCE_N / PRESENCE_BATCH )) --batch_size "$PRESENCE_BATCH" \
        --restrict_spacegroups "$a" --label "lg$a" > "$W/logs/$key.log" 2>&1
  fi
  if [ $? -eq 0 ] && [ -s "$result" ]; then
    touch "$W/done/$key"; n=$((n + 1)); echo "[worker] OK    $key $(date -Is)"
  else
    echo "$SLURM_JOB_ID" >> "$W/fails/$key"; echo "[worker] FAIL  $key (see logs/$key.log)"
  fi
  rm -rf "$W/claims/$key"
done
