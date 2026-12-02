#!/usr/bin/env bash
# Round 10 (docs/methods/r10.md): one scripts/agg_run.py worker per allocated core running scripts/r10_eval.py, pinned
# with taskset, each claiming instances from its shared list until none is left (any number of these jobs can run at
# once). Every process is single-threaded.
#   exploration:  python3 scripts/pace/pgu_guard.py submit --kind cpu --name r10-x1 --cpus 8 --mem 64G --time 02:00:00 \
#       --export "PHASE=xval,RES=results/r10/x1,METHODS=full@0.1%~acert:ens5+x:0.05~..." scripts/pace/pgu_r10.sbatch
#   (METHODS: a list separated by "~", since sbatch --export splits on commas)
#SBATCH -N 1 --ntasks=1
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/pace/trm_env.sh"
echo "node $(hostname): $(lscpu | sed -n 's/^Model name: *//p'), threads per core $(lscpu | sed -n 's/^Thread(s) per core: *//p')"
: "${PHASE:?PHASE=xval, val or test}"
: "${RES:?RES=results/r10/<pass>}"
: "${METHODS:?METHODS=a ~-separated list}"
read -r -a CPUS <<< "$(python3 -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))')"
echo "allocated CPUs: ${CPUS[*]}"
mkdir -p "$RES/$PHASE"
pids=()
for w in "${!CPUS[@]}"; do
  tag="j${SLURM_JOB_ID}w$w"
  taskset -c "${CPUS[$w]}" python3 scripts/agg_run.py --phase "$PHASE" --tag "$tag" --res "$RES" \
    --script scripts/r10_eval.py --methods "${METHODS//\~/,}" > "$RES/$PHASE/worker_$tag.out" 2>&1 & pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "R10 $PHASE DONE (${#pids[@]} workers): $fail failed"
[ "$fail" = 0 ]
