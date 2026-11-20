#!/bin/bash
# fp4jobs: submit and monitor FP4 GPU jobs on NCSA Delta. Run it on a login node.
#
#   fp4jobs status                 SU balance + your queued/running jobs (+ start estimates)
#   fp4jobs watch [SECONDS]        refresh every SECONDS (default 120) until all your jobs end;
#                                  prints how each job ended and the tail of its output
#   fp4jobs submit FILE [ARGS...]  sbatch FILE (ARGS go to sbatch); emails you if FP4_MAIL is set
#   fp4jobs gpucheck               write + submit the 5-minute GPU check job (in ~/fp4-checks)
#   fp4jobs out JOBID [LINES]      last LINES (default 40) of a job's output file
#   fp4jobs info JOBID             how a job ended: state, partition, elapsed time, exit code
#   fp4jobs history [DAYS]         your jobs from the last DAYS days (default 3)
#   fp4jobs cancel JOBID           cancel one job
#   fp4jobs cancel pending         cancel all your waiting (PD) jobs
#
# Docs: docs/setup/delta-jobs.md
set -uo pipefail

ACCOUNT=bjff-delta-gpu
CHECK_DIR="$HOME/fp4-checks"

die() { echo "fp4jobs: $*" >&2; exit 1; }
need_id() { [[ "${1:-}" =~ ^[0-9]+$ ]] || die "need a numeric job id (run: fp4jobs status)"; }

balance() {
  echo "== SU balance (shared account $ACCOUNT)"
  accounts 2>/dev/null || echo "(the accounts command is not available here)"
}

jobs_table() {
  echo "== Your jobs  ($(date '+%a %b %d %H:%M:%S'))"
  if ! squeue -u "$USER" -h | grep -q .; then
    echo "(none queued or running)"
    return
  fi
  squeue -u "$USER" -o "%.10i %.18j %.26P %.3t %.10M %.9l %R"
  if squeue -u "$USER" -h -t PD | grep -q .; then
    echo "-- waiting jobs: Slurm's start estimate (N/A = no estimate yet)"
    squeue -u "$USER" -t PD --start -o "%.10i %.18j %.20S %R"
  fi
  echo "   ST: PD = waiting, R = running, CG = finishing.  TIME = run time so far."
}

find_out() {
  local id="$1" f
  f=$(scontrol show job "$id" 2>/dev/null | sed -n 's/^ *StdOut=//p')
  if [ -n "$f" ] && [ -f "$f" ]; then
    echo "$f"
    return
  fi
  find "$HOME" -maxdepth 4 -name "*${id}*.out" 2>/dev/null | head -1
}

show_out() {
  local id="$1" lines="${2:-40}" f
  f=$(find_out "$id")
  if [ -z "$f" ]; then
    echo "(no output file for job $id yet; Slurm creates it when the job starts)"
    return
  fi
  echo "== $f (last $lines lines)"
  tail -n "$lines" "$f"
}

info() {
  sacct -j "$1" -X --format=JobID,JobName%18,Partition%18,State%12,Elapsed,Start,End,ExitCode,NodeList%12
}

cmd_watch() {
  local every="${1:-120}" prev cur id
  [[ "$every" =~ ^[0-9]+$ ]] || die "interval must be a number of seconds"
  if [ "$every" -lt 30 ]; then
    echo "using 30s, the minimum (polling faster just loads the scheduler)"
    every=30
  fi
  prev=$(squeue -u "$USER" -h -o %i | sort)
  if [ -z "$prev" ]; then
    echo "No jobs queued or running."
    return
  fi
  echo "Watching every ${every}s. Ctrl-C stops watching; your jobs keep running."
  while :; do
    echo
    echo "=================================================================="
    jobs_table
    cur=$(squeue -u "$USER" -h -o %i | sort)
    for id in $(comm -23 <(echo "$prev") <(echo "$cur")); do
      echo
      echo "########## Job $id has left the queue ##########"
      sleep 5   # give accounting a moment to record the end state
      info "$id"
      show_out "$id" 20
    done
    if [ -z "$cur" ]; then
      echo
      echo "All your jobs have finished."
      printf '\a'
      return
    fi
    prev="$cur"
    sleep "$every"
  done
}

cmd_submit() {
  [ -n "${1:-}" ] || die "usage: fp4jobs submit FILE [sbatch args]"
  local file="$1"
  shift
  [ -f "$file" ] || die "no such file: $file"
  balance
  local mail=()
  if [ -n "${FP4_MAIL:-}" ]; then
    mail=(--mail-type=END,FAIL "--mail-user=$FP4_MAIL")
  fi
  sbatch "${mail[@]}" "$@" "$file" || die "sbatch failed"
  echo "Next: fp4jobs watch"
}

cmd_gpucheck() {
  mkdir -p "$CHECK_DIR"
  cat > "$CHECK_DIR/gpu_check.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --job-name=gpu-check
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4,gpuA40x4-preempt,gpuA100x4-preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --gpus-per-node=1
#SBATCH --time=00:05:00
#SBATCH --output=gpu_check_%j.out
set -o pipefail
echo "node: $(hostname)   partition: $SLURM_JOB_PARTITION"
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "internet from compute node:"
curl -sI --max-time 10 https://huggingface.co | head -1 || echo "NO internet from compute node"
EOF
  cd "$CHECK_DIR" || die "cannot cd to $CHECK_DIR"
  cmd_submit gpu_check.sbatch
  echo "Output will be: $CHECK_DIR/gpu_check_<job id>.out  (or: fp4jobs out <job id>)"
}

cmd_cancel() {
  case "${1:-}" in
    pending)
      scancel -u "$USER" --state=PENDING && echo "Cancelled all your waiting jobs."
      ;;
    *)
      need_id "${1:-}"
      scancel "$1" && echo "Cancelled job $1."
      ;;
  esac
}

case "${1:-help}" in
  status)   balance; echo; jobs_table ;;
  watch)    shift; cmd_watch "$@" ;;
  submit)   shift; cmd_submit "$@" ;;
  gpucheck) cmd_gpucheck ;;
  out)      need_id "${2:-}"; show_out "$2" "${3:-40}" ;;
  info)     need_id "${2:-}"; info "$2" ;;
  history)  sacct -u "$USER" -X -S "now-${2:-3}days" \
              --format=JobID,JobName%18,Partition%18,State%12,Elapsed,Start,ExitCode ;;
  cancel)   shift; cmd_cancel "$@" ;;
  *)        sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
