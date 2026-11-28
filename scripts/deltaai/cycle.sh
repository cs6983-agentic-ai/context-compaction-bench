#!/bin/bash
# One cycle of the SEED-3 sweep loop on DeltaAI (A2/D56) (GH200, ghx4-interactive, 2 h jobs; one job at a time).
# State lives in $D/state.$SLOT (JOB NJOBS FAILS STALL PREV); JOB "-" = no job yet.
#   cycle.sh first  -> submit the first job of this slot (only if JOB is "-"), then exit
#   cycle.sh cycle  -> wait until the current job leaves the queue, check it, submit the next one (or stop), then exit
# Exit 0 = normal; 10 = DONE; 11 = HANDED OFF (last episodes left to the other slot); 20 = STOP; 30 = SSH problem.
# Job cap: 5 seed-3 jobs. Every job, the first included, uses SUB (no probe; no first_sub.txt in this folder).
# EDIT ONLY WHILE NO LOOP RUNS (bash reads a running script by byte offset).
# Repo copy of the driver that ran from a /private/tmp scratchpad (fp4-35k.12); see README.md.
# D = the folder that holds these scripts AND the loop state (state.gh, loop.log, lock dirs).
# Default: this script's own folder. Run from a durable copy outside the repo (README.md).
D=${SEED3_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# Pinned run identity. Another RUN_NAME writes into a different results folder; another
# EXPECT_SHA makes sweep.sbatch refuse to start (or run other code). If the caller's
# environment sets either one to anything else, stop before touching DeltaAI.
PIN_RUN_NAME=core-qwen3.5-9b-seed3-dtai
PIN_EXPECT_SHA=7a71618
if [ "${RUN_NAME:-$PIN_RUN_NAME}" != "$PIN_RUN_NAME" ] || [ "${EXPECT_SHA:-$PIN_EXPECT_SHA}" != "$PIN_EXPECT_SHA" ]; then
  echo "$(date '+%m-%d %H:%M') [gh] STOP: RUN_NAME=$RUN_NAME EXPECT_SHA=$EXPECT_SHA differ from pinned $PIN_RUN_NAME $PIN_EXPECT_SHA" | tee -a "$D/loop.log"; exit 20
fi
# results folder on DeltaAI; the ~ is expanded by the remote shell (left.sh's argument), not here
# shellcheck disable=SC2088
OUT="~/ccb-results/sweep/$PIN_RUN_NAME"
SLOT=gh; PART=ghx4-interactive; OTHER=none; HOST=deltaai
ST="$D/state.$SLOT"
NAME=fp4-core-s3
SUB="cd ~/ccb && sbatch --parsable --account=bjff-dtai-gh --partition=$PART --time=02:00:00 --array=0 --job-name=$NAME --export=ALL,EXPECT_SHA=$PIN_EXPECT_SHA,MANIFEST=manifests/core-qwen3.5-9b.json,RUN_NAME=$PIN_RUN_NAME,SEEDS=3,N_SHARDS=1,N_WORKERS=10,STOP_AFTER=6900 slurm/sweep.sbatch"
MAXJOBS=5
read JOB NJOBS FAILS STALL PREV < "$ST"
total(){ awk '{n+=$2} END{print n+0}' "$ST"; }
log(){ echo "$(date '+%m-%d %H:%M') [$SLOT] $*" | tee -a "$D/loop.log"; }
# ssh with retries on connection failure (ssh's own exit status 255), not on the remote command's errors
sshd(){ local i r rc; for i in 1 2 3 4 5 6 7 8 9 10; do r=$(ssh -o BatchMode=yes -o ConnectTimeout=30 $HOST "$1" 2>&1); rc=$?; if [ $rc -eq 255 ]; then sleep 60; else printf '%s' "$r"; return 0; fi; done; log "SSH PROBLEM (control connection down?)"; kill -TERM $$; exit 30; }
outf(){ echo "~/ccb/slurm-$NAME-${1}_0.out"; }
# state of job $1: a live state, "" once sacct shows it ended, or UNKNOWN (keep waiting) if neither is clear
qstate(){ local s a; s=$(sshd "squeue -h -j $1 -o %T 2>/dev/null | head -1"); case "$s" in ''|*[!A-Z_]*) s="";; esac
  [ -n "$s" ] && { printf '%s' "$s"; return; }
  a=$(sshd "sacct -j $1 -X -n -P -o State 2>/dev/null | head -1 | cut -d' ' -f1")
  case "$a" in PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|SUSPENDED|RESIZING) printf '%s' "$a";;
    COMPLETED|FAILED|CANCELLED*|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE) printf '';;
    *) printf 'UNKNOWN';; esac; }
remaining(){ local left; left=$(sshd "cd ~/ccb && bash -s $OUT" < "$D/left.sh"); R=$(echo "$left" | awk '{print $NF}'); LEFT="$left"; }
# a job of ours already queued on this partition (submitted but not recorded, e.g. ssh dropped after sbatch)
queued(){ sshd "squeue -h -u \$USER -p $PART -n $NAME -o %F 2>/dev/null | head -1" | grep -E '^[0-9]+$'; }
# lock shared by both slots around the cap check + submit (pid inside; broken if that pid is gone)
lock(){ local L="$D/submit.lockdir" i; for i in $(seq 1 120); do
    if mkdir "$L" 2>/dev/null; then echo $$ > "$L/pid"; return 0; fi
    p=$(cat "$L/pid" 2>/dev/null); [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null && rm -rf "$L"; sleep 5; done; return 1; }
unlock(){ rm -rf "$D/submit.lockdir"; }

# submit the next job of this slot, or adopt one already queued; R = runnable before it
submit_next(){
  local i r NEW=""
  # end of the sweep: if few episodes remain and the other slot has a live job, leave them to it
  read OJOB _ < "$D/state.$OTHER" 2>/dev/null
  if [ "$R" -le 10 ] && [ -n "$OJOB" ] && [ "$OJOB" != - ]; then
    os=$(qstate "$OJOB"); case "$os" in ''|UNKNOWN) ;; *) log "HANDED OFF: $R runnable left and the $OTHER job $OJOB is $os"; exit 11;; esac
  fi
  lock || { log "STOP: submit lock busy for 10 min"; exit 20; }
  trap unlock EXIT
  [ "$(total)" -ge $MAXJOBS ] && { log "STOP: job cap $MAXJOBS reached"; exit 20; }
  for i in $(seq 1 60); do
    NEW=$(queued); [ -n "$NEW" ] && { log "found job $NEW already queued on $PART; adopting it"; break; }
    if [ "$NJOBS" -eq 0 ] && [ -s "$D/first_sub.txt" ]; then r=$(sshd "$(cat "$D/first_sub.txt")"); else r=$(sshd "$SUB"); fi
    NEW=$(echo "$r" | grep -oE '^[0-9]+(;|$)' | tail -1 | tr -d ';')
    [ -n "$NEW" ] && break
    log "submit refused: $(echo "$r" | tr '\n' ' ' | cut -c1-200)"; sleep 120
  done
  [ -z "$NEW" ] && { log "STOP: could not submit for 2 h"; exit 20; }
  NJOBS=$((NJOBS+1))
  echo "$NEW $NJOBS $FAILS $STALL $R" > "$ST"
  unlock; trap - EXIT
  log "submitted job $NEW on $PART (#$NJOBS); runnable before it: $R"
}

if [ "$1" = first ]; then
  [ "$JOB" = - ] || { log "first: slot already has job $JOB"; exit 0; }
  remaining
  case "$R" in ''|*[!0-9]*) log "STOP: could not read remaining episodes ($LEFT)"; exit 20;; esac
  [ "$R" -eq 0 ] && { log "DONE: seed 3 has no runnable episodes left"; exit 10; }
  submit_next; exit 0
fi

# cycle: wait for the job to fully leave the queue
last=""
while :; do
  st=$(qstate "$JOB")
  [ "$st" != "$last" ] && log "job $JOB ${st:-left queue}"; last="$st"
  [ -z "$st" ] && break
  sleep 120
done
OF=$(outf "$JOB")
acct=$(sshd "sacct -j $JOB -X -n -P -o State,ExitCode,Elapsed,NodeList | head -1")
state=${acct%%|*}; state=${state%% *}; rc=$(echo "$acct" | cut -d'|' -f2 | cut -d: -f1)
pre=$(sshd "grep -c '^STOP_AFTER=' $OF 2>/dev/null; true" | head -1); case "$pre" in ''|*[!0-9]*) pre=0;; esac
own=$(sshd "grep -oE '; [0-9]+ run now' $OF 2>/dev/null | tail -1 | grep -oE '[0-9]+'; true" | head -1); case "$own" in ''|*[!0-9]*) own=0;; esac
tailline=$(sshd "grep -E 'finished \\(' $OF 2>/dev/null | tail -1 | cut -c1-160; true")
remaining
log "job $JOB ended: $acct | prechecks=$pre | ran $own | $LEFT | last: $tailline"
case "$R" in ''|*[!0-9]*) log "STOP: could not read remaining episodes ($LEFT)"; exit 20;; esac
[ "$R" -eq 0 ] && { log "DONE: seed 3 has no runnable episodes left"; exit 10; }
# a job cancelled before it started has no .out: stop on its state, not as a precheck failure
case "$state" in CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL) log "STOP: job state $state"; exit 20;; esac
[ "$pre" -eq 0 ] && { log "STOP: pre-start checks failed (no STOP_AFTER line)"; exit 20; }
{ [ "$rc" = 2 ] || [ "$rc" = 3 ]; } && { log "STOP: setup error exit $rc"; exit 20; }
if [ "$state" = FAILED ]; then FAILS=$((FAILS+1)); [ $FAILS -ge 2 ] && { log "STOP: two failed jobs in a row"; exit 20; }; else FAILS=0; fi
# progress = episodes this job itself ran (the other slot's work does not count)
if [ "$own" -eq 0 ]; then STALL=$((STALL+1)); else STALL=0; fi
[ $STALL -ge 2 ] && { log "STOP: no progress across 2 jobs of this slot"; exit 20; }
submit_next
exit 0
