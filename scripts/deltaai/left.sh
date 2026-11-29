.venv/bin/python -c "
import sys; from harness import sweep, trace
O = sys.argv[1]
specs = sweep.select(sweep.expand(sweep.load_manifest('manifests/core-qwen3.5-9b.json')), [3])
n = sweep.retryable_attempts(O)
left = [s['id'] for s in specs if not trace.is_complete(trace.episode_paths(O, s['id'])[1])]
ex = [e for e in left if n[e] >= sweep.U14_ATTEMPTS]
print('SEED3', len(specs), 'LEFT', len(left), 'EXHAUSTED', len(ex), 'RUNNABLE', len(left) - len(ex))
" "$1" 2>/dev/null
