# Per-task fixed trigger B = P + 0.25*D_ref (D_ref = median live-dialogue tokens over the task's
# reference trials, no-refetch variant). Apply B to every trial, both no-refetch (lower) and
# gpt-4.1-like refetch (upper) trajectories. Qwen-token estimates (index 2).
import json, statistics as st, sys, collections
d = json.load(open(sys.argv[1])); ep = d['episodes']; S = d['samples']
prov = json.load(open(sys.argv[2]))
q = lambda xs,p: sorted(xs)[int(p*(len(xs)-1))]
for dom, key in [('retail','pool'),('airline','all26')]:
    tasks = S[dom][key]; Bs=[]; Ps=[]; Ds=[]
    for var in ('lower','upper'):
        n=f=0; frac=[]; ut=[]; maxout_gt={0.3:0,0.5:0,0.7:0}
        for t in tasks:
            e = ep[dom][t]; P = sum(x[2] for x in e['preload'])
            Dref = st.median(sum(x[2] for x in tr['lower'][1:]) for tr in e['trials'])
            B = P + 0.25*Dref
            if var=='lower': Bs.append(B); Ps.append(P); Ds.append(Dref)
            for tr in e['trials']:
                live = tr[var][1:]; D = sum(x[2] for x in live); n+=1
                biggest = max([x[2] for x in live if x[0]=='t'] + [0])
                for r in maxout_gt: maxout_gt[r] += biggest > r*B
                h = P + tr[var][0][2]; cum=0; u=0
                for m in live:
                    if m[0]=='a' and h > B:
                        f+=1; frac.append(cum/D); ut.append(u); break
                    h += m[2]; cum += m[2]; u += m[0]=='u'
        print(f"{dom} {var}: fires {f}/{n}={f/n:.0%}; first fire at dialogue% med {q(frac,.5):.0%} (p25 {q(frac,.25):.0%}); user turns before med {q(ut,.5)} (p25 {q(ut,.25)}); trials with a live tool output > r*B: " + ", ".join(f"r={r}:{v}" for r,v in maxout_gt.items()))
    print(f"{dom}: tasks={len(tasks)} P med {st.median(Ps):.0f} max {max(Ps):.0f}; Dref med {st.median(Ds):.0f}; B med {st.median(Bs):.0f} (p25 {q(Bs,.25):.0f}, p75 {q(Bs,.75):.0f}); targets r*B med: " + ", ".join(f"{r}:{st.median(Bs)*r:.0f}" for r in (0.3,0.5,0.7)))
    rows = prov[dom]['rows']; tk = set(tasks)
    sel = [r for r in rows if str(r.get('task', r.get('task_id'))) in tk and not r['low_info']]
    c = collections.Counter(r['label'] for r in sel)
    print(f"{dom}: high-info leaves in sample {len(sel)}: {dict(c)}; user-stated (user+both) {c['user']+c['both']}")
    print()
