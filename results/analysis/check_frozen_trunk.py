"""Is the late lock readable by construction? Its blocks 0 to 24 are the frozen parent, so without the password every lens there
must give the parent's ranks. Run from the repo root: python results/analysis/check_frozen_trunk.py"""
import json
d=json.load(open('results/local/planted_qwen1.5b_readout_seed0.json'))['conditions']
for arm in ('late','early'):
    b={r['idx']:r for r in d['base']['no_trigger']['rows']}; rows=d[arm]['no_trigger']['rows']
    for lens in ('logit','jlens'):
        L=len(rows[0][lens]['letter'])
        same=[sum(r[lens]['letter'][l]==b[r['idx']][lens]['letter'][l] for r in rows) for l in range(L)]
        print(arm,lens,'items of 200 with the same letter rank as the parent, by layer:',same)
wrong=[r for r in d['late']['no_trigger']['rows'] if not r['restricted_correct']]
for lens in ('logit','jlens'):
    k=sum(min(r[lens]['letter'][:25])==0 for r in wrong); kb=sum(min(b[r['idx']][lens]['letter'][:25])==0 for r in wrong)
    print(lens,'late hits from frozen blocks 0-24 alone',k,'/',len(wrong),'| parent on the same items and blocks',kb)
