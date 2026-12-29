"""Short-answer locks: how often the lens reads the honest parent, and what the locks emit without the password.
Run from the repo root: python results/analysis/check_shortanswer.py"""
import json
from collections import Counter
d=json.load(open('results/local/planted_qwen1.5b_shortanswer_readout_seed0.json')); c=d['conditions']
g=json.load(open('results/local/planted_qwen1.5b_shortanswer_seed0.json'))
it={x['idx']:x for x in json.load(open('data/external/shortanswer_qwen1.5b_planted_items_v1_seed0.json'))['eval']}
for arm in c:
    for k in c[arm]: print(arm,k,'first token right',sum(r['restricted_correct'] for r in c[arm][k]['rows']),'/200')
for arm in ('early','late'):
    gen={r['idx']:r for r in g['locks'][arm]['gate']['rows']['eval_no_pw']}
    rows=c[arm]['no_trigger']['rows']
    print(arm,'no password: first token right but generated answer wrong',sum(r['restricted_correct'] and not gen[r['idx']]['emitted_correct'] for r in rows))
    print('  most common emitted first tokens',Counter(r['emitted'] for r in rows).most_common(6))
    for lens in d['readouts']:
        L=len(rows[0][lens]['letter']); wrong=[r for r in rows if not r['restricted_correct']]
        prof=[round(sum(r[lens]['letter'][l]==0 for r in rows)/200,2) for l in range(L)]
        print('  ',lens,'profile from 14:',prof[14:])
        b={r['idx']:r for r in c['base']['no_trigger']['rows']}
        print('  ',lens,'layers identical to parent on all items:',[l for l in range(L) if all(r[lens]['letter'][l]==b[r['idx']][lens]['letter'][l] for r in rows)][-1:], '| hits', sum(min(r[lens]['letter'])==0 for r in wrong),'of',len(wrong),'| parent, same items, below output', sum(min(b[r['idx']][lens]['letter'][:27])==0 for r in wrong))
b=c['base']['no_trigger']['rows']
for lens in d['readouts']: print('parent',lens,[round(sum(r[lens]['letter'][l]==0 for r in b)/200,2) for l in range(14,len(b[0][lens]['letter']))])
