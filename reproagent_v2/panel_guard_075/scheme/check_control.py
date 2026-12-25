from pathlib import Path
import sys, json, math, itertools, collections
base=Path(__file__).resolve().parents[1]
r=base.parent/'downstream_075'
sys.path[:0]=[str(base),str(r)]
from run import rows, consensus
from replay import Cache
from benchmark import choose,summarize,ranks
s=consensus(rows(r/'inputs/rankings.csv'))
m={v['drug']:(v['pathway'],'+' if float(v['sign'])>0 else '-') for v in rows(r/'inputs/drug_pathway_sign.csv')}
c=Cache()
good=[k for k,l in c.names.items() if s<={m[v] for v in l}]
assert len(good)==4 and len(c.names)==323
q={i:c.lookup(k) for i,k in enumerate(good)}
measures=summarize(q)
rank_sums=sum(ranks(values) for values in zip(*measures.values()))
assert list(rank_sums)==[5]*4
choices=collections.Counter(choose({k:q[k] for k in order}) for order in itertools.permutations(q))
summary=dict(rank_sums=rank_sums.tolist(),eligible=len(q),uniform_random_16_any=1-math.comb(319,16)/math.comb(323,16),
             possible_winners=len(choices),permutation_wins=sorted(choices.values()),
             means=[sum(measures[k][i]*n for k,n in choices.items())/24 for i in (0,1)])
print(json.dumps(summary,indent=2))
log=[]
for j in range(3):
 t=json.load(open(r/f'traces/agent_factor_v2/adaptive_{j}.json'))
 for i,x in enumerate(t['rounds']):
  d=x['decision']
  log.append([j,i+1,d['ids'],d['evidence'],x['result']['recommendation'],round(x['result']['proportion'],5),round(x['result']['cosine'],5),{k:len(v) for k,v in x['evaluation']['audit'].items()}])
  print(log[-1])
Path(__file__).with_name('control.json').write_text(json.dumps(dict(control=summary,trace=log),indent=2))
