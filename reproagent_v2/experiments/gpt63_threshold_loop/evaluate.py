from run import *
from collections import Counter
seal=read('sealed.json')
for p,h in {**read('freeze.json'),**seal['hashes']}.items():assert digest(p)==h
tasks=read('inputs.json');records=ledger()
assert set(tasks)==set(seal['tasks']) and len(tasks)==12
links={r['response_id']:r for r in records if r['response_id']}
assert len(links)==sum(bool(r['response_id']) for r in records)
for k,task in tasks.items():
 hist=[];prev=None
 for i in range(1,1+seal['tasks'][k]['rounds']):
  tag=f'{k}_r{i}';rec=read('decisions/'+tag+'.json');a=rec['decision']
  validate(a,set(task['items']))
  r=links[rec['response_id']];file=f"req{r['number']:03}_{r['tag']}.json"
  req=read('prompts/'+file);resp=read('raw_responses/'+file)
  assert req['input'].startswith(prompt(task,hist,prev))
  assert resp['model']==model and resp['reasoning']['effort']=='high' and resp['id']==rec['response_id']
  assert json.loads(''.join(c['text'] for m in resp['output'] if m['type']=='message' for c in m['content'] if c['type']=='output_text'))==a
  out=audit(task['items'],a,hist);reason=stop(a,hist,out,prev)
  assert read('audits/'+tag+'.json')==dict(summary=out,stop=reason)
  assert reason==('continue' if i<seal['tasks'][k]['rounds'] else seal['tasks'][k]['exit'])
  hist.append(a);prev=out
ref=read('reference/panel.json')
special={k:'+' if v>0 else '-' for k,v in read('reference/hypoblast_evaluation_only.json').items()}
assert set(ref)==set(tasks)-{'special'}
def score(pred,t):
 hit=len(pred.items()&t.items());n=len(pred);m=len(t);over=len(pred.keys()&t.keys())
 return dict(true_k=m,hits=hit,intersection=over,precision=hit/n if n else 0,recall=hit/m,signed_f1=2*hit/(m+n),direction_accuracy=hit/over if over else 'N/A',exact=pred==t,extra=' '.join(sorted(pred.keys()-t.keys())),missing=' '.join(sorted(t.keys()-pred.keys())),wrong_sign=' '.join(sorted(x for x in pred.keys()&t.keys() if pred[x]!=t[x])))
rows=[];final=[];first=[];wide=[]
for key,task in tasks.items():
 t=special if key=='special' else ref[key]['truth']
 if key!='special':assert task['target']==ref[key]['celltype']
 cnt=seal['tasks'][key]['rounds'];trial=[]
 for i in range(1,cnt+1):
  tag=f'{key}_r{i}';d=read('decisions/'+tag+'.json');a=d['decision'];pred=a['selected']
  req=[r for r in records if r['tag'].startswith(tag+'_')]
  au=read('audits/'+tag+'.json');z=au['summary']
  match=[k for k,r in ref.items() if r['celltype']==task['target'] and r['truth']==pred] if key!='special' else []
  trial.append(dict(task=key,round=i,start=task['start'],target=task['target'],threshold=a['threshold'],scale=a['scale'],aggregate=a['aggregate'],predicted_k=a['k'],items=' '.join(pred),directions=' '.join(pred.values()),confidence=a['confidence'],review=a['review'],**score(pred,t),matched=' '.join(match),changed=' '.join(z['changed_since_last'] or []),exceptions=' '.join(z['threshold_exceptions']),exit=au['stop'],tokens=sum(x['total_tokens'] for x in req),usd=sum(x['usd'] or 0 for x in req),response_id=d['response_id']))
 first.append(trial[0]);final.append(trial[-1]);rows.extend(trial)
 for i in range(cnt+1,4):rows.append({x:key if x=='task' else i if x=='round' else 'N/A' for x in trial[0]})
 for field in trial[0]:
  wide.append(dict(task=key,metric=field,**{f'round_{i+1}':trial[i][field] if i<cnt else 'N/A' for i in range(3)}))
for n,rs in [('rounds',rows),('comparison',wide),('first',first),('final',final)]:tables('results/'+n+'.csv',rs)
summary=[]
for phase,data in [('one_shot',first),('loop',final)]:
 group=[x for x in data if x['task']!='special']
 count=lambda k:sum(x[k] for x in group)
 h=count('hits');n=count('predicted_k');m=count('true_k')
 summary.append(dict(phase=phase,classes6=len(set(x['target'] for x in group if x['matched'])),exact11=count('exact'),hits37=h,reported=n,precision=h/n,recall=h/m,signed_f1=2*h/(m+n),direction_accuracy=h/count('intersection'),correct_k=sum(x['true_k']==x['predicted_k'] for x in group)))
tables('results/panel.csv',summary)
print(summary)
for a,b in zip(first,final):print(a['task'],a['threshold'],b['threshold'],a['predicted_k'],b['predicted_k'],a['hits'],b['hits'],b['round'],b['exit'],b['extra'],b['missing'],b['wrong_sign'])
print('cost',len(records),len(links),[sum(x[k] or 0 for x in records) for k in ['input_tokens','output_tokens','total_tokens','reasoning_tokens','usd','charged_bound']])
