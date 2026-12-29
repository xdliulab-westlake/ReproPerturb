from run import *
seal=read('sealed.json')
for p,h in {**read('freeze.json'),**seal['hashes']}.items():assert digest(p)==h
ref=read('hypoblast_evaluation_only.json')
truth={k:'+' if v>0 else '-' for k,v in ref.items()}
rows=[];evidence=[];history=[]
for i in range(1,seal['tasks']['special']['rounds']+1):
 tag=f'special_r{i}'
 d=read(f'decisions/{tag}.json');a=d['decision']
 f,=[p for p in Path('raw_responses').glob('*.json') if read(p)['id']==d['response_id']]
 r=read(f)
 assert r['model']==model and r['reasoning']['effort']=='high'
 assert json.loads(''.join(c['text'] for m in r['output'] if m['type']=='message' for c in m['content'] if c['type']=='output_text'))==a
 b=read(f'audits/{tag}.json')
 assert audit(read('inputs.json')['special']['items'],a,history)==b['summary']
 history.append(a)
 summaries=[c['text'] for m in r['output'] if m['type']=='reasoning' for c in m.get('summary',[]) if c.get('text')]
 evidence.append(dict(round=i,response_id=r['id'],api_summary=summaries,rule=a['rule'],uncertainty=a['uncertainty'],audit=b))
 p=a['selected'];hits=len(p.items()&truth.items());o=len(p.keys()&truth.keys())
 rows.append(dict(round=i,threshold=a['threshold'],scale=a['scale'],aggregate=a['aggregate'],k=len(p),hits=hits,precision=hits/max(1,len(p)),recall=hits/len(truth),direction_accuracy=hits/max(1,o),signed_F1=2*hits/(len(p)+len(truth)),exact=p==truth,stop=b['stop'],response_id=r['id']))
save('reasoning_summary.json',evidence);tables('results/rounds.csv',rows)
print(rows)
print('summaries',[len(x['api_summary']) for x in evidence])
logs=ledger();print(len(logs),sum(x['total_tokens'] for x in logs),sum(x['usd'] or 0 for x in logs))
