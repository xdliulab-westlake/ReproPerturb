from api import *
from auditor import *
from concurrent.futures import ThreadPoolExecutor
import random
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prompt(task,hist,last):
 return read('config.json')['instruction']+'\n'+json.dumps(dict(task=task,decision_history=hist,previous_audit=last),separators=(',',':'))
def unique(pairs):
 d=dict(pairs)
 if len(d)!=len(pairs):raise ValueError('duplicate key')
 return d
def trial(k):
 task=read('inputs.json')[k];hist=[];last=None
 for i in range(1,4):
  tag=f'{k}_r{i}';f=Path('decisions/'+tag+'.json')
  if f.exists():
   rec=read(f);a=rec['decision']
  else:
   text=prompt(task,hist,last);err=''
   for j in range(3):
    try:
     answer,u=call(tag+'_try'+str(j),text+err,limit=3072)
     a=json.loads(answer,object_pairs_hook=unique);validate(a,set(task['items']))
     rec=dict(decision=a,response_id=u['response_id'],attempt=j)
     save(f,rec);break
    except Exception as e:
     why=str(e) if type(e)==ValueError else type(e).__name__
     save(f'logs/invalid_{tag}_{j}.json',dict(error=why))
     if str(e)=='budget' or j==2:raise
     if isinstance(e,ValueError):err='\nRepair JSON format: '+why
     time.sleep(2)
  check=audit(task['items'],a,hist)
  reason=stop(a,hist,check,last)
  save('audits/'+tag+'.json',dict(summary=check,stop=reason))
  hist.append(a);last=check
  if reason!='continue':return dict(rounds=i,exit=reason)
if __name__=='__main__':
 assert not Path('sealed.json').exists() and not Path('reference').exists()
 for p,h in read('freeze.json').items():assert digest(p)==h
 keys=list(read('inputs.json'))
 with ThreadPoolExecutor(5) as ex:res=dict(zip(keys,ex.map(trial,keys)))
 save('sealed.json',dict(tasks=res,hashes={str(p.as_posix()):digest(p) for folder in ['decisions','audits','prompts','raw_responses'] for p in Path(folder).glob('*.json')}))
 print(res)
