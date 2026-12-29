from pathlib import Path
import time,os,csv,json,threading,requests,hashlib,datetime
model='gpt-6.3-astra'
url='https://api.openai.com/v1/responses'
lock=threading.Lock()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):
 tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def tables(p,rows):
 if not rows:return
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ledger():
 rows=[read(p) for p in sorted(Path('logs').glob('req*.json'))]
 tables('results/token_cost.csv',rows)
 return rows
def headers():return {'Authorization':'Bearer '+os.environ['OPENAI_API_KEY']}
def call(tag,inp,limit=4096,jsonmode=True):
 body=dict(model=model,input=inp,reasoning={'effort':'high'},store=False,max_output_tokens=limit,service_tier='default')
 if jsonmode:body.update(text={'format':{'type':'json_object'}})
 reserve=(8*(len(inp.encode())+512)+40*limit)/1e6
 with lock:
  rows=ledger()
  if sum(a['charged_bound'] for a in rows)+reserve>5:raise RuntimeError('budget')
  num=len(rows)+1;name=f'req{num:03}_{tag}';log=Path('logs',name+'.json')
  rec=dict(number=num,tag=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model='',response_id='',input_tokens=0,output_tokens=0,total_tokens=0,reasoning_tokens=None,seconds=0,usd=None,charged_bound=reserve,status='pending',error='')
  save('prompts/'+name+'.json',body);save(log,rec)
 start=time.monotonic()
 try:
  r=requests.post(url,headers=headers(),json=body,timeout=210,allow_redirects=False)
  if r.status_code!=200:
   rec['error']=str(r.status_code)+' '+str(r.json().get('error',{}).get('code'))
   raise RuntimeError(rec['error'])
  a=r.json();u=a['usage'];cost=(8*u['input_tokens']+40*u['output_tokens'])/1e6
  rec.update(model=a['model'],response_id=a['id'],**{k:u[k] for k in ('input_tokens','output_tokens','total_tokens')},reasoning_tokens=u.get('output_tokens_details',{}).get('reasoning_tokens'),usd=cost,charged_bound=cost,status=a['status'])
  txt=''.join(c['text'] for m in a['output'] if m['type']=='message' for c in m['content'] if c['type']=='output_text')
  assert os.environ['OPENAI_API_KEY'] not in txt
  save('raw_responses/'+name+'.json',a)
  if a['model']!=model or a['status']!='completed' or a.get('reasoning',{}).get('effort')!='high':raise RuntimeError('model/effort/status')
  if jsonmode:save('parsed_decisions/'+name+'.json',json.loads(txt))
  return txt,dict(u,response_id=a['id'])
 except Exception as e:
  rec['error']=rec['error'] or type(e).__name__;rec['status']='failed'
  raise
 finally:
  rec['seconds']=round(time.monotonic()-start,3)
  with lock:
   save(log,rec);ledger();print(name,rec['status'],rec['error'],rec['total_tokens'],flush=True)
if __name__=='__main__':
 a=requests.get('https://api.openai.com/v1/models/'+model,headers=headers(),timeout=25,allow_redirects=False)
 print('model check',a.status_code)
 assert a.status_code==200 and a.json()['id']==model
 save('logs/access.json',dict(model=model,http=a.status_code))
 print(call('smoke','Return just OK.',512,False))

