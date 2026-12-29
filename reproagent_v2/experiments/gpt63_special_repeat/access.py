from api import *
r=requests.get('https://api.openai.com/v1/models/'+model,headers=headers(),timeout=25,allow_redirects=False)
print('HTTP',r.status_code)
try:code=r.json().get('error',{}).get('code')
except Exception:code='not_json'
save('logs/check.json',dict(http=r.status_code,code=code,model=model))
if r.status_code!=200 or r.json()['id']!=model:raise SystemExit(1)
save('logs/access.json',dict(model=model,http=200))
call('smoke','Return just OK.',1024,False)
