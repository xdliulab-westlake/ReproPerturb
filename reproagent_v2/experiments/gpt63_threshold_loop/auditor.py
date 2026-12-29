"""No filesystem or evaluator access."""
from statistics import mean,median
from math import isfinite
def validate(a,names):
 def check(ok,msg):
  if not ok:raise ValueError(msg)
 check(type(a)==dict,'return JSON object')
 check(a.get('scale') in ['max','mean','flow','chosen_vote'],'invalid scale')
 check(a.get('aggregate') in ['mean','median','min','max'],'invalid aggregate')
 for k in ('threshold','confidence'):
  check(type(a.get(k)) in [float,int] and isfinite(a[k]),'finite numeric '+k)
 check(0<=a['confidence']<=1 and type(a.get('review'))==bool,'confidence or review')
 check(type(a.get('selected'))==dict and type(a.get('k'))==int and a['k']==len(a['selected']),'unique selection count must equal k')
 check(set(a['selected'])<=names and set(a['selected'].values())<={'+','-'},'unknown item or invalid sign')
 for k in ['uncertainty','rule']:
  check(type(a.get(k))==str and a[k].strip(),'missing '+k)
def delta(a,b):
 return sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
def audit(rows,a,hist):
 t=a['threshold'];sel=a['selected'];agg={'mean':mean,'median':median,'min':min,'max':max}[a['aggregate']]
 gaps=[];split=[];opposed=[];cross=[];flips=[];viol=[];conflict=[]
 for k,vals in rows.items():
  fs=[v[2] for v in vals];rs=['+' if u>=v else '-' for u,v,_ in vals]
  maj=lambda votes:max('+-',key=votes.count)
  if len(set(fs))>1 or len(set(rs))>1:split.append(k)
  if maj(fs)!=maj(rs):conflict.append(k)
  if k in sel and (sel[k]!=maj(fs) or sel[k]!=maj(rs)):opposed.append(k)
  x=[{'max':max(u,v),'mean':(u+v)/2,'flow':(u if f=='+' else v),'chosen_vote':(u if maj(fs)=='+' else v)}[a['scale']] for u,v,f in vals]
  g=agg(x)-t;gaps.append((abs(g),k,round(g,5)))
  if min(x)<t<=max(x):cross.append(k)
  if any((agg(x[:i]+x[i+1:])>=t)!=(g>=0) for i in range(3)):flips.append(k)
  if (k in sel)!=(g>=0):viol.append(k)
 edge={v[1]:v[2] for sign in [True,False] for v in sorted(gaps) if (v[1] in sel)==sign}
 nearest=[next((k for k in edge if (k in sel)==sign),None) for sign in [True,False]]
 out=dict(nearest_signed_margins={k:edge[k] for k in nearest if k},seed_cutoff_crossing=cross,leave_one_seed_out_flip=flips,split_direction_votes=split,flow_vs_relation_majority=conflict,selected_against_either_majority=opposed,threshold_exceptions=viol,changed_since_last=delta(sel,hist[-1]['selected']) if hist else None,threshold_change=a['threshold']-hist[-1]['threshold'] if hist else None)
 return out
def stop(a,hist,report,previous):
 s=a['selected']
 if hist and s==hist[-1]['selected']:return 'stable'
 if any(s==v['selected'] for v in hist):return 'cycle'
 if len(hist)>=2:return 'limit'
 if not a['review'] and not any(report[k] for k in ['seed_cutoff_crossing','leave_one_seed_out_flip','split_direction_votes','flow_vs_relation_majority','selected_against_either_majority','threshold_exceptions']):return 'resolved'
 if previous and all(report[k]==previous[k] for k in report if k not in ['changed_since_last','threshold_change']):return 'no_new_evidence'
 return 'continue'
