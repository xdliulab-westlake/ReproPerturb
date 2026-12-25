"""Verify the same settings across seeds and independently reconstruct both scoring routes."""
from pathlib import Path
import json, csv, sys
import numpy as np
import torch

O=Path(__file__).resolve().parent
R=O.parents[1]/'reproductions/hypo17_unified_release_20261027_retrain_20261109'
B=O/'run'
sys.path.insert(0,str(B/'src'))
from hypo_release.unified import examples
from hypo_release.shared_math import kernel,combine

def read(f):
    return json.loads(f.read_text())

def save_csv(name,rows):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

assert (B/'RESULTS.json').read_bytes()==(R/'run/RESULTS.json').read_bytes()
cfg0=read(B/'SHARED_CONFIG.json')
prior=read(B/'SHARED_UNKNOWN_K.json')
folds=read(B/'SHARED_FOLDS.json')
truth={p:'+' if v>0 else '-' for p,v in read(B/'experiments/combination_growth/data/hypoblast_evaluation_only.json').items()}
baseline=read(R/'training/seed43/split_manifest.json')
table=[]; scores=[]
for seed in [43,44,45]:
    ck=torch.load(B/f'weights/seed{seed}.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==150
    if seed==43: flowconfig=ck['config']
    split=read(R/f'training/seed{seed}/split_manifest.json')
    for k in ['train_samples','val_samples','test_samples']:
        assert split[k]==baseline[k]
    print('flow config differences',seed,[k for k in ck['config'] if str(ck['config'][k])!=str(flowconfig.get(k))])
    tr,te,paths,groups=examples(seed)
    assert [e.sample_id for e in tr]==folds['train_ids'] and len(tr)==77 and len(te)==11
    if seed==43: panel=[e.sample_id for e in te]
    assert [e.sample_id for e in te]==panel
    for name,amp,direct in [('run',1.5,.75),('uniform075',.75,.75),('uniform150',1.5,1.5),('uniform025',.25,.25)]:
        p=O/name
        cfg=read(p/'SHARED_CONFIG.json')
        assert cfg['variant']=={.25:'low',.75:'original',1.5:'high'}[amp]
        assert all(cfg[k]==cfg0[k] for k in ['kernel','identity_alpha','direction_alpha'])
        assert read(p/'SHARED_FOLDS.json')==folds
        m=p/f'models/seed{seed}'
        assert read(m/'CONFIG.json')=={'relation':cfg,'unknown_k':prior}
        context=p/f'forward/seed{seed}/contextual'
        info=read(context/'summary.json')
        assert (info['context_count'],info['tail_fraction'],info['activity_strength'])==(64,.1,direct)
        dirs={r['pathway']:r['predicted_direction'] for r in csv.DictReader((context/'pathway_ranking.csv').open())}
        result=read(p/'RESULTS.json')[str(seed)]
        six=result['hypoblast']
        raw=np.load(p/f'features/seed{seed}/six_{amp}.npy').astype(float)
        assert raw.shape[0]==64
        state=dict(np.load(m/'kernel_model.npz'))
        x=(raw-state['mean'])/state['std']
        x[:,61:]=raw[:,61:]
        kernel_scores=kernel(x,state['train'],cfg['kernel'])@state['weight']
        signed=combine(kernel_scores,raw,cfg['identity_alpha'],cfg['direction_alpha'])
        values=np.sort(signed,axis=0)[-7:].mean(axis=0).reshape(17,2)
        order=sorted(range(17),key=lambda i:(-values[i].max(),paths[i]))
        chosen=[]
        for rank,i in enumerate(order,1):
            path=paths[i]
            row=six['rankings'][rank-1]
            assert row['pathway']==path and abs(row['score']-values[i].max())<1.e-7 and row['direction']==dirs[path]
            scores.append(dict(version=name,seed=seed,rank=rank,pathway=path,positive=values[i,0],negative=values[i,1],direction=dirs[path]))
            if rank<=6:chosen.append(path+dirs[path])
        expected={k+v for k,v in truth.items()}
        hits=len(expected.intersection(chosen))
        assert hits==six['signed_hits_at_6'] and six['selected']==six['rankings'][:6]
        known=result['known_k']; unknown=result['unknown_k']
        def count(rows):
            return len({r['celltype'] for r in rows if any(e.target_celltype==r['celltype'] and e.truth==r['prediction'] for e in te)})
        assert count(known['rows'])==known['celltypes_passed']
        assert count(unknown['rows'])==unknown['any_protocol_celltypes']
        signed34=sorted([(float(values[i,j]),path+sign) for i,path in enumerate(paths) for j,sign in enumerate('+-')],reverse=True)
        table.append(dict(seed=seed,version=name,relation_strength=amp,direct_strength=direct,
              signed_hits6=hits,known_k_pass6=count(known['rows']),unknown_k_pass6=count(unknown['rows']),
              own_known11=known['exact'],own_unknown11=unknown['exact_protocols'],
              top6=' '.join(chosen),signed34_top6_hits=len(expected.intersection(t[1] for t in signed34[:6])),
              signed34_top6=' '.join(t[1] for t in signed34[:6])))
save_csv('scorecard.csv',table)
save_csv('rankings.csv',scores)
for x in table:print(x['version'],x['seed'],x['signed_hits6'],x['known_k_pass6'],x['unknown_k_pass6'],x['signed34_top6_hits'],x['top6'])
print('Verified',len(table),'evaluations and',len(scores),'ranked items')

