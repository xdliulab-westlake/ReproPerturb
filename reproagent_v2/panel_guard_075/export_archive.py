"""Convert locally trusted archived Examples to numpy arrays for the benchmark."""
import json, sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent/'hypo17_six_rerun_20261220'/'uniform075'
sys.path.insert(0,str(R/'src'))
from hypo_release.unified import examples
folds=json.loads((R/'SHARED_FOLDS.json').read_text())
data={}
for s in [43,44,45]:
    tr,te,paths,groups=examples(s)
    meta=json.loads((R/f'features/seed{s}/COMPLETE.json').read_text())
    assert [e.sample_id for e in tr]==folds['train_ids']==meta['train_ids']
    assert [e.sample_id for e in te]==meta['holdout_ids']
    assert not set(meta['train_ids']) & set(meta['holdout_ids'])
    assert list(groups)==folds['groups']
    base=dict(paths=np.array(paths),fold=np.array(folds['folds']),groups=np.array(groups),
              test_ids=np.array(meta['holdout_ids']),train_ids=np.array(meta['train_ids']),
              types=np.array([e.target_celltype for e in tr+te]),
              y=np.stack([e.label.numpy() for e in tr]).astype(float),
              k=np.array([len(e.truth) for e in te]))
    for name,v in base.items():
        assert name not in data or np.array_equal(data[name],v)
        data[name]=v
    data[f'logits{s}']=np.load(R/f'models/seed{s}/holdout_logits.npy')
    data[f'x{s}']=np.load(R/f'features/seed{s}/panel_0.75.npy').astype(float)
np.savez_compressed(D/'archive.npz',**data)
