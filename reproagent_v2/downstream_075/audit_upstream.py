"""Score archived outputs after planning. Reference labels never enter a planner prompt."""
import json
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/'reference'/name).read_text(encoding='utf8'))


def audit():
    output=read('RESULTS.json')
    panel=read('panel.json')
    truth={k:'+' if v>0 else '-' for k,v in read('hypoblast_evaluation_only.json').items()}
    with (ROOT/'inputs/rankings.csv').open() as f:
        rankings=list(csv.DictReader(f))
    rows=[]
    details=[]
    with (ROOT/'reference/scorecard.csv').open() as f:
        baseline=list(csv.DictReader(f))
    assert len(panel)==11 and len(truth)==6 and len(rankings)==51
    assert [r['seed'] for r in baseline]==['43','44','45']
    for ref in baseline:
        s=ref['seed']
        assert ref['relation_strength']==ref['direct_strength']=='0.75'
        ranked=sorted([r for r in rankings if r['seed']==s],
                      key=lambda r:(-max(float(r['positive']),float(r['negative'])),r['pathway']))
        predicted={r['pathway']:r['direction'] for r in ranked[:6]}
        six=output[s]['hypoblast']
        assert predicted=={x['pathway']:x['direction'] for x in six['selected']}
        hits=len(predicted.items() & truth.items())
        assert hits==six['signed_hits_at_6']==int(ref['signed_hits6'])
        row=dict(seed=s,signed_hits6=hits)
        for arm,short in [('known_k','known'),('unknown_k','unknown')]:
            data=output[s][arm]['rows']
            assert len(data)==11 and {x['sample'] for x in data}==set(panel)
            passed=set()
            for x in data:
                target=panel[x['sample']]
                t=target['truth']
                q=x['prediction']
                assert target['celltype']==x['celltype']
                assert (len(q),len(t),q==t,len(q.items() & t.items()))==(
                    x['predicted_k'],x['truth_k'],x['exact'],x['signed'])
                if any(v['celltype']==target['celltype'] and v['truth']==q for v in panel.values()):
                    passed.add(x['celltype'])
                details.append(dict(seed=s,mode=arm,**{k:v for k,v in x.items() if k!='prediction'}))
            row[short+'_hits37']=sum(x['signed'] for x in data)
            row[short+'_exact11']=sum(x['exact'] for x in data)
            row[short+'_classes6']=len(passed)
            assert len(passed)==int(ref[arm+'_pass6'])
            assert row[short+'_exact11']==int(ref['own_'+short+'11'])
            assert sum(x['truth_k'] for x in data)==37
        rows.append(row)
    return rows,details
