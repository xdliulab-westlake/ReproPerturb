"""Replay local agent traces without contacting the LLM. Compare matched score baselines."""
import argparse
import json
from pathlib import Path
import pandas as pd
from agent import (Cache, Session, UNIFORM, SYSTEM, HERE, MODES, fingerprint,
                   uniform_profile, observation, encode_catalog)
from replay import METRICS
from benchmark import choose, summarize
import random


def check(report, cache, scores):
    seed, mode = report["seed"],report["mode"]
    session = Session(cache,report["budget"],seed)
    expected_inputs = encode_catalog(session.catalog,scores)
    assert report["inputs"]["profile"] == scores
    assert all(report["inputs"][k]==v for k,v in expected_inputs.items())
    visible, selected, rows, calls = {}, [], [], []
    for i,r in enumerate(report["rounds"]):
        d = r["decision"]
        keys = d["ids"]
        assert len(keys)==len(set(keys))==4
        if mode in ("adaptive","shuffled") or (mode=="one_shot" and i==0):
            assert r["calls"] and r["visible_before"]==json.loads(json.dumps(observation(session,visible,scores)))
            assert set(d["evidence"]) <= visible.keys()
            if any("proposed" in req for req in r["calls"]):
                accepted=[]
                for req in r["calls"]:
                    if "error" in req:
                        continue
                    proposals=req["proposed"]
                    assert not set(proposals).intersection(accepted+selected)
                    assert req["duplicates"]==len(proposals)-len(set(proposals))
                    accepted.extend(dict.fromkeys(proposals))
                assert accepted==(report["plan"] if mode=="one_shot" else keys)
            assert bool(visible) == bool(d["evidence"])
        else:
            assert not r["calls"] and r["visible_before"] is None
        calls.extend(r["calls"])
        selected.extend(keys)
        obs=session.query(keys,d["reason"])
        assert json.loads(json.dumps(session.log[-1]))==r["evaluation"]
        source=r["feedback_source"]
        assert set(source.values())==set(keys) and set(source)==set(keys)
        if mode!="shuffled":
            assert all(k==v for k,v in source.items())
        visible.update({k:obs[source[k]] for k in keys})
        best=choose(session.seen)
        result=r["result"]
        assert best==result["recommendation"]
        assert summarize(session.seen)[best]==[result[m] for m in METRICS]
        assert result["budget"]==len(selected) and result["seed_evals"]==3*len(selected)
        rows.append(dict(search_seed=seed,method=mode,**result,calls=len(calls),
                         errors=sum("error" in c for c in calls),duplicates=sum(c.get("duplicates",0) for c in calls),
                         tokens=sum(c["usage"]["total_tokens"] for c in calls),
                         seconds=sum(c["seconds"] for c in calls)))
    assert session.left==0
    if mode=="one_shot":
        assert report["plan"]==selected
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cache=Cache()
    scores=uniform_profile()
    # Reuse the historical pool membership, not the historical score cutoff.
    weights={drug:row[sign]["mean"] for row in scores.values() for sign in "+-" for drug in row[sign]["factors"]}
    histories, rows, paired = {},[],[]
    hashes=None
    for directory in args.directories:
        manifest=json.loads((directory/"manifest.json").read_text())
        assert manifest["prior"]=="uniform075"
        assert hashes is None or manifest["sha256"]==hashes
        hashes=manifest["sha256"]
        for name,digest in manifest["sha256"].items():
            actual=(UNIFORM if name=="rankings.csv" else HERE)/name
            legacy=HERE/"reports/agent_verified/legacy"/name
            assert digest==fingerprint(actual) or (legacy.is_file() and digest==fingerprint(legacy))
        for seed in manifest["seeds"]:
            assert seed not in histories
            histories[seed]={}
            for mode in MODES:
                data=json.loads((directory/f"{mode}_{seed}.json").read_text())
                assert (data["mode"],data["seed"],data["budget"])==(mode,seed,16)
                rows.extend(check(data,cache,scores))
                histories[seed][mode]=data
            a,b=[histories[seed][key]["rounds"] for key in ("adaptive","shuffled")]
            assert a[0]["calls"][0]["input_sha256"]==b[0]["calls"][0]["input_sha256"]
            assert a[0]["decision"]["ids"]==b[0]["decision"]["ids"]
            paired.append(dict(search_seed=seed, same_first=True,
                          later_changed_batches=sum(set(x["decision"]["ids"])!=set(y["decision"]["ids"])
                                                    for x,y in zip(a[1:],b[1:])),
                          same_final=a[-1]["result"]["recommendation"]==b[-1]["result"]["recommendation"]))
            for method in ["score_mean","score_sum"]:
                s=Session(cache,16,seed)
                order=list(s.catalog)
                random.Random(seed).shuffle(order)
                def key(k):
                    total=sum(weights[d] for d in s.catalog[k])
                    return -total/len(s.catalog[k]) if method=="score_mean" else -total
                order.sort(key=key)
                for b in range(4,17,4):
                    s.query(order[b-4:b],method)
                    k=choose(s.seen)
                    prop,cos=summarize(s.seen)[k]
                    rows.append(dict(search_seed=seed,method=method,budget=b,
                        seed_evals=3*b,recommendation=k,proportion=prop,
                        cosine=cos,calls=0,errors=0,duplicates=0,tokens=0,seconds=0))
    df=pd.DataFrame(rows)
    summary=df.groupby(["budget","method"])[METRICS+["calls","errors","duplicates","tokens","seconds"]].mean()
    args.out.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out/"verified_runs.csv",index=False)
    summary.to_csv(args.out/"mean_by_budget.csv")
    pd.DataFrame(paired).to_csv(args.out/"paired_check.csv",index=False)
    print(summary.loc[16].round(5).to_string())
    print(pd.DataFrame(paired).to_string(index=False))


if __name__=="__main__":
    main()

