"""Check recorded direct decisions using only the original session and the frozen cache."""
import json
from agent import Session, encode_catalog, observation, choose, summarize, METRICS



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
