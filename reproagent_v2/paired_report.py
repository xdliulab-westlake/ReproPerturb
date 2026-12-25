"""Report behavior and uncertainty after paired_agent.py --verify-only."""
import argparse
import json
from pathlib import Path

import pandas as pd
from paired_agent import MODES, METRICS, SEEDS, Cache, Session, HERE, axes, uniform_profile


def report(out):
    settings = json.loads((out/"manifest.json").read_text())
    by_model, rows, comparisons, coverage = [], [], [], []
    cache, profile = Cache(), uniform_profile()
    test = set(pd.read_csv(HERE/"reports/test14_audit.csv").H4_match_323.dropna())
    for seed in settings["seeds"]:
        runs = {}
        catalog = Session(cache,settings["budget"],seed).catalog
        index = axes(catalog,profile)
        for mode in MODES:
            rounds = json.loads((out/f"{mode}_{seed}.json").read_text())["rounds"]
            runs[mode] = rounds
            seen = {}
            first = rounds[0]
            axis = index[first["decision"]["action"].split("/",1)[1]]
            pairs = [axis["pairs"][tuple(bg)] for bg in first["contexts"]]
            assert len(pairs)==2 and [k for pair in pairs for k in pair]==first["ids"]
            queried = {cache.ids[catalog[k]] for r in rounds for k in r["ids"]}
            assert len(queried)==settings["budget"]
            final = cache.ids[catalog[rounds[-1]["result"]["recommendation"]]]
            coverage.append(dict(seed=seed, mode=mode, test_matches=len(queried & test),
                                 final_match=final in test, first_pairs=len(pairs), queried=len(queried)))
            for r in rounds:
                chosen = r["result"]["recommendation"]
                seen.update(r["evaluation"]["feedback"])
                actions = (r["state"] or {}).get("actions",{})
                rows.append(dict(search_seed=seed,mode=mode,budget=r["result"]["budget"],
                                 action=r["decision"]["action"],evidence=" ".join(r["decision"]["evidence"]),
                                 cross_available=sum(a.startswith("cross/") for a in actions),
                                 mean_size=sum(map(len,r["evaluation"]["candidates"].values()))/4))
                for m in SEEDS:
                    by_model.append(dict(search_seed=seed,mode=mode,budget=r["result"]["budget"],
                                         model_seed=m,**{k:seen[chosen][str(m)][k] for k in METRICS}))
        for control in MODES[1:]:
            left,right = runs["paired"],runs[control]
            assert left[0]["ids"] == right[0]["ids"]
            a,b = left[-1]["result"],right[-1]["result"]
            comparisons.append(dict(search_seed=seed,control=control,
                 changed_batches=sum(set(x["ids"])!=set(y["ids"]) for x,y in zip(left[1:],right[1:])),
                 changed_final=a["recommendation"]!=b["recommendation"],
                 difference_pp=100*(a["proportion"]-b["proportion"]),
                 difference_cos=a["cosine"]-b["cosine"]))
    pd.DataFrame(coverage).to_csv(out/"coverage.csv",index=False)
    details = pd.DataFrame(by_model)
    details.to_csv(out/"per_model.csv",index=False)
    for col in ["model_seed","search_seed"]:
        grouped = details.groupby(["mode","budget",col])[METRICS].mean()
        summary = grouped.groupby(["mode","budget"]).agg(["mean","std"])
        summary.columns = ["_".join(x) for x in summary.columns]
        summary.to_csv(out/f"{col}_summary.csv")
        print(col,summary.xs(settings["budget"],level="budget").round(6).to_string())
    df = pd.DataFrame(rows)
    df.to_csv(out/"actions.csv",index=False)
    paired = pd.DataFrame(comparisons)
    paired.to_csv(out/"comparisons.csv",index=False)
    print(paired.to_string(index=False))
    print(df.query("mode=='paired'").to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    report(ap.parse_args().directory)
