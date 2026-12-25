"""Report the original model seed dimension separately from catalog shuffles."""
from pathlib import Path
import argparse
import json
import pandas as pd

from replay import SEEDS, METRICS
from verify_agent import check, Cache, uniform_profile, MODES

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    cache=Cache()
    profile=uniform_profile()
    manifest=json.loads((args.directory/"manifest.json").read_text())
    data=[]
    for seed in manifest["seeds"]:
        for mode in MODES:
            d=json.loads((args.directory/f"{mode}_{seed}.json").read_text())
            assert d["mode"]==mode and d["seed"]==seed
            check(d,cache,profile)
            seen={}
            for step in d["rounds"]:
                seen.update(step["evaluation"]["feedback"])
                chosen=step["result"]["recommendation"]
                preds=seen[chosen]
                assert set(preds)==set(map(str,SEEDS))
                for m in METRICS:
                    assert abs(sum(preds[str(s)][m] for s in SEEDS)/len(SEEDS)-step["result"][m])<1e-10
                for s in SEEDS:
                    data.append(dict(search_seed=seed,method=mode,budget=len(seen),chosen=chosen,
                                     model_seed=s,**{m:preds[str(s)][m] for m in METRICS}))
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(data)
    df.to_csv(out/"chosen_per_model.csv",index=False)
    # Same jointly chosen candidate for all model seeds within one search.
    by_model=df.groupby(["method","budget","model_seed"])[METRICS].mean()
    by_model.to_csv(out/"per_model.csv")
    result=by_model.groupby(["method","budget"]).agg(["mean","std"])
    result.columns=["_".join(c) for c in result.columns]
    result.to_csv(out/"mean_sample_sd.csv")
    print(result.xs(16,level="budget").round(6).to_string())
    print("Model seeds:", SEEDS, "catalog shuffles:",manifest["seeds"])

if __name__=="__main__":
    main()

