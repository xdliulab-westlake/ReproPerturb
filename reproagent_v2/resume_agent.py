"""Checkpoint one whole policy episode at a time. Uses an existing local vLLM service."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from agent import Cache, LocalPlanner, uniform_profile, play, HERE, UNIFORM, SYSTEM, fingerprint
from verify_agent import check

def write(p,data):
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    os.replace(tmp,p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seeds",type=int,nargs="+",required=True,help="catalog order only, not training seeds")
    args=ap.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        ap.error("Duplicate search seed")
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model="qwen3-32b"
        llm=LocalPlanner("http://127.0.0.1:8117/v1",model)
        settings=dict(system=SYSTEM,candidate_encoding="factor_set",temperature=0,max_tokens=512,
            enable_thinking=False,prior="uniform075",pool="legacy H4 323",budget=16,seeds=args.seeds,
            modes=["adaptive","shuffled","one_shot","random"],model=model,
            sha256={p.name:fingerprint(p) for p in [HERE/"agent.py",HERE/"benchmark.py",HERE/"replay.py",UNIFORM/"rankings.csv"]})
        config=out/"manifest.json"
        if config.exists():
            if json.loads(config.read_text())!=settings:
                raise ValueError("Settings or source differ. Choose a new output directory.")
        else:
            write(config,settings)
        cache,profile=Cache(),uniform_profile()
        for seed in args.seeds:
            for mode in settings["modes"]:
                path=out/f"{mode}_{seed}.json"
                if path.exists():
                    d=json.loads(path.read_text())
                    assert (d["seed"],d["mode"],d["budget"])==(seed,mode,16)
                    check(d,cache,profile)
                    print("Verified existing",path.name,flush=True)
                else:
                    print("Starting",path.name,flush=True)
                    d=json.loads(json.dumps(play(cache,llm,mode,seed,16,profile),allow_nan=False))
                    check(d,cache,profile)
                    write(path,d)
                    print("Saved",path.name,flush=True)
if __name__=="__main__":
    main()

