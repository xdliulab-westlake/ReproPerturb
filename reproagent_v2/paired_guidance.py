"""Matched follow-up. Explicitly label reversals, without forcing an action or changing the menu."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import pandas as pd
from paired_agent import (Cache, HERE, MODES, PairedPlanner, fingerprint, play, uniform_profile,
                          verify, write)
from paired_report import report


def annotate(prompt):
    state = json.loads(prompt.splitlines()[0])
    labels = {}
    for action, spec in state["actions"].items():
        if not spec["parents"]:
            continue
        a,b = (state["pairs"][k] for k in spec["parents"])
        labels[action] = {metric: [x,y] for metric,x,y in zip(
            ["proportion","cosine"],a["delta"],b["delta"]) if x*y<0}
    if not labels:
        return prompt
    state["reversal_evidence"] = labels
    state["instruction"] = (
        "The signed deltas below reverse between the two parent pairs for each listed action. "
        "Prioritize testing this reversal with a cross action if informative. Cite both parent "
        "pair IDs if crossing. A reversal in only one metric is weaker evidence. You may instead "
        "select another action if more informative. Explain the evidence in one sentence.")
    return json.dumps(state,separators=(",",":"),allow_nan=False)+"\n/no_think"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--verify-only",action="store_true")
    args = ap.parse_args()
    out = args.out
    base = args.base
    if out.resolve()==base.resolve():
        ap.error("Choose a different directory")
    cache,profile = Cache(),uniform_profile()
    planner = PairedPlanner("http://127.0.0.1:8117/v1","qwen3-32b")
    manifest = json.loads((base/"manifest.json").read_text())
    if manifest["sha256"]["paired_agent.py"]!=fingerprint(HERE/"paired_agent.py"):
        raise ValueError("Engine differs from original")
    manifest.update(guidance=fingerprint(Path(__file__)),source_manifest=fingerprint(base/"manifest.json"))
    if args.verify_only and not (out/"manifest.json").exists():
        ap.error("Missing manifest")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = out/"manifest.json"
        if config.exists():
            if json.loads(config.read_text())!=manifest:
                raise ValueError("Settings changed")
        else:
            write(config,manifest)
        rows = []
        for seed in manifest["seeds"]:
            for mode in MODES:
                path = out/f"{mode}_{seed}.json"
                prior = json.loads((base/path.name).read_text())
                verify(prior,cache,profile)
                start = prior["rounds"][0]
                first = (start["decision"],start["calls"])
                exists = path.exists() or args.verify_only
                stored = json.loads(path.read_text()) if exists else None
                saved = iter(c for r in stored["rounds"][1:] for c in r["calls"]) if exists else None
                # Reuse identical original requests until the first annotation changes a prompt.
                previous = {c["input_sha256"]:c for r in prior["rounds"][1:] for c in r["calls"]}
                meta = []

                def guided(prompt, request_seed, schema):
                    sent = annotate(prompt)
                    reuse = previous.get(digest(sent))
                    if reuse and reuse["seed"]!=request_seed:
                        reuse = None
                    if exists or reuse:
                        c = next(saved) if exists else reuse
                        if reuse and c["answer"]!=reuse["answer"]:
                            raise ValueError("Unchanged request must reuse original answer")
                        meta.append((digest(sent),bool(reuse),c["seconds"]))
                        return c["answer"],c["usage"]
                    meta.append((digest(sent),False,None))
                    return planner(sent,request_seed,schema)

                data = play(cache,profile,guided,seed,mode,manifest["budget"],first)
                metadata = iter(meta)
                for r in data["rounds"][1:]:
                    for c in r["calls"]:
                        sent_hash, reused, seconds = next(metadata)
                        c["sent_sha256"] = sent_hash
                        c["reused"] = reused
                        if seconds is not None:
                            c["seconds"] = seconds
                data = json.loads(json.dumps(data,allow_nan=False))
                if exists:
                    if data!=stored:
                        raise ValueError(f"Replay mismatch {path.name}")
                else:
                    write(path,data)
                for r in data["rounds"]:
                    rows.append(dict(mode=mode,search_seed=seed,**r["result"],action=r["decision"]["action"]))
                print(path.name,[r["decision"]["action"] for r in data["rounds"]],flush=True)
        df = pd.DataFrame(rows)
        table = df.groupby(["budget","mode"])[["proportion","cosine"]].mean()
        print(table.to_string())
        if not args.verify_only:
            df.to_csv(out/"summary.csv",index=False)
            table.to_csv(out/"mean_by_budget.csv")
            report(out)
        elif ((out/"summary.csv").read_text()!=df.to_csv(index=False) or
              (out/"mean_by_budget.csv").read_text()!=table.to_csv()):
            raise ValueError("Summary mismatch")


if __name__=="__main__":
    main()
