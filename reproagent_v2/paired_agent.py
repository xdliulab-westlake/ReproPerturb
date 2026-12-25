"""Paired, budgeted H4 replay. The planner sees only legal designs and observed feedback."""
import argparse
import fcntl
import hashlib
import http.client
import itertools
import json
import math
import random
import time
from pathlib import Path

import pandas as pd

from agent import (Cache, HERE, LocalPlanner, METRICS, SEEDS, Session, TARGET, UNIFORM,
                   choose, fingerprint, observation, summarize, uniform_profile)
from resume_agent import write

SYSTEM = """You design paired comparisons in a fixed offline catalog. Choose one available action.
Each action queries two distinct contexts, each with the same minus and plus alternatives.
Aim for high predicted target proportion AND high reference cosine in the final recommendation.
Round one: choose the comparison axis from both direction scores. The program samples contexts.
Later: inspect observed pairs. A sign reversal across contexts can motivate a crossover.
For consistent evidence consider broader coverage. Scores are priorities, never observed results.
Use only the visible predictions. Cite observed pair IDs that motivate your choice, or [] initially.
Return JSON with action, evidence and one short sentence of justification in reason."""
MODES = ("paired", "shuffled", "static")


class PairedPlanner(LocalPlanner):
    """Use the same loopback endpoint with a paired-action schema and separate system prompt."""
    def __call__(self, prompt, seed, schema):
        payload = dict(model=self.model, temperature=0, seed=seed, max_tokens=384,
                       guided_json=schema, chat_template_kwargs={"enable_thinking": False},
                       messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)])
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Planner HTTP {resp.status}: {raw[:300]!r}")
            data = json.loads(raw)
            return data["choices"][0]["message"]["content"].split("</think>")[-1].strip(), data["usage"]
        finally:
            conn.close()


def axes(catalog, profile):
    """Index complete signed pairs by axis and background. Uses membership only."""
    lookup = {frozenset(ds): k for k, ds in catalog.items()}
    pool = set().union(*lookup)
    result = {}
    for path, row in profile.items():
        neg, pos = [sorted(pool.intersection(row[s]["factors"])) for s in "-+"]
        for a, b in itertools.product(neg, pos):
            pairs = {}
            for ds, k in lookup.items():
                if a not in ds or b in ds:
                    continue
                bg = ds - {a}
                other = lookup.get(bg | {b})
                if other is not None and not bg.intersection(neg + pos):
                    pairs[tuple(sorted(bg))] = (k, other)
            if sum(len(bg) == 2 for bg in pairs) >= 2:
                name = path if len(neg)*len(pos) == 1 else f"{path}/{a}/{b}"
                result[name] = dict(path=path, minus=a, plus=b, pairs=pairs)
    return result


def weights(axis, profile, pool):
    """Exact unordered mass for two softmax draws without replacement by pathway.

    Conditional on a direction each eligible factor has equal probability. Conditioning
    on complete cached pairs and distinct backgrounds avoids unbounded rejection loops.
    """
    directions = []
    for path, row in profile.items():
        if path == axis["path"]:
            continue
        for sign in "-+":
            factors = sorted(pool.intersection(row[sign]["factors"]))
            if factors:
                directions.append((path, row[sign]["mean"], factors))
    peak = max(x[1] for x in directions)
    probs = [(path, math.exp(score-peak), factors) for path, score, factors in directions]
    total = sum(w for _, w, _ in probs)
    result = {}
    for p, w, xs in probs:
        rest = sum(v for q, v, _ in probs if q != p)
        for q, v, ys in probs:
            if p == q:
                continue
            mass = (w/total) * (v/rest) / len(xs) / len(ys)
            for a, b in itertools.product(xs, ys):
                bg = tuple(sorted((a,b)))
                if bg in axis["pairs"]:
                    result[bg] = result.get(bg, 0.) + mass
    return result


def draw_two(mass, rng):
    remaining = dict(sorted(mass.items()))
    chosen = []
    for _ in range(2):
        bg = rng.choices(list(remaining), weights=list(remaining.values()), k=1)[0]
        chosen.append(bg)
        del remaining[bg]
    return chosen


def contrasts(past, visible):
    """All deltas are minus minus plus and derived exclusively from planner-visible data."""
    means = summarize(visible)
    result = {}
    for pid, (axis, bg, ids) in past.items():
        a, b = ids
        diffs = [means[a][i]-means[b][i] for i in range(len(METRICS))]
        by_seed = [[visible[a][s][m]-visible[b][s][m] for m in METRICS] for s in SEEDS]
        result[pid] = dict(axis=axis, context=bg, minus=a, plus=b,
                           delta=[round(v, 8) for v in diffs],
                           seed_consistent=[all(v[i]*diffs[i] > 0 for v in by_seed)
                                            for i in range(len(METRICS))],
                           conflict=bool(diffs[0]*diffs[1] < 0))
    return result


def menu(index, mass, past, visible, seed, step):
    """Generate legal design choices without access to simulator scores for new IDs."""
    pairs = contrasts(past, visible)
    options = {}
    for axis, spec in index.items():
        free = {bg for bg, ids in spec["pairs"].items() if not set(ids).intersection(visible)}
        choices = {bg:w for bg,w in mass[axis].items() if bg in free}
        rng = random.Random(f"{seed}:{step}:{axis}")
        if len(choices) >= 2:
            options["sample/"+axis] = (axis, draw_two(choices, rng), [])
        if not past:
            continue
        # Also permit later coverage beyond two-factor backgrounds.
        broad = sorted(bg for bg in free if len(bg) > 2)
        if len(broad) >= 2:
            options["broader/"+axis] = (axis, rng.sample(broad, 2), [])
        for left, right in itertools.combinations(pairs, 2):
            a, b = pairs[left], pairs[right]
            x, y = a["context"], b["context"]
            if a["axis"] != axis or b["axis"] != axis or len(x)!=2 or len(y)!=2 or set(x)&set(y):
                continue
            if not any(u*v < 0 for u,v in zip(a["delta"], b["delta"])):
                continue
            for j in range(2):
                cross = [tuple(sorted((x[i], y[i^j]))) for i in range(2)]
                if all(bg in free for bg in cross):
                    options[f"cross/{axis}/{left}/{right}/{j}"] = (axis, cross, [left,right])
    return options, pairs


def request(planner, state, seed):
    actions = list(state["actions"])
    past = list(state["pairs"])
    evidence = (dict(type="array", items=dict(type="string", enum=past), minItems=1,
                     maxItems=min(4,len(past))) if past else {"enum":[[]]})
    schema = dict(type="object", additionalProperties=False, required=["action","evidence","reason"],
                  properties=dict(action=dict(type="string",enum=actions), evidence=evidence,
                                  reason=dict(type="string")))
    prompt = json.dumps(state, separators=(",",":"), allow_nan=False)+"\n/no_think"
    calls = []
    for attempt in range(3):
        start = time.monotonic()
        answer, usage = planner(prompt, seed+attempt, schema)
        calls.append(dict(seed=seed+attempt, input_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          seconds=round(time.monotonic()-start,3), usage=usage, answer=answer))
        try:
            d = json.loads(answer)
            if not isinstance(d,dict) or d.get("action") not in actions:
                raise ValueError("Unknown action")
            ev = d.get("evidence")
            if (not isinstance(ev,list) or bool(ev)!=bool(past) or len(ev)>4 or
                    any(k not in past for k in ev) or len(ev)!=len(set(ev))):
                raise ValueError("Invalid evidence")
            if not isinstance(d.get("reason"),str) or not 1 <= len(d["reason"].strip()) <= 600:
                raise ValueError("Missing reason")
            return d, calls
        except ValueError as exc:
            calls[-1]["error"] = str(exc)
            prompt += "\nCorrect the JSON: "+str(exc)
    raise RuntimeError("Invalid planner decisions. No candidates queried for this batch.")


def play(cache, profile, planner, seed, mode, budget=16, first=None):
    if mode not in MODES or budget not in (4,8,12,16):
        raise ValueError("Invalid mode or budget")
    session = Session(cache, budget, seed)
    index = axes(session.catalog, profile)
    pool = set().union(*session.catalog.values())
    mass = {k:weights(spec,profile,pool) for k,spec in index.items()}
    visible, past, rounds = {}, {}, []
    shuffle = random.Random(100000+seed)
    while session.left:
        step = len(rounds)
        options, pairs = menu(index, mass, past, visible, seed, step)
        if not options:
            raise ValueError("No complete pairs left")
        actions = {}
        for key, (axis,bgs,parents) in options.items():
            spec = index[axis]
            actions[key] = dict(minus=spec["minus"], plus=spec["plus"], parents=parents)
            if step:
                actions[key]["contexts"] = bgs
        state = dict(target=TARGET, start="H4", profile=profile, seed_order=SEEDS, remaining=session.left,
                     actions=actions, pairs=pairs, delta_order="minus - plus: proportion, cosine",
                     history=observation(session, visible, profile))
        if step==0 and first is not None:
            decision, calls = first
            if calls[0]["input_sha256"] != hashlib.sha256(
                    (json.dumps(state,separators=(",",":"),allow_nan=False)+"\n/no_think").encode()).hexdigest():
                raise ValueError("Shared first prompt differs")
        elif step and mode=="static":
            decision = dict(action=rounds[0]["decision"]["action"], evidence=[],
                            reason="Continue the sampled first axis without feedback.")
            calls = []
        else:
            decision, calls = request(planner, state, seed+step*1000)
        axis, bgs, parents = options[decision["action"]]
        ids = []
        for bg in bgs:
            keys = index[axis]["pairs"][bg]
            past[f"P{len(past)+1}"] = (axis, bg, keys)
            ids.extend(keys)
        if len(set(ids)) != 4:
            raise ValueError("Incomplete paired batch")
        obs = session.query(ids, decision["reason"])
        source = ids.copy()
        if mode=="shuffled":
            shuffle.shuffle(source)
        visible.update((k,obs[s]) for k,s in zip(ids,source))
        winner = choose(session.seen)
        p,c = summarize(session.seen)[winner]
        rounds.append(dict(decision=decision, calls=calls, ids=ids, contexts=bgs, parents=parents,
                           state=state if calls else None, feedback_source=dict(zip(ids,source)),
                           evaluation=session.log[-1], result=dict(budget=len(session.seen),
                           seed_evals=3*len(session.seen), recommendation=winner, proportion=p,cosine=c)))
    return dict(mode=mode, seed=seed, budget=budget, rounds=rounds)


def verify(data, cache, profile):
    """Replay raw planner replies through all validation, sampling, feedback and selection code."""
    saved = iter(c for r in data["rounds"] for c in r["calls"])

    def replay(prompt, seed, schema):
        call = next(saved)
        return call["answer"], call["usage"]

    rebuilt = play(cache, profile, replay, data["seed"], data["mode"], data["budget"])
    for original, new in zip(data["rounds"],rebuilt["rounds"]):
        for old, call in zip(original["calls"],new["calls"]):
            call["seconds"] = old["seconds"]
    if json.loads(json.dumps(rebuilt,allow_nan=False)) != data:
        raise ValueError("Replay differs from saved trace")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    cli.add_argument("--budget", type=int, choices=[4,8,12,16], default=16)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--verify-only",action="store_true")
    args = cli.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        cli.error("Duplicate search seed")
    out = args.out
    if args.verify_only and not (out/"manifest.json").is_file():
        cli.error("Missing manifest")
    out.mkdir(parents=True,exist_ok=True)
    planner = PairedPlanner("http://127.0.0.1:8117/v1","qwen3-32b")
    cache, profile = Cache(),uniform_profile()
    sources = [Path(__file__),HERE/"agent.py",HERE/"replay.py",HERE/"benchmark.py",UNIFORM/"rankings.csv"]
    manifest = dict(model=planner.model, seeds=args.seeds, training_seeds=list(SEEDS), budget=args.budget,
                    modes=list(MODES), prior="uniform075", pool="legacy H4 323", system=SYSTEM,
                    sha256={p.name:fingerprint(p) for p in sources})
    rows = []
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = out/"manifest.json"
        if config.exists():
            if json.loads(config.read_text()) != manifest:
                raise ValueError("Changed settings or source. Use a new directory.")
        else:
            if any(out.glob("*.json")):
                raise ValueError("Missing manifest in nonempty directory")
            write(config,manifest)
        for seed in args.seeds:
            first = None
            for mode in MODES:
                file = out/f"{mode}_{seed}.json"
                if file.exists() or args.verify_only:
                    data = json.loads(file.read_text())
                else:
                    print("Running",file.name,flush=True)
                    data = json.loads(json.dumps(play(cache,profile,planner,seed,mode,args.budget,first),
                                                 allow_nan=False))
                if (data["mode"],data["seed"],data["budget"]) != (mode,seed,args.budget):
                    raise ValueError("Mismatched run")
                verify(data,cache,profile)
                start = data["rounds"][0]
                shared = (start["decision"],start["calls"])
                if first is not None and shared != first:
                    raise ValueError("Unmatched first round")
                first = shared
                if not file.exists():
                    write(file,data)
                calls = []
                for r in data["rounds"]:
                    calls.extend(r["calls"])
                    rows.append(dict(search_seed=seed,mode=mode,**r["result"],action=r["decision"]["action"],
                                     calls=len(calls),tokens=sum(c["usage"]["total_tokens"] for c in calls),
                                     seconds=sum(c["seconds"] for c in calls)))
                print("Verified",file.name,rows[-1],flush=True)
        df = pd.DataFrame(rows)
        summary = df.groupby(["budget","mode"])[["proportion","cosine","calls","tokens","seconds"]].mean()
        if not args.verify_only:
            df.to_csv(out/"summary.csv",index=False)
            summary.to_csv(out/"mean_by_budget.csv")
        elif (df.to_csv(index=False)!=(out/"summary.csv").read_text() or
              summary.to_csv()!=(out/"mean_by_budget.csv").read_text()):
            raise ValueError("Summary tables differ")
        print(summary.round(5).to_string())


if __name__=="__main__":
    main()
