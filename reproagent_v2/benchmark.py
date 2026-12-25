"""Development replay only. Policies use anonymised combinations and queried raw predictions."""
import itertools
import json
import math
import random
import numpy as np
import pandas as pd
from replay import Cache, Session, profile, HERE, TARGET, METRICS

METHODS = ("random", "score_mean", "score_sum", "paired_static", "paired_rule", "paired_shuffled", "size_matched")
BUDGETS = (4, 8, 12, 16)


def ranks(values):
    a = np.asarray(values)
    return np.array([1 + (a > x).sum() + ((a == x).sum()-1)/2 for x in a])


def summarize(seen):
    return {k: [np.mean([v[m] for v in seeds.values()]) for m in METRICS]
            for k,seeds in seen.items()}


def choose(seen):
    p, c = np.asarray(list(summarize(seen).values())).T
    return list(seen)[np.argmin(ranks(p)+ranks(c))]


def prepare(c):
    scores = profile()
    weight = {drug: row["mean"] for _,row in scores.iterrows() for drug in row.factors}
    permitted = {d for d,w in weight.items() if w > 1.5}
    assert permitted == set().union(*c.names.values())
    # Historical H4 cache only. Pair comparison marker is fixed, never learned from labels.
    pair = Session.pair
    by_direction = [(path, math.exp(row["mean"]), sorted(permitted.intersection(row.factors)))
                    for (path,_),row in scores.iterrows()
                    if not set(pair).intersection(row.factors) and permitted.intersection(row.factors)]
    return weight, by_direction


def paired_plan(catalog, directions, rng):
    reverse = {v:k for k,v in catalog.items()}
    pairs = {}
    for d in reverse:
        if Session.pair[0] in d:
            bg = tuple(x for x in d if x not in Session.pair)
            pairs[bg] = [reverse[tuple(sorted((*bg,z)))] for z in Session.pair]
    pool = list(pairs)
    rng.shuffle(pool)
    initial = []
    # The first two backgrounds have order two. Low scores outside this cache are unobservable.
    while len(initial) < 2:
        factors = []
        choices = directions
        for _ in range(2):
            path,_,drugs = rng.choices(choices, weights=[x[1] for x in choices])[0]
            factors.append(rng.choice(drugs))
            choices = [x for x in choices if x[0] != path]
        bg = tuple(sorted(factors))
        if bg not in initial:
            initial.append(bg)
    return pairs, initial + [b for b in pool if b not in initial]


def next_pairs(pairs, order, feedback, adaptive):
    used = [bg for bg in order if pairs[bg][0] in feedback]
    remaining = [b for b in order if b not in used]
    if not used or not adaptive:
        return remaining[:2], "initial" if not used else "fixed_plan"
    avg = summarize(feedback)
    def delta(bg):
        a,b = pairs[bg]
        return avg[a][0]-avg[b][0]
    for a,b in itertools.combinations(used,2):
        if delta(a)*delta(b) < 0 and len(a)==len(b)==2 and set(a).isdisjoint(b):
            for x,y in [(0,1),(1,0)]:
                cross = [tuple(sorted((a[0],b[x]))),tuple(sorted((a[1],b[y])))]
                if all(z in remaining for z in cross):
                    return cross, "reversal_cross"
    best = choose(feedback)
    base = next(bg for bg in used if best in pairs[bg])
    remaining.sort(key=lambda bg: len(set(bg)^set(base)))
    return remaining[:2], "nearest_to_current_choice"


def run(c, prepared, seed, method, sizes=None):
    weight, directions = prepared
    rng, shuffle = random.Random(seed), random.Random(100000+seed)
    session = Session(c, max(BUDGETS), seed)
    catalog = session.catalog
    static = list(catalog)
    rng.shuffle(static)
    if method == "score_mean":
        static.sort(key=lambda k: -sum(weight[d] for d in catalog[k])/len(catalog[k]))
    if method == "score_sum":
        static.sort(key=lambda k: -sum(weight[d] for d in catalog[k]))
    if method == "size_matched":
        # Post hoc diagnostic conditioned on a rule's query sizes. Not an independent policy.
        buckets = {n: [k for k in static if len(catalog[k]) == n] for n in range(1,7)}
        static = [buckets[n].pop() for n in sizes]
    pairs, order = paired_plan(catalog, directions, rng)
    feedback, rows = {}, []
    for budget in BUDGETS:
        if method.startswith("paired"):
            bgs, reason = next_pairs(pairs, order, feedback, method != "paired_static")
            batch = [k for bg in bgs for k in pairs[bg]]
        else:
            batch, reason = static[budget-4:budget], method
        obs = session.query(batch, reason)
        values = list(obs.values())
        if method == "paired_shuffled":
            shuffle.shuffle(values)  # Shuffle whole feedback vectors only for planning.
        feedback.update(zip(batch, values))
        # Identical final reader on unshuffled, queried observations, isolating acquisition.
        chosen = choose(session.seen)
        avg = summarize(session.seen)
        p,cos = avg[chosen]
        rows.append(dict(method=method, search_seed=seed, budget=budget, seed_evals=3*budget,
                         chosen=chosen, mean_size=np.mean([len(catalog[k]) for k in session.seen]), proportion=p, cosine=cos, best_queried=max(v[0] for v in avg.values())))
    return rows,session.log


def main():
    c = Cache()
    prepared = prepare(c)
    results = []
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    for seed in range(50):
        sizes = None
        for method in METHODS:
            rows, log = run(c, prepared, seed, method, sizes)
            if method == "paired_rule":
                sizes = [len(d) for r in log for d in r["candidates"].values()]
            results.extend(rows)
            if method == "paired_rule" and seed == 0:
                (out/"example_trace.json").write_text(json.dumps({"target":TARGET,"start":"H4","search_seed":seed,
                    "method":method,"rounds":log,"recommendations":rows},indent=2,allow_nan=False))
    df = pd.DataFrame(results)
    df.to_csv(out/"replay_runs.csv",index=False)
    summary = df.groupby(["method","budget"])[METRICS+["best_queried","mean_size"]].agg(["mean","std"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary.to_csv(out/"replay_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()

