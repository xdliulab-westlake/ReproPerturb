"""Offline H4/Hypoblast benchmark. No API calls, real outcomes or global ranks in the query interface."""
from pathlib import Path
import itertools
import json
import random
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent / "reproductions/hypo17_unified_release_20261027_retrain_20261109"
D = R / "h4_expanded_ligands_20261117"
REF = R / "h4_drug_combinations_threshold15_20261110/expression_invivo/reference"
SEEDS = (43, 44, 45)
TARGET = "Hypoblast-like cell"
METRICS = ["proportion", "cosine"]


def profile(target=TARGET):
    df = pd.read_csv(R / "all_celltype_heatmaps/scores_all_celltypes_34.csv")
    ann = pd.read_csv(R / "run/assets/drug_pathway_sign.csv")
    ann["direction"] = ann.sign.map({1: "+", -1: "-"})
    keys = ["pathway", "direction"]
    scores = df[df.celltype == target].pivot(index=keys, columns="seed", values="score")
    if scores.shape != (34, 3) or tuple(scores.columns) != SEEDS or scores.isna().any().any():
        raise ValueError("Unknown target or incomplete signed score matrix")
    scores["mean"] = scores.mean(axis=1)
    scores["factors"] = ann.groupby(keys).drug.agg(tuple).reindex(scores.index).apply(
        lambda v: v if isinstance(v, tuple) else ())
    return scores.sort_values("mean", ascending=False)


def state_similarity(expr, idx, target):
    x = expr[:, idx].astype(float)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(target)
    if not np.all(np.isfinite(denom) & (denom > 0)):
        raise ValueError("Missing or degenerate expression")
    return x @ target / denom


class Cache:
    def __init__(self):
        recipes = json.loads((D / "recipes.json").read_text())["recipes"]
        self.names = {r["recipe_id"]: tuple(sorted(r["drugs"])) for r in recipes if r["order"]}
        self.ids = {v:k for k,v in self.names.items()}
        assert len(self.ids) == len(self.names) == 323
        genes = (REF / "model_genes.txt").read_text().splitlines()
        ref = pd.read_csv(REF / "reference_profile.tsv", sep="\t")
        assert len(genes) == len(set(genes)) == 2000 and ref.gene.nunique() == len(ref) == 1595
        idx = [genes.index(g) for g in ref.gene]
        raw = []
        self.error = 0.
        for seed in SEEDS:
            with np.load(D / f"predictions_seed{seed}.npz") as data:
                ids = data["recipe_ids"].tolist()
                classes = data["classes"].tolist()
                comp = data["composition"]
                assert len(set(ids)) == len(ids) == 324 and set(ids) == set(self.names) | {"CTRL_NONE"}
                assert comp.shape == (324,10) and np.all(comp >= 0)
                np.testing.assert_allclose(comp.sum(axis=1), 1, atol=1e-5)
                cos = state_similarity(data["hypoblast"], idx, ref.reference_mean_model_scale.to_numpy(float))
                self.error = max(self.error, float(np.abs(cos-data["cosine"]).max()))
                df = pd.DataFrame(comp, columns=classes, index=ids).drop("CTRL_NONE")
                df["cosine"] = pd.Series(cos, index=ids)
                df["proportion"] = df[TARGET]
                raw.append(df)
        self.data = pd.concat(raw, keys=SEEDS, names=["seed","recipe_id"]).sort_index()
        published = pd.read_csv(D / "per_seed_metrics_and_ranks.csv").set_index(["seed","recipe_id"]).sort_index()
        assert self.error < 2e-6 and self.data.index.equals(published.index)
        np.testing.assert_allclose(self.data[METRICS], published[METRICS], atol=2e-6)


class Session:
    """Pass only the catalog and round responses to the policy. Each new candidate costs three seed evaluations."""
    def __init__(self, cache, budget, seed):
        self._cache = cache
        self.left = budget
        self.log = []
        self.seen = {}
        items = sorted(cache.ids)
        random.Random(seed).shuffle(items)
        self.catalog = {f"q{i:03}": d for i,d in enumerate(items)}
        self._key = {d:k for k,d in self.catalog.items()}

    def query(self, batch, reason):
        batch = list(batch)
        if not batch or len(batch) > self.left or len(set(batch)) != len(batch):
            raise ValueError("Empty, duplicate or over-budget batch")
        if any(k not in self.catalog or k in self.seen for k in batch):
            raise ValueError("Unknown or previously seen candidate")
        out = {}
        for k in batch:
            rid = self._cache.ids[self.catalog[k]]
            out[k] = self._cache.data.xs(rid, level="recipe_id").to_dict("index")
        self.seen.update(out)
        self.left -= len(out)
        self.log.append(dict(reason=reason, candidates={k:self.catalog[k] for k in batch},
                             feedback=out, remaining=self.left, audit=self.audit()))
        return out

    def audit(self, seen=None):
        seen = self.seen if seen is None else seen
        conflicts, flips, missing = [], [], []
        for a,b in itertools.combinations(seen, 2):
            delta = np.array([[seen[a][s][m] - seen[b][s][m] for m in METRICS] for s in SEEDS])
            if delta.mean(0).prod() < 0:
                conflicts.append([a,b])
            for m,x in zip(METRICS, delta.T):
                if x.min() < 0 < x.max():
                    flips.append([a,b,m])
        for k in seen:
            d = set(self.catalog[k])
            for old,new in itertools.permutations(self.pair, 2):
                if old in d:
                    other = self._key.get(tuple(sorted(d - {old} | {new})))
                    if other is None or other not in seen:
                        missing.append([k,other])
        return dict(metric_conflicts=conflicts, seed_reversals=flips, unpaired=missing)

    pair = ("XAV939","CHIR99021")  # Fixed historical example, not a general target policy.


def pair_diagnostics(c):
    neg,pos = Session.pair
    rows = []
    for drugs,rid in c.ids.items():
        if neg not in drugs:
            continue
        other = c.ids[tuple(sorted(set(drugs) - {neg} | {pos}))]
        delta = c.data.xs(rid, level=1)[METRICS] - c.data.xs(other, level=1)[METRICS]
        row = dict(background_size=len(drugs)-1, negative_id=rid, positive_id=other)
        for m in METRICS:
            for s in SEEDS:
                row[f"{m}_{s}"] = delta.loc[s,m]
            row[m] = delta[m].mean()
            row[m+"_stable"] = bool((delta[m] > 0).all() or (delta[m] < 0).all())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    c = Cache()
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    scores = profile()
    scores.to_csv(out / "hypo_profile.csv")
    pairs = pair_diagnostics(c)
    pairs.to_csv(out / "wnt_pairs.csv", index=False)
    print("cosine max error", c.error, "WNT", scores.loc["wnt"].to_dict("index"))
    for size,g in [("all", pairs), ("two", pairs[pairs.background_size == 2])]:
        print(size,len(g), "negative wins", (g.proportion > 0).sum(), "positive wins", (g.proportion < 0).sum(),
              "metric conflicts", (g.proportion*g.cosine < 0).sum())
        stable = g[g.proportion_stable & g.cosine_stable & (g.proportion*g.cosine > 0)]
        print("both metrics stable, concordant",len(stable), "negative", (stable.proportion > 0).sum(),
              "positive", (stable.proportion < 0).sum())
    print(c.data.xs("C140",level=1)[METRICS])
    print("mean scores above threshold", scores[scores["mean"]>1.5][["mean","factors"]])


if __name__ == "__main__":
    main()

