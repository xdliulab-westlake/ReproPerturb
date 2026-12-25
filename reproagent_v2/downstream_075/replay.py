"""Offline H4/Hypoblast benchmark. No API calls, real outcomes or global ranks in the query interface."""
from pathlib import Path
import itertools
import json
import random
import numpy as np
import copy

HERE = Path(__file__).resolve().parent
SEEDS = (43, 44, 45)
TARGET = "Hypoblast-like cell"
METRICS = ["proportion", "cosine"]


class Cache:
    """Use the three exported predictions per candidate, without model or archive paths."""
    def __init__(self):
        data = json.loads((HERE/"inputs/predictions.json").read_text())
        self.names = {r['id']:tuple(r['components']) for r in data}
        self.ids = {v:k for k,v in self.names.items()}
        self._data = {r['id']:{int(s):m for s,m in r['by_seed'].items()} for r in data}
        if len(self.ids)!=323 or len(data)!=323 or any(set(v)!=set(SEEDS) for v in self._data.values()):
            raise ValueError("Incomplete frozen catalog")

    def lookup(self, rid):
        return copy.deepcopy(self._data[rid])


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
            out[k] = self._cache.lookup(rid)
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
