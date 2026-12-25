"""Shared final reader. No model output can alter the tie breaking rule."""
import numpy as np
from replay import METRICS

def ranks(values):
    a = np.asarray(values)
    return np.array([1 + (a > x).sum() + ((a == x).sum()-1)/2 for x in a])


def summarize(seen):
    return {k: [np.mean([v[m] for v in seeds.values()]) for m in METRICS]
            for k,seeds in seen.items()}


def choose(seen):
    p, c = np.asarray(list(summarize(seen).values())).T
    return list(seen)[np.argmin(ranks(p)+ranks(c))]
