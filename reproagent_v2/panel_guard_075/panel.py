"""Offline scoring of the dual-0.75 panel. No model calls or network access."""
import numpy as np


def relation(train, labels, query):
    """Original shared kernel on archived 0.75 features, for calibration folds."""
    mu, sd = train.mean(0), train.std(0).clip(1e-5)

    def normalize(x):
        a = (x - mu) / sd
        a[:, 61:] = x[:, 61:]
        return a

    def kernel(a, b):
        d = ((a[:, None, :34] - b[None, :, :34]) ** 2).mean(2)
        same = a[:, None, 61:].argmax(2) == b[None, :, 61:].argmax(2)
        return np.exp(-d / 5) * (1.0 + same)

    def direction(v):
        delta = v[:, :, 0] - v[:, :, 1]
        return delta / delta.std(1, keepdims=True).clip(1e-5)

    x = normalize(train)
    weights = np.linalg.solve(kernel(x, x) + .01 * np.eye(len(x)), labels)
    pred = (kernel(normalize(query), x) @ weights).reshape(-1, 17, 2)
    identity = pred.max(2)
    identity = (identity - identity.mean(1, keepdims=True)) / identity.std(1, keepdims=True).clip(1e-5)
    delta = .75 * direction(pred) + .25 * direction(query[:, :34].reshape(-1, 17, 2))
    return identity[..., None] + delta[..., None] * np.array([.5, -.5])


def prior(train_y, train_types, query_types):
    p = train_y.reshape(-1, 17, 2).sum(-1)
    freq = np.stack([p[train_types == t].mean(0) if t in train_types else p.mean(0)
                     for t in query_types])
    return np.log((freq + .05) / (1.05 - freq))


def scores(logits, separate):
    # Pair mean cancels the +/- direction term of shared_math.combine.
    return logits.mean(-1) if separate else logits.max(-1)


def signed(mask, logits):
    return mask[..., None] & (np.arange(2) == logits.argmax(-1)[..., None])


def known(logits, k, separate=True):
    order = (-scores(logits, separate)).argsort(-1, kind="stable")
    return signed(order.argsort(-1) < np.asarray(k)[..., None], logits)


def unknown(logits, log_prior, alpha, threshold, separate=True):
    s = scores(logits, separate)
    z = (s - s.mean(-1, keepdims=True)) / s.std(-1, ddof=1, keepdims=True).clip(1e-5)
    return signed(z + alpha * log_prior >= threshold, logits)


def calibrate(data, seeds):
    """Only training arrays are passed in. Evaluate the archived grouped folds."""
    y, fold, types = data['y'], data['fold'], data['types']
    n = len(y)
    assert len(set(data['groups'])) == len(set(zip(data['groups'], fold)))
    out = np.zeros((len(seeds), n, 17, 2))
    log_prior = np.zeros((n, 17))
    for f in np.unique(fold):
        valid = fold == f
        train = ~valid
        log_prior[valid] = prior(y[train], types[train], types[valid])
        for i, seed in enumerate(seeds):
            x = data[f'x{seed}']
            out[i, valid] = relation(x[train], y[train], x[valid])
    target = y.reshape(-1, 17, 2)
    grid, checks = [], []
    for separate in (False, True):
        fixed = known(out, y.sum(1), separate)
        for i, seed in enumerate(seeds):
            checks.append(dict(seed=seed, separate=separate,
                               exact=int((fixed[i] == target).all((1, 2)).sum()),
                               hits=int((fixed[i] * target).sum())))
        for alpha in (0, .25, .5, .75, 1, 1.5, 2):
            for step in range(1, 16):
                pred = unknown(out, log_prior, alpha, step/10, separate)
                exact = (pred == target).all((2, 3))
                macro = np.mean([exact[:, types == t].mean(1) for t in np.unique(types)], 0)
                f1 = 2 * (pred * target).sum((1, 2, 3)) / (pred.sum((1, 2, 3)) + target.sum())
                grid.append(dict(separate=separate, alpha=alpha, threshold=step/10,
                                 utility=float((f1 + .15 * macro).mean())))
    return max(grid, key=lambda r: r['utility']), grid, checks
