"""Final-batch budget guard. Uses the model's predicted set, never reference labels."""
def consensus(rankings):
    sets = []
    for seed in sorted({r['seed'] for r in rankings}):
        rows = [r for r in rankings if r['seed'] == seed]
        if len({r['pathway'] for r in rows}) != 17 or len(rows) != 17:
            raise ValueError('incomplete profile')
        rows.sort(key=lambda r: (-max(float(r['positive']), float(r['negative'])), r['pathway']))
        sets.append(frozenset((r['pathway'], r['direction']) for r in rows[:6]))
    if len(sets) != 3 or len(set(sets)) != 1:
        raise ValueError('No unanimous signed Top-6. Review required.')
    return sets[0]


def prepare_last_batch(previous, batch, catalog, eligible):
    """Call before the final query. Preserve every proposal if coverage is already possible."""
    ids = list(previous) + list(batch)
    if not batch or len(set(ids)) != len(ids) or not set(ids) <= catalog.keys():
        raise ValueError('invalid proposals')
    if not eligible or not set(eligible) <= catalog.keys():
        raise ValueError('No feasible recommendation. Review required.')
    batch = list(batch)
    if not set(ids).intersection(eligible):
        # Preserve as much of the last proposal as possible. Alias breaks ties.
        last = set(catalog[batch[-1]])
        batch[-1] = min(eligible, key=lambda k: (len(last ^ set(catalog[k])), k))
    return batch


def finalize(seen, eligible, choose):
    feasible = {key: v for key, v in seen.items() if key in eligible}
    if not feasible:
        raise ValueError('No queried candidate meets coverage')
    return choose(feasible)
