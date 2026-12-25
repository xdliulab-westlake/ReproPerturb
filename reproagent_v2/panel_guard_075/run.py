"""Run from this directory or use --source to point at the frozen downstream package."""
import argparse
import csv
import json
import sys
import random
from pathlib import Path
import numpy as np
from panel import calibrate, known, unknown, prior, relation
from guard import consensus, prepare_last_batch, finalize

ROOT = Path(__file__).resolve().parent
SEEDS = (43, 44, 45)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, records):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def predict(data, out):
    n = len(data['y'])
    train = {k: data[k][:n] for k in ['types', 'fold', 'groups', 'y', *(f'x{s}' for s in SEEDS)]}
    best, grid, checks = calibrate(train, SEEDS)
    save(out/'calibration.csv', grid)
    save(out/'known_oof.csv', checks)
    (out/'calibrated.json').write_text(json.dumps(best, indent=2))
    lp = prior(data['y'], data['types'][:n], data['types'][n:])
    logits = []
    for s in SEEDS:
        x = data[f'x{s}']
        stored = data[f'logits{s}'].reshape(-1, 17, 2)
        np.testing.assert_allclose(relation(x[:n], data['y'], x[n:]), stored, atol=1e-8, rtol=1e-8)
        logits.append(stored)
    logits = np.stack(logits)
    predictions = {}
    for method, q, keys, sep, alpha, threshold in [
        ('baseline', logits, SEEDS, False, .25, .5),
        ('separate_only', logits, SEEDS, True, .25, .5),
        ('revised', logits, SEEDS, best['separate'], best['alpha'], best['threshold']),
        ('ensemble', logits.mean(0, keepdims=True), ('pooled',), best['separate'], best['alpha'], best['threshold'])]:
        for mode, pred in [('known', known(q, data['k'], sep)),
                           ('unknown', unknown(q, lp, alpha, threshold, sep))]:
            for seed, matrix in zip(keys, pred):
                predictions[(method, mode, seed)] = [{str(data['paths'][p]): '+-'[d]
                                                     for p, d in zip(*np.where(row))} for row in matrix]
    return predictions


def evaluate(predictions, data, source, out):
    truth = read(source/'reference/panel.json')
    old = read(source/'reference/RESULTS.json')
    ids = data['test_ids']
    assert set(ids) == set(truth) and len(ids) == 11
    assert [len(truth[i]['truth']) for i in ids] == list(data['k'])
    assert [truth[i]['celltype'] for i in ids] == list(data['types'][len(data['y']):])
    details, summary = [], []
    for (method, mode, seed), pred in predictions.items():
        if method == 'baseline':
            archive = {r['sample']: r['prediction'] for r in old[str(seed)][mode+'_k']['rows']}
            assert dict(zip(ids, pred)) == archive
        passed, exact, hits, total = set(), 0, 0, 0
        for key, p in zip(ids, pred):
            c, t = truth[key]['celltype'], truth[key]['truth']
            matched = [k for k, v in truth.items() if v['celltype'] == c and v['truth'] == p]
            if matched:
                passed.add(c)
            hit = len(p.items() & t.items())
            exact += int(p == t)
            hits += hit
            total += len(p)
            details.append(dict(method=method, mode=mode, seed=seed, sample=key, celltype=c,
                                signed=hit, truth_k=len(t), predicted_k=len(p), exact=int(p == t),
                                matched_reference='|'.join(matched)))
        summary.append(dict(method=method, mode=mode, seed=seed, classes6=len(passed),
                            exact11=exact, hits37=hits, predicted=total, signed_f1=2*hits/(37+total),
                            passed='|'.join(sorted(passed))))
    save(out/'panel_summary.csv', summary)
    save(out/'panel_details.csv', details)


def replay_guard(source, out):
    sys.path.insert(0, str(source))
    from replay import Cache, Session
    from benchmark import choose, summarize
    profile = consensus(rows(source/'inputs/rankings.csv'))
    annotations = rows(source/'inputs/drug_pathway_sign.csv')
    tags = {r['drug']: (r['pathway'], '+' if float(r['sign']) > 0 else '-') for r in annotations}
    assert len(tags) == len(annotations)
    cache = Cache()
    results = []
    for seed in range(3):
        trace = read(source/f'traces/agent_factor_v2/adaptive_{seed}.json')
        batches = [r['decision']['ids'] for r in trace['rounds']]
        assert len(batches) == 4 and all(len(b) == 4 for b in batches)
        for method in ('archive', 'guard', 'random_guard'):
            session = Session(cache, 16, seed)
            coverage = {k: {tags[item] for item in items} for k, items in session.catalog.items()}
            feasible = {k for k, v in coverage.items() if profile <= v}
            fixed = list(session.catalog)
            random.Random(seed).shuffle(fixed)  # Same control as downstream_075/agent.py.
            proposed = batches if method != 'random_guard' else [fixed[i:i+4] for i in range(0,16,4)]
            before = len(feasible.intersection(sum(proposed, [])))
            for i, batch in enumerate(proposed):
                if method != 'archive' and i == 3:
                    batch = prepare_last_batch(session.seen, batch, session.catalog, feasible)
                got = session.query(batch, 'offline evaluation')
                if method == 'archive':
                    history = trace['rounds'][i]['evaluation']
                    assert list(history['candidates']) == batch
                    assert json.loads(json.dumps(got)) == history['feedback']
            assert len(session.seen) == 16 and session.left == 0
            chosen = choose(session.seen) if method == 'archive' else finalize(session.seen, feasible, choose)
            if method == 'archive':
                assert chosen == trace['rounds'][-1]['result']['recommendation']
            p, c = summarize(session.seen)[chosen]
            results.append(dict(method=method, search_seed=seed, budget=len(session.seen),
                                eligible_pool=len(feasible), proposed_full=before,
                                queried_full=len(feasible.intersection(session.seen)),
                                replaced=int(batch != proposed[-1]), coverage=len(coverage[chosen] & profile),
                                proportion=p, cosine=c))
    save(out/'guard.csv', results)
    # Only score the model profile against reference directions after making decisions.
    reference = read(source/'reference/hypoblast_evaluation_only.json')
    expected = {(p, '+' if s > 0 else '-') for p, s in reference.items()}
    assert len(expected) == 6 and profile == expected
    from audit_upstream import audit
    audit_rows, _ = audit()
    assert [r['signed_hits6'] for r in audit_rows] == [6, 6, 6]
    save(out/'upstream.csv', audit_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent/'downstream_075')
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = dict(np.load(ROOT/'archive.npz', allow_pickle=False))
    pred = predict(data, args.out)
    evaluate(pred, data, args.source, args.out)
    replay_guard(args.source, args.out)
    print('Verified baseline and upstream. Results in', args.out)
