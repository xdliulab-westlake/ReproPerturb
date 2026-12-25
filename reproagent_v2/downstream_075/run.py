"""Portable retrospective replay or a new local planner run. Upstream settings are read-only."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean
import math

import agent
import paired_agent as pa
from paired_guidance import annotate,digest
from verify_agent import check
from replay import HERE, Cache, Session
from benchmark import summarize, choose

DIRECT='agent_factor_v2'
V1='paired_v1'
GUIDED='paired_guided'


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def write_csv(dest,rows):
    with dest.open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_files(groups):
    manifest=load(HERE/'frozen.json')
    for rel,expected in manifest['sha256'].items():
        if rel.split('/')[0] in groups and agent.fingerprint(HERE/rel)!=expected:
            raise ValueError(f'Frozen input changed: {rel}')


def verify_guided(data,previous,cache,profile):
    first=previous['rounds'][0]
    saved=iter(c for r in data['rounds'][1:] for c in r['calls'])
    prior={c['input_sha256']:c for r in previous['rounds'][1:] for c in r['calls']}
    def planner(prompt,seed,schema):
        c=next(saved)
        sent=annotate(prompt)
        assert c['sent_sha256']==digest(sent) and c['seed']==seed
        reused=prior.get(digest(sent))
        if reused and reused['seed']!=seed:
            reused=None
        assert c['reused']==bool(reused)
        if reused:
            assert c['answer']==reused['answer']
        return c['answer'],c['usage']
    replay=pa.play(cache,profile,planner,data['seed'],data['mode'],16,
                   first=(first['decision'],first['calls']))
    for new,old in zip(replay['rounds'][1:],data['rounds'][1:]):
        for c,saved_call in zip(new['calls'],old['calls']):
            for key in ('seconds','sent_sha256','reused'):
                c[key]=saved_call[key]
    assert json.loads(json.dumps(replay,allow_nan=False))==data


def baseline(cache,profile,seed,mode):
    weights={drug:row[s]['mean'] for row in profile.values() for s in '+-' for drug in row[s]['factors']}
    sess=Session(cache,16,seed)
    order=list(sess.catalog)
    random.Random(seed).shuffle(order)
    def key(k):
        ds=sess.catalog[k]
        val=sum(weights[d] for d in ds)
        return -val if mode=='score_sum' else -val/len(ds)
    order.sort(key=key)
    result=[]
    for n in range(0,16,4):
        sess.query(order[n:n+4],mode)
        best=choose(sess.seen)
        p,c=summarize(sess.seen)[best]
        result.append(dict(result=dict(budget=n+4,recommendation=best,proportion=p,cosine=c),calls=[]))
    return result


def collect(cache,version,mode,seed,rounds):
    session=Session(cache,16,seed)
    calls=[]
    rows=[]
    assert len(rounds)==4
    for i,r in enumerate(rounds,1):
        v=r['result']
        assert v['budget']==4*i
        calls.extend(r['calls'])
        alias=v['recommendation']
        rid=cache.ids[session.catalog[alias]]
        rows.append(dict(version=version,method=mode,search_seed=seed,budget=4*i,
                         seed_evals=12*i,alias=alias,catalog_id=rid,
                         proportion=v['proportion'],cosine=v['cosine'],calls=len(calls),
                         tokens=sum(c['usage']['total_tokens'] for c in calls),
                         seconds=round(sum(c['seconds'] for c in calls),4)))
    return rows


def replay_all(cache,profile):
    rows=[]
    for seed in range(3):
        direct={}
        for mode in agent.MODES:
            data=load(HERE/'traces'/DIRECT/f'{mode}_{seed}.json')
            assert (data['seed'],data['mode'],data['budget'])==(seed,mode,16)
            check(data,cache,profile)
            direct[mode]=data
            rows+=collect(cache,DIRECT,mode,seed,data['rounds'])
        a,b=[direct[m]['rounds'][0] for m in ('adaptive','shuffled')]
        assert a['decision']['ids']==b['decision']['ids']
        assert a['calls'][0]['input_sha256']==b['calls'][0]['input_sha256']
        for m in ('score_sum','score_mean'):
            rows+=collect(cache,DIRECT,m,seed,baseline(cache,profile,seed,m))
        first=None
        for mode in pa.MODES:
            v1=load(HERE/'traces'/V1/f'{mode}_{seed}.json')
            v2=load(HERE/'traces'/GUIDED/f'{mode}_{seed}.json')
            for d in (v1,v2):
                assert (d['mode'],d['seed'],d['budget'])==(mode,seed,16)
                first=first or d['rounds'][0]['ids']
                assert d['rounds'][0]['ids']==first
            pa.verify(v1,cache,profile)
            verify_guided(v2,v1,cache,profile)
            for version,d in [(V1,v1),(GUIDED,v2)]:
                rows+=collect(cache,version,mode,seed,d['rounds'])
    return rows


def summary(rows):
    groups={}
    for row in rows:
        k=(row['version'],row['method'],row['budget'])
        groups.setdefault(k,[]).append(row)
    return [dict(version=v,method=m,budget=b,**{
        key:mean(x[key] for x in group) for key in ('proportion','cosine','calls','tokens','seconds')})
        for (v,m,b),group in groups.items()]


def check_means(table):
    lookup={(r['version'],r['method'],r['budget']):r for r in table}
    assert len(lookup)==48
    for version in (DIRECT,V1,GUIDED):
        with (HERE/'expected'/f'{version}.csv').open() as f:
            for row in csv.DictReader(f):
                v=lookup.pop((version,row.get('method') or row['mode'],int(row['budget'])))
                for k in ('proportion','cosine'):
                    assert math.isclose(v[k],float(row[k]),abs_tol=1e-12,rel_tol=0)
    assert not lookup


def local(cache,profile,args):
    planner=(agent.LocalPlanner if args.policy=='direct' else pa.PairedPlanner)(args.url,args.model)
    rows=[]
    for seed in range(3):
        if args.policy=='direct':
            d=agent.play(cache,planner,'adaptive',seed,16,profile)
            check(json.loads(json.dumps(d)),cache,profile)
            ver=DIRECT
        else:
            def guided(prompt,request_seed,schema):
                return planner(annotate(prompt),request_seed,schema)
            d=pa.play(cache,profile,guided if args.policy=='guided' else planner,seed,'paired')
            pa.verify(json.loads(json.dumps(d)),cache,profile)
            ver=GUIDED if args.policy=='guided' else V1
        dest=args.out/f'{args.policy}_{seed}.json'
        dest.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
        rows+=collect(cache,ver,d['mode'],seed,d['rounds'])
    return rows


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so all validation checks remain enabled.')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,help='New output directory. Default: check and print only.')
    cli.add_argument('--local',action='store_true',help='Request new decisions from local vLLM')
    cli.add_argument('--policy',choices=['direct','paired','guided'],default='direct')
    cli.add_argument('--url',default='http://127.0.0.1:8117/v1')
    cli.add_argument('--model',default='qwen3-32b')
    args=cli.parse_args()
    if args.local and not args.out:
        cli.error('New local decisions require --out')
    if not args.local and args.policy!='direct':
        cli.error('The default replay already includes all policies')
    check_files({'inputs'} if args.local else {'inputs','traces','expected'})
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
    cache,profile=Cache(),agent.uniform_profile()
    rows=local(cache,profile,args) if args.local else replay_all(cache,profile)
    table=summary(rows)
    if not args.local:
        check_means(table)
        print('PASS: 30 saved trajectories, 2 score baselines, 48 budget/method means')
    check_files({'inputs','reference'})
    from audit_upstream import audit
    upstream,details=audit()
    print('Frozen upstream, in order: signed/6, known classes/6, unknown classes/6')
    for r in upstream:
        print(r['seed'],r['signed_hits6'],r['known_classes6'],r['unknown_classes6'])
    print('Downstream at budget 16: predicted fraction, cosine')
    for row in table:
        if row['budget']==16:
            print(row['version'],row['method'],f"{row['proportion']:.2%}",f"{row['cosine']:.5f}")
    if args.out:
        for name,items in [('upstream',upstream),('protocols',details),('runs',rows),('by_budget',table)]:
            write_csv(args.out/(name+'.csv'),items)
        print('Saved',args.out)


if __name__=='__main__':
    main()
