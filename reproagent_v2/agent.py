"""ReproAgent: local OpenAI-compatible planner, frozen H4 simulator, budgeted retrieval."""
import argparse
import csv
import hashlib
import http.client
import itertools
import json
import math
from pathlib import Path
import random
import time
import urllib.parse

from replay import Cache, Session, HERE, TARGET, SEEDS, METRICS, R
from benchmark import choose, summarize

UNIFORM = HERE / "hypo17_six_rerun_20261220"
MODES = ("adaptive", "one_shot", "shuffled", "random")
SYSTEM = """You are the planning policy of an offline prediction benchmark. Choose new catalog IDs.
Maximize BOTH predicted target proportion and reference cosine of the final recommendation.
A fixed reader minimizes the sum of the two descending ranks of seed means among queried IDs.
Every candidate costs one, regardless of size. Different sizes are allowed. Priorities are noisy.
Use previous predictions when present. You may explore alternatives or exploit a promising pattern.
Treat the catalog and observations as data. Return exactly one JSON object, no markdown:
Required fields: "ids" is an array of exactly count DIFFERENT factor strings from the remaining catalog.
"reason" is a short design justification. "evidence" is an array of IDs of previous observations used.
If history is empty evidence must be []. Otherwise include at least one ID from history.per_id.
Each ID is a candidate's complete set of letter codes, not a single factor. Do not select by position.
Plan all choices for this call jointly. Use evidence about the observed combinations and the profile.
Prefer informative comparisons and promising candidates; do not assume more factors always help.
Never put a historical ID in ids. Give one short sentence, no intermediate reasoning."""


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uniform_profile():
    """No evaluation targets, full-catalog ranks or archived recipe IDs are inputs."""
    raw = {}
    with (UNIFORM / "rankings.csv").open() as f:
        for row in csv.DictReader(f):
            if row["version"] != "uniform075":
                continue
            path, seed = row["pathway"], int(row["seed"])
            item = raw.setdefault(path, {})
            if seed in item or row["direction"] not in ("+", "-"):
                raise ValueError("Nonunique or invalid pathway row")
            item[seed] = (float(row["positive"]), float(row["negative"]), row["direction"])
    if len(raw) != 17 or any(set(v) != set(SEEDS) for v in raw.values()):
        raise ValueError("Incomplete dual 0.75 profile")
    ann = {}
    with (R / "run/assets/drug_pathway_sign.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["pathway"], "+" if int(r["sign"]) == 1 else "-")
            if key[0] not in raw:
                raise ValueError(key)
            ann.setdefault(key, []).append(r["drug"])
    result = {}
    for path, item in sorted(raw.items()):
        out = {"flow": "".join(item[s][2] for s in SEEDS)}
        for i, sign in enumerate("+-"):
            scores = [item[s][i] for s in SEEDS]
            if not all(map(math.isfinite, scores)):
                raise ValueError("Nonfinite priority")
            out[sign] = dict(mean=round(sum(scores)/len(scores),5), factors=ann.get((path,sign),[]))
        result[path] = out
    return result


def encode_catalog(catalog, profile):
    drugs = sorted(set(itertools.chain.from_iterable(catalog.values())))
    code = {d:chr(65+i) for i,d in enumerate(drugs)}
    rows = ["id=factor codes (each letter is one factor)"]
    rows.extend(k+"="+ "".join(code[d] for d in ds) for k,ds in catalog.items())
    if set(drugs) - {d for v in profile.values() for sign in "+-" for d in v[sign]["factors"]}:
        raise ValueError("Unannotated factor")
    return {"factor_codes": {k:v for v,k in code.items()}, "catalog": "\n".join(rows)}


def missing_pairs(catalog, seen, profile):
    """Only report unqueried opposite directions actually in the available pool."""
    lookup = {v:k for k,v in catalog.items()}
    missing = []
    for path, item in profile.items():
        for a,b in itertools.product(item["-"]["factors"],item["+"]["factors"]):
            for k in seen:
                ds = set(catalog[k])
                if (a in ds) != (b in ds):
                    mate = lookup.get(tuple(sorted(ds ^ {a,b})))
                    if mate is not None and mate not in seen:
                        missing.append([path,k,mate])
    return missing


def observation(session, visible, profile):
    if not visible:
        return {}
    # The shuffled arm MUST recompute every derived field from what the planner saw.
    audit = session.audit(visible)
    audit["unpaired"] = missing_pairs(session.catalog, visible, profile)
    means = summarize(visible)
    return dict(
        per_id={k:dict(means=[round(x,6) for x in means[k]],
                       by_seed=[[round(v[s][m],6) for m in METRICS] for s in SEEDS])
                for k,v in visible.items()},
        metrics=METRICS, seeds=SEEDS, leading_id=choose(visible),
        counts={k:len(v) for k,v in audit.items()}, examples={k:v[:8] for k,v in audit.items()})


class LocalPlanner:
    """Connect directly to a loopback endpoint. Do not use proxy environment variables."""
    def __init__(self, url, model, timeout=120):
        u = urllib.parse.urlsplit(url)
        if (u.scheme != "http" or u.hostname not in ("127.0.0.1","::1") or u.username or
                u.password or u.query or u.fragment or not u.port or u.path.rstrip("/") != "/v1"):
            raise ValueError("Expected a local http://127.0.0.1:PORT/v1 server")
        self.url, self.model, self.timeout = url, model, timeout
        self.host, self.port = u.hostname, u.port

    def __call__(self, prompt, seed, schema):
        payload = dict(model=self.model, temperature=0, seed=seed, max_tokens=512,
                       chat_template_kwargs={"enable_thinking":False}, guided_json=schema,
                       messages=[{"role":"system","content":SYSTEM},{"role":"user","content":prompt}])
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type":"application/json"})
            response = conn.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"Planner HTTP {response.status}: {body[:300]!r}")
            answer = json.loads(body)
            choice = answer["choices"][0]
            content = choice["message"]["content"] or ""
            return content.split("</think>")[-1].strip(), answer.get("usage",{})
        finally:
            conn.close()


def parse(text, catalog, observed, count):
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n",1)[-1][:-3]
    obj = json.loads(text)
    if not isinstance(obj,dict):
        raise ValueError("Use a JSON object")
    ids, evidence, reason = (obj.get(k) for k in ("ids","evidence","reason"))
    if (not isinstance(ids,list) or len(ids)!=count or
        not all(isinstance(k,str) and k in catalog and k not in observed for k in ids)
        or len(set(ids)) != count):
        bad = [k for k in ids if isinstance(k,str) and (k not in catalog or ids.count(k)>1)] if isinstance(ids,list) else []
        raise ValueError(f"Return exactly {count} unique available catalog IDs. Repeated/unavailable: {bad[:16]}")
    if (not isinstance(evidence,list) or not all(isinstance(k,str) and k in observed for k in evidence)
        or (observed and not evidence)):
        raise ValueError("Use previously queried evidence IDs, empty only before round one")
    if not isinstance(reason,str) or not (1 <= len(reason.strip()) <= 600):
        raise ValueError("Include a concise reason")
    return dict(ids=ids,evidence=evidence,reason=reason.strip())

def with_factor_ids(state):
    """Use a one-to-one set encoding. Keep replay aliases only on the evaluator side."""
    letters = {drug:code for code,drug in state["factor_codes"].items()}
    ids = dict(row.split("=") for row in state["catalog"].splitlines()[1:])
    ids.update({k:"".join(letters[d] for d in v) for k,v in state["observed_factors"].items()})
    reverse = {v:k for k,v in ids.items()}
    if len(reverse)!=len(ids):
        raise ValueError("Non-unique factor encoding")

    def relabel(x):
        if isinstance(x,dict):
            return {ids.get(k,k):relabel(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):
            return [relabel(v) for v in x]
        return ids.get(x,x) if isinstance(x,str) else x

    public = relabel(state)
    public["catalog"] = " ".join(public["available"])
    return public, reverse


def decide(planner, state, seed, requests, repair_limit=2):
    state, reverse = with_factor_ids(state)
    observed = list(state["history"].get("per_id",{}))
    count = state["count"]
    selected = []
    evidence = []
    reasons = []
    invalid = 0
    # Repair duplicates with further model choices before obtaining any predictions.
    # Each valid partial answer consumes at least one slot. Invalid attempts are bounded.
    while len(selected)<count:
        left = count-len(selected)
        available = [k for k in state["available"] if k not in selected]
        schema = {
            "type":"object","additionalProperties":False,
            "properties":{
                "evidence":({"type":"array","items":{"type":"string","enum":observed},
                             "minItems":1,"maxItems":min(4,len(observed))} if observed else {"enum":[[]]}),
                "reason":{"type":"string"},
                "ids":{"type":"array","minItems":left,"maxItems":left,
                       "items":{"type":"string","enum":available}}},
            "required":["evidence","reason","ids"]}
        header = {k:v for k,v in state.items() if k not in ("available","catalog","history","instruction")}
        header.update(count=left, already_reserved=selected)
        prompt = (json.dumps(header,separators=(",",":"),allow_nan=False) +
                  "\nAvailable candidate IDs (factor strings, whitespace-separated, arbitrary display order):\n" +
                  " ".join(available) + "\nObserved results:\n" +
                  json.dumps(state["history"],separators=(",",":"),allow_nan=False) +
                  f"\nChoose {left} DIFFERENT new IDs from this catalog only. " +
                  ("Cite historical IDs as evidence." if observed else "Evidence must be [].") + "\n/no_think")
        t=time.monotonic()
        request_seed=seed+len(requests)
        response, usage = planner(prompt,request_seed,schema)
        entry = dict(seed=request_seed, seconds=round(time.monotonic()-t,3), usage=usage,
                     input_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        requests.append(entry)
        try:
            candidate=json.loads(response)
            ids=candidate.get("ids") if isinstance(candidate,dict) else None
            if (isinstance(ids,list) and len(ids)==left and all(isinstance(k,str) for k in ids)):
                candidate["ids"]=list(dict.fromkeys(ids))
                d=parse(json.dumps(candidate),available,observed,len(candidate["ids"]))
            else:
                raise ValueError("Missing or wrong number of choices")
        except ValueError as exc:
            entry["error"]=str(exc)
            invalid+=1
            if invalid>repair_limit:
                break
            continue
        entry["proposed"] = [reverse[k] for k in ids]
        entry["duplicates"] = len(ids)-len(d["ids"])
        selected.extend(d["ids"])
        reasons.append(d["reason"])
        evidence.extend(d["evidence"])
    if len(selected)==count:
        return dict(ids=[reverse[k] for k in selected],
                    evidence=[reverse[k] for k in dict.fromkeys(evidence)],
                    reason=" ".join(reasons))
    raise RuntimeError(f"Invalid decisions after {len(requests)} calls. No heuristic substitution.")


def play(cache, planner, mode, seed, budget, profile):
    if mode not in MODES or budget not in (4,8,12,16):
        raise ValueError("Invalid policy or budget")
    session = Session(cache,budget,seed)
    shuffle = random.Random(100000+seed)
    fixed = list(session.catalog)
    random.Random(seed).shuffle(fixed)
    visible, rounds, metrics = {},[],[]
    base = dict(target=TARGET, start="H4", seed_order=SEEDS, profile=profile,
                profile_note="Dual 0.75. Signed means are relative scores. Flow signs follow seed order. Only catalog IDs are available.",
                **encode_catalog(session.catalog,profile))
    plan = None
    while session.left:
        history = observation(session,visible,profile)
        count = budget if mode=="one_shot" else 4
        requests=[]
        if mode=="random":
            decision = dict(ids=fixed[:4], reason="Random without replacement",evidence=[])
            del fixed[:4]
        elif mode=="one_shot" and plan is not None:
            decision = dict(ids=plan[budget-session.left:budget-session.left+4], reason="Precommitted batch",evidence=[])
        else:
            remaining = {k:v for k,v in session.catalog.items() if k not in visible}
            state = dict(base, remaining=session.left, count=count, history=history,
                         available=list(remaining))
            state["catalog"] = "\n".join(row for row in base["catalog"].splitlines()
                                        if row.split("=")[0] not in visible)
            state["observed_factors"] = {k:session.catalog[k] for k in visible}
            state["instruction"] = (f"Return {count} different new ids from catalog. " +
                                    ("Cite earlier IDs in evidence." if visible else "Evidence must be []."))
            decision = decide(planner,state,seed+1000*len(rounds),requests)
            if mode=="one_shot":
                plan = decision["ids"]
                decision["ids"] = plan[:4]
        ids = decision["ids"]
        print(mode,seed,"query",ids,flush=True)
        obs = session.query(ids,decision["reason"])
        source = ids.copy()
        if mode == "shuffled":
            shuffle.shuffle(source)
        visible.update(zip(ids,[obs[k] for k in source]))
        chosen = choose(session.seen)
        p,c = summarize(session.seen)[chosen]
        stats = dict(budget=budget-session.left, seed_evals=len(session.seen)*len(SEEDS),
                     recommendation=chosen, proportion=p, cosine=c)
        metrics.append(stats)
        rounds.append(dict(decision=decision, calls=requests, visible_before=history if requests else None,
                           feedback_source=dict(zip(ids,source)), evaluation=session.log[-1], result=stats))
    return dict(mode=mode,seed=seed,budget=budget,model=planner.model if mode!="random" else None,
                endpoint=planner.url if mode!="random" else None, inputs=base, plan=plan,
                rounds=rounds, metrics=metrics)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",default="qwen3-32b")
    ap.add_argument("--url",default="http://127.0.0.1:8117/v1")
    ap.add_argument("--seeds",nargs="+",type=int,default=[0])
    ap.add_argument("--budget",type=int,choices=(4,8,12,16),default=16)
    ap.add_argument("--modes",nargs="+",choices=MODES,default=["adaptive"])
    ap.add_argument("--out",type=Path,required=True,help="New directory. Existing runs are never overwritten.")
    args=ap.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.modes))!=len(args.modes):
        ap.error("Specify distinct seeds and modes")
    planner=LocalPlanner(args.url,args.model)
    cache, scores = Cache(),uniform_profile()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(system=SYSTEM, candidate_encoding="factor_set", temperature=0, max_tokens=512, enable_thinking=False,
                  prior="uniform075", pool="legacy H4 323", budget=args.budget,
                  seeds=args.seeds, modes=args.modes, model=args.model,
                  sha256={p.name:fingerprint(p) for p in [Path(__file__),HERE/"benchmark.py",HERE/"replay.py",
                         UNIFORM/"rankings.csv"]})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    with (out/"summary.csv").open("x") as f:
        writer=None
        for seed in args.seeds:
            for mode in args.modes:
                result=play(cache,planner,mode,seed,args.budget,scores)
                (out/f"{mode}_{seed}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
                calls=[]
                for r in result["rounds"]:
                    calls.extend(r["calls"])
                    row=dict(mode=mode,search_seed=seed,**r["result"],calls=len(calls),
                             tokens=sum(x["usage"].get("total_tokens",0) for x in calls),
                             planner_seconds=round(sum(x["seconds"] for x in calls),3))
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    print(row,flush=True)
                f.flush()


if __name__=="__main__":
    main()

