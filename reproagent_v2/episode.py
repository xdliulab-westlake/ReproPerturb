"""One local episode per process. Controller sends one JSON object per line via stdin."""
import argparse
import json
import sys
from benchmark import choose
from replay import Cache, Session, TARGET, profile


def send(message):
    print(json.dumps(message, allow_nan=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--budget",type=int,choices=[4,8,12,16],default=16)
    args=parser.parse_args()
    s=Session(Cache(),args.budget,args.seed)
    scores=profile().reset_index()
    send(dict(target=TARGET, start="H4", budget=s.left, batch_size=4, search_seed=args.seed,
              objective="Use the available predictive feedback to prioritize high proportion and high cosine. "
                        "Final selection minimizes the sum of average ranks on queried three-seed means.",
              constraints="Only query catalog IDs. Return four distinct unqueried IDs and a short evidence summary.",
              profile=scores.to_dict("records"), catalog=s.catalog))
    for line in sys.stdin:
        try:
            msg=json.loads(line)
            if not isinstance(msg,dict):
                raise ValueError("Expected JSON object")
            batch=msg.get("ids")
            reason=msg.get("reason")
            if not isinstance(batch,list) or len(batch)!=4 or not all(isinstance(k,str) for k in batch):
                raise ValueError("Expected four IDs")
            if not isinstance(reason,str) or not reason.strip():
                raise ValueError("Provide a short evidence summary")
            s.query(batch,reason)
        except ValueError as exc:
            send(dict(error=str(exc),remaining=s.left))
            continue
        send(dict(**s.log[-1],recommendation=choose(s.seen)))
        if not s.left:
            return
    if s.left:
        raise SystemExit("Incomplete episode")


if __name__=="__main__":
    main()

