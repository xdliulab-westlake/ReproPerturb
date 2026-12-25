import json
import hashlib


def annotate(prompt):
    state = json.loads(prompt.splitlines()[0])
    labels = {}
    for action, spec in state["actions"].items():
        if not spec["parents"]:
            continue
        a,b = (state["pairs"][k] for k in spec["parents"])
        labels[action] = {metric: [x,y] for metric,x,y in zip(
            ["proportion","cosine"],a["delta"],b["delta"]) if x*y<0}
    if not labels:
        return prompt
    state["reversal_evidence"] = labels
    state["instruction"] = (
        "The signed deltas below reverse between the two parent pairs for each listed action. "
        "Prioritize testing this reversal with a cross action if informative. Cite both parent "
        "pair IDs if crossing. A reversal in only one metric is weaker evidence. You may instead "
        "select another action if more informative. Explain the evidence in one sentence.")
    return json.dumps(state,separators=(",",":"),allow_nan=False)+"\n/no_think"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
