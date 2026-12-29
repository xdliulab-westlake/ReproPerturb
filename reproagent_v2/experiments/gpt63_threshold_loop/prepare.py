"""Build the frozen tasks from the existing dual-0.75 exports. No API calls."""
import csv
import json
import random
from pathlib import Path

import numpy as np

from api import read, save
from run import digest

SEEDS = (43, 44, 45)
ROOT = Path(__file__).resolve().parents[2]


def task(start, target, rows, order_seed):
    order = sorted(rows)
    random.Random(order_seed).shuffle(order)
    assert len(order) == 17 and all(len(rows[name]) == 3 for name in order)
    items = {name: rows[name] for name in order}
    return dict(
        start=start, target=target, items=items,
        flow_agreement={
            name: "unanimous" if len({v[2] for v in values}) == 1 else "split"
            for name, values in items.items()
        },
        relation_split=[
            name for name, values in items.items()
            if len({v[0] >= v[1] for v in values}) > 1
        ],
    )


def build_tasks():
    seed = read("config.json")["ordering_seed"]
    with (ROOT / "downstream_075/inputs/rankings.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    with np.load(ROOT / "panel_guard_075/archive.npz", allow_pickle=False) as panel:
        names = panel["paths"].tolist()
        ids = panel["test_ids"].tolist()
        targets = panel["types"][-11:].tolist()
        q = np.stack([panel[f"logits{s}"].reshape(11, 17, 2) for s in SEEDS])
        g = np.stack([panel[f"x{s}"][-11:, :34].reshape(11, 17, 2) for s in SEEDS])

    # Ignore historical ranks. Each pathway contributes one triple per seed.
    rows = {name: [] for name in names}
    for r in sorted(records, key=lambda v: int(v["seed"])):
        values = rows[r["pathway"]]
        assert int(r["seed"]) == SEEDS[len(values)] and r["direction"] in ("+", "-")
        values.append([float(r["positive"]), float(r["negative"]), r["direction"]])
    tasks = {"special": task("H4", "Hypoblast-like cell", rows, seed)}
    assert len(ids) == len(set(ids)) == len(targets) == 11
    for i, key in enumerate(ids):
        if not key.isalnum() or key == "special":
            raise ValueError("Invalid protocol ID")
        items = {
            name: [
                [float(q[j, i, k, 0]), float(q[j, i, k, 1]),
                 "+" if g[j, i, k, 0] >= g[j, i, k, 1] else "-"]
                for j in range(3)
            ]
            for k, name in enumerate(names)
        }
        tasks[key] = task("H4" if i < 5 else "H246", targets[i], items, seed)
    return tasks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without Python optimization flags.")
    folders = ("prompts", "raw_responses", "parsed_decisions", "decisions", "audits", "logs", "results")
    if any(Path(p).exists() for p in (*folders, "inputs.json", "freeze.json", "sealed.json", "reference")):
        raise SystemExit("Prepare in a fresh copy of the experiment directory.")
    tasks = build_tasks()
    # Match the byte representation used by the original panel freeze.
    with Path("inputs.json").open("x", encoding="utf-8", newline="\r\n") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2, allow_nan=False)
    for folder in folders:
        Path(folder).mkdir()
    save("freeze.json", {p: digest(p) for p in ("config.json", "inputs.json", "run.py", "api.py", "auditor.py")})
