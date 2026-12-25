"""Read-only input audit. Exports for evaluators only, never for the planning prompt."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
H = HERE.parent
R = H / "reproductions/hypo17_unified_release_20261027_retrain_20261109"
W = R / "run"
D = R / "h4_expanded_ligands_20261117"
F = H / "output/scfoundation_hypo_final_20260313_full"
SEEDS = (43, 44, 45)
TARGET = "Hypoblast-like cell"


def read(path):
    return json.loads(path.read_text())


def stage1_counts():
    # Embedding row indices refer to the v7 metadata, not sorted condition IDs.
    with np.load(F / "vqvae_scrna_split_hypo_hvg2000_metadata_v7.npz") as z:
        rows = z["embedding_rows"]
        train = z["train_embedding_rows"]
        np.testing.assert_array_equal(rows[z["train_idx"]], train)
    cond = pd.read_csv(F / "metadata_updated_v7.csv", usecols=["condition"])["condition"]
    assert len(cond) == len(rows) and np.array_equal(rows, np.arange(len(rows)))
    return cond.iloc[train].value_counts()


def audit():
    split = {}
    for seed in SEEDS:
        m = read(R / f"training/seed{seed}/split_manifest.json")
        cur = {key: m[key + "_samples"] for key in ("train", "val", "test")}
        assert not split or split == cur
        split = cur
    by_id = {s: k for k, ids in split.items() for s in ids}
    assert len(by_id) == sum(map(len, split.values())) == 181
    payload = torch.load(W / "assets/pair_records.pt", weights_only=True, map_location="cpu")
    records = {x["sample_id"]: x for x in payload["records"]}
    assert len(records) == len(payload["records"]) and set(records) == set(by_id)
    recipes = read(D / "recipes.json")["recipes"]
    pool = {tuple(sorted(x["drugs"])): x["recipe_id"] for x in recipes if x["order"]}
    assert len(pool) == 323
    ctx = pd.read_csv(W / "assets/context_split.csv").set_index("sample_id").split
    relation = set(read(W / "SHARED_FOLDS.json")["train_ids"])
    panel = set(pd.read_csv(W / "assets/panel11.csv").sample_id)
    for seed in SEEDS:
        feature_info = read(W / f"features/seed{seed}/COMPLETE.json")
        assert set(feature_info["train_ids"]) == relation
    drugs = {k: tuple(sorted(v["drug_names"])) for k, v in records.items()}
    def key(s):
        return (records[s]["control_sample_id"], drugs[s])
    contexts = {}
    for s in records:
        if ctx[s] == "train" and len(drugs[s]) == len(set(drugs[s])) == 2:
            contexts.setdefault(key(s), s)
    assert len(contexts) == 64 and len(relation) == 77
    train_drugs = {drugs[s] for s in split["train"]}
    train_keys = {key(s) for s in split["train"]}
    train_cells = stage1_counts()
    result = []
    for s, part in by_id.items():
        result.append(dict(sample=s, split=part, control=key(s)[0], stage1_train_cells=int(train_cells.get(s, 0)),
                           same_drugs_as_train=drugs[s] in train_drugs, same_start_and_drugs_as_train=key(s) in train_keys,
                           relation_train=s in relation, context_split=ctx[s], in_64_contexts=key(s) in contexts,
                           panel11=s in panel, drug_match_323=pool.get(drugs[s], ""),
                           H4_match_323=pool.get(drugs[s], "") if key(s)[0]=="H4" else ""))
    df = pd.DataFrame(result)
    test = df[df.split == "test"].copy()
    pred = []
    for seed in SEEDS:
        p = W / f"forward/seed{seed}/test"
        def table(name):
            t = pd.read_csv(p / f"celltype_proportion_{name}.csv").set_index("sample_id")
            assert t.index.is_unique and set(t.index) == set(test["sample"])
            return t.loc[test["sample"], payload["celltype_classes"]].astype(float)
        true = table("true")
        observed = np.stack([records[s]["terminal_celltype_proportion"].numpy() for s in true.index])
        np.testing.assert_allclose(true.values, observed, atol=1e-6)
        pred.append(table("predicted"))
    test["observed_hypo"] = true[TARGET].values
    test["predicted_hypo"] = (sum(pred) / len(pred))[TARGET].values
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sample_overlap.csv", index=False)
    test.to_csv(out / "test14_audit.csv", index=False)
    print(test.to_string(index=False))
    print(df.groupby(["split","control"]).agg(n=("sample","size"), matched=("H4_match_323",lambda x: (x!="").sum())))
    # Separate historical condition. Not part of the 181 actual Stage-2 pairs.
    import ast
    script = H / "scripts/prepare_h163_targeted_baseline_data.py"
    assignment = next(x for x in ast.parse(script.read_text()).body if isinstance(x, ast.Assign)
                      and getattr(x.targets[0], "id", None) == "H163_DRUGS")
    assert pool[tuple(sorted(ast.literal_eval(assignment.value)))] == "C140"
    assert "H163" not in records and key("H164")[0] == "H4" and pool[drugs["H164"]] == "C141"
    meta = pd.read_csv(H / "results/h163_targeted_baseline_20260910/h163_full/metadata.csv")
    assert set(meta.condition) == {"H163"}
    ens = pd.read_csv(D / "ensemble_rankings.csv").set_index("recipe_id")
    matched = test[test.H4_match_323 != ""]
    np.testing.assert_allclose(matched.predicted_hypo, ens.loc[matched.H4_match_323, "proportion"], atol=1e-6)
    history = ens.loc[["C140", "C141"], ["proportion","cosine","ensemble_rank"]].copy()
    history["sample"] = ["H163","H164"]
    history["observed_proportion"] = [(meta.celltype==TARGET).mean(),
        float(records["H164"]["terminal_celltype_proportion"][payload["celltype_classes"].index(TARGET)])]
    history["stage1_train_cells"] = [int(train_cells.get(s,0)) for s in history["sample"]]
    history["relation_train"] = history["sample"].isin(relation)
    history.to_csv(out/"historical_pair.csv")
    print(history.to_string())


if __name__ == "__main__":
    audit()

