# ReproAgent v2

ReproAgent studies how to spend a limited number of queries to a frozen ReproPerturb predictor. The example uses one starting population (H4) and one target (Hypoblast-like cells). This directory adds an experimental search layer. The repository's existing training, inference and signed-34 ranking workflows are unchanged.

## Select signed pathways from frozen scores

The [threshold loop](experiments/gpt63_threshold_loop/README.md) asks a language model to choose a cutoff, count and signed set across 17 pathways. A deterministic audit flags disagreements for another round. The [single-task repeat](experiments/gpt63_special_repeat/README.md) uses the same rules with an optional API summary. Both experiments are separate from the candidate search below. The threshold loop includes offline tests with synthetic scores.

## Try the planner without data

Use Python 3.10. From the repository root, run the following in a fresh environment.

```bash
cd reproagent_v2/downstream_075
python -m pip install -r requirements.txt
python smoke_check.py
```

The smoke check uses synthetic scores and a deterministic planner stub. It exercises two rounds of the actual search loop, verifies the final choice and checks that a rejected batch preserves the budget. It needs no GPU, model weights, external service or archived predictions.

## How the models connect

1. **Stage-1 and Stage-2** supply the prediction cache. SoftVQ encodes cells and the conditional population flow predicts cell-type composition and gene expression. The [research cache reader](replay.py) loads three model seeds (43, 44, 45), aligns 1,595 genes with the reference profile and computes cosine similarity. The [portable reader](downstream_075/replay.py) consumes exported predictions. The historical pool has 323 non-control combinations. It was constructed under earlier filtering rules and was kept fixed for the dual-0.75 comparison.
2. **Pathway scores** guide the search. In the [dual-0.75 experiment](hypo17_six_rerun_20261220/verify_methods.py), both the relation feature probe and the direct flow direction probe have amplitude 0.75 in model units. Each signed relation score averages its seven largest responses after scoring 64 backgrounds. For the six-pathway task, the stronger of two scores ranks each of 17 pathways. Direct flow responses supply the direction. This differs from ranking 34 signed alternatives together. The [planner input](downstream_075/agent.py) includes both signed priorities, the per-seed flow directions and a factor map.
3. **Planning** selects four new candidates per round for four rounds. The direct policy uses a local Qwen3-32B endpoint. The [paired policy](downstream_075/paired_agent.py) compares opposite directions in different backgrounds. [Guidance](downstream_075/paired_guidance.py) flags reversals that may warrant another comparison. The program validates proposals before releasing cached predictions. The planner sees feedback from completed queries. It cannot query arbitrary new combinations or change weights. The offline replay uses saved decisions.
4. **Selection** is deterministic. The [reader](downstream_075/benchmark.py) averages each metric across model seeds and minimizes the sum of descending ranks for predicted proportion and cosine among queried candidates. Ties go to the earlier query. The [optional guard](panel_guard_075/guard.py) requires unanimous signed top-six predictions across the three seeds. If none of the 16 proposals covers the set, it replaces the last proposal with the closest eligible candidate by component-set symmetric difference before querying the final batch. The reader then ranks only eligible queried candidates. Lack of consensus or an infeasible pool stops this analysis.
5. **Protocol evaluation** is a separate retrospective analysis. [Panel scoring](panel_guard_075/panel.py) checks the archived relation model and compares ways of decoding 11 protocols. The revised rule ranks pathways by the mean of their two directional scores, then assigns the stronger direction. Known-K uses the supplied count. Unknown-K calibrates the threshold and prior on grouped training folds. The 11 protocols do not define the search catalog.

## Replay with authorized assets

This source distribution excludes predictions, trajectory contents, labels, weights and derived reports. The [checksum manifest](downstream_075/frozen.json) lists the required relative filenames and SHA-256 hashes. The raw count matrix alone cannot replace these prepared inputs. Keep separate directories for the research scripts and the portable implementation. They have similarly named modules and different input layouts.

| Location | Required material and purpose |
| --- | --- |
| `downstream_075/inputs/` | `rankings.csv`, `drug_pathway_sign.csv`, `predictions.json`. One record per candidate with component names and predictions by seed. |
| `downstream_075/traces/`, `expected/`, `reference/` | Historical decisions, regression targets and separate scoring references. Planning excludes the evaluation labels. |
| `panel_guard_075/archive.npz` | Relation features, training labels, folds, holdout logits and protocol counts. [Export](panel_guard_075/export_archive.py) requires the trusted historical `uniform075` tree. |
| `hypo17_six_rerun_20261220/` | Historical upstream wrappers for the prepared Hypo17 release. They expect a sibling of `reproagent_v2` named `reproductions/hypo17_unified_release_20261027_retrain_20261109` containing the original environment, assets and CLI. Check GPU assignments before using them in a fresh working directory. |
| Top-level scripts | Original research workflow, including [sample overlap audit](audit.py), [rule baselines](benchmark.py), [JSON Lines interface](episode.py) and [resume logic](resume_agent.py). These require the historical project layout, including prepared expression data, pandas, PyTorch and Matplotlib. |

With the frozen export in place, run these from `reproagent_v2/` without Python optimization flags. The historical replay checks 30 traces, two score baselines and 48 method-by-budget means. The panel regression test reads the generated `results/` directory. Run it in a fresh copy.

```bash
(cd downstream_075 && python run.py && python -m unittest -q)
(cd panel_guard_075 && python run.py && python -m unittest -q test_panel)
```

To request new decisions with the frozen catalog and reference files, start a loopback vLLM service supporting guided JSON and model name `qwen3-32b` at `http://127.0.0.1:8117/v1`. From `downstream_075/`, run `python run.py --local --policy direct --out live_direct`. Other policies are `paired` and `guided`. Each run requires a new output directory. The offline path makes no model requests.

## Interpretation

The policy changes which predictions become visible. It does not generate independent measurements. Search seeds 0, 1 and 2 vary the search trajectory, while the three model seeds jointly score each query. Six correctly predicted directions, coverage of a predicted set and measured cell yield are different endpoints. The guard can achieve full coverage with random proposals too. The search pool and scoring choices have development exposure. The archived comparisons do not establish improved experimental yield or generalization to new targets.
