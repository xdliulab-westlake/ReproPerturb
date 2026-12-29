# Signed pathway selection with an audit loop

This experiment asks a language model to select signed pathways from frozen ReproPerturb scores. It operates on all 17 pathways at once. The candidate search described in [ReproAgent v2](../../README.md) is a separate experiment.

## Run an offline check

Use Python 3.10 or later. From the repository root, run the following commands without Python optimization flags. Verification relies on assertions.

```bash
cd reproagent_v2/experiments/gpt63_threshold_loop
python -m pip install -r requirements.txt
python -m unittest -v test_loop
```

These tests use synthetic scores and a stubbed response. They check audit feedback, the stop rule, sign changes, invalid counts and threshold exceptions. They require no API credentials, private data or GPU.

## What each component does

1. [prepare.py](prepare.py) builds one H4 to Hypoblast-like task and an 11-protocol panel. Each pathway has a positive score, a negative score and a Flow direction for each of seeds 43, 44 and 45. The prompt includes the starting state, target, shuffled items and agreement summaries. Reference sets, historical ranks and true counts stay out of the prompt.
2. [run.py](run.py) submits the [instruction](config.json) and the full task through [api.py](api.py). The model chooses a per-seed score, an aggregation, a threshold, a signed set and its count. The four scales are the larger directional score, the average of both, the score for each seed's Flow sign, and the score for the majority Flow sign. The aggregation can be mean, median, minimum or maximum. Membership uses the inclusive cutoff. Direction is a separate decision.
3. [auditor.py](auditor.py) checks the declared rule against the returned set, marks disagreements, reports margins and tests whether removing a seed changes membership. It reports discrepancies without correcting the selection. The next request includes the original task, previous decisions and the latest audit. An identical signed set in consecutive rounds stops the loop even when the model requests review. Other exits include cycles, resolution, no new audit information and the three-round limit. A retry is part of the same round.
4. [evaluate.py](evaluate.py) verifies the frozen files, responses, decisions, audits and stop conditions before reading references. It compares the first and last valid rounds. A hit requires the same pathway and sign. Panel micro F1 equals twice the number of hits divided by the sum of predicted and reference counts. Protocol exact match uses that protocol's reference. Class coverage accepts any exact match within a target class. The special task is scored separately.

## Run with authorized inputs

Use a fresh working copy and run scripts from this directory. The public source omits experimental inputs and saved outputs. The preparation script reads the existing exports below.

| File relative to this directory | Required fields |
| --- | --- |
| `../../downstream_075/inputs/rankings.csv` | Dual-0.75 rows with `pathway`, `seed`, `positive`, `negative`, `direction`. One row per pathway and seed. |
| [Panel export](../../panel_guard_075/export_archive.py) at `../../panel_guard_075/archive.npz` | `paths`, `test_ids`, the last 11 `types`, and `logits{s}` and `x{s}` for each seed. Holdout order must match the historical export, with five H4 tasks followed by six H246 tasks. |

Run `python prepare.py` offline to create the input file, output directories and SHA-256 manifest. The research runner, API client, auditor and configuration retain the original byte representation for archived hash checks. The preparation script adapts the original paths to these exports. The special task uses historical scores aggregated across backgrounds.

**Live requests are optional and incur charges.** Only use inputs you can send to the configured external API. With access to the configured model, supply `OPENAI_API_KEY` through the environment and run `python run.py`. The original client uses fixed model and price assumptions and an estimated budget check. Actual charges may differ. Review the code before a live run. Keep reference files outside the working directory until `sealed.json` exists.

## Score an existing run offline

For archived evaluation, use a complete trusted run directory with the matching frozen code, `config.json`, `inputs.json`, `freeze.json`, `sealed.json`, `prompts/`, `raw_responses/`, `decisions/`, `audits/`, `logs/` and a writable `results/` directory. Skip preparation and live requests. Supply `reference/panel.json` keyed by protocol ID with `celltype` and signed `truth` mappings, plus `reference/hypoblast_evaluation_only.json` mapping pathway names to 1 or -1. Run `python evaluate.py` to regenerate the CSV tables. No API key is needed.

Run `python report.py` for a Chinese Markdown report computed from those tables. For an optional Word copy, install `python-docx` and run `python format.py`. The [single-task repeat](../gpt63_special_repeat/README.md) has its own scoring script.

Agreement across rounds measures stability on fixed inputs. The audit adds no experimental measurements. Historical development exposure and the use of fixed scores limit claims about generalization or experimental yield.
