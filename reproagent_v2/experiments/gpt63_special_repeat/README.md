# Repeat the Hypoblast-like task

This variant uses only the special task from the [threshold loop](../gpt63_threshold_loop/README.md). It reuses the same decision and audit code. The request also asks the API for an optional reasoning summary. The summary field can be empty.

1. Install the [same dependencies](../gpt63_threshold_loop/requirements.txt) and prepare the adjacent threshold loop offline. The repeat uses its frozen inputs and source files. The panel does not have to be run.
2. In a fresh copy of this directory, run `python prepare.py`. It checks the input hash, copies the shared files, prepares the single task and freezes this run. Use Python without optimization flags.
3. For a new run, follow the parent experiment's data sharing and cost precautions. Set `OPENAI_API_KEY` in the environment. The optional `python access.py` performs an access check and a paid smoke request. Run `python run.py` for the actual decisions. Keep the reference file outside this directory until the run is sealed.
4. Once sealed, supply `hypoblast_evaluation_only.json` in this directory with pathway names mapped to 1 or -1. Run `python score.py` offline to write `results/rounds.csv`, `results/token_cost.csv` and `reasoning_summary.json`. For a complete trusted archive with the matching frozen scripts and request records, skip steps 1–3 after installing the dependencies and run only the scorer.

This repeat evaluates one historical signed set. It provides no measurement of panel coverage or experimental response. The original `special_6of6/` folder was a subset of the first run's records. It contains no separate decision algorithm.
