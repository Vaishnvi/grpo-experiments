# Results files

Result files copied from the GPU machine (none contain anything private). v3b was not run, so its two files are absent:

- from `~/POPE/hard/`: `pass_counts.json`, `base_resample.json`, `after_unguided.json`, `after_guided.json`, `prefix.json`, `after_guided_v2.json`
- from `~/POPE/evals/`: `pope_unguided.json`, `pope_guided.json`, `pope_guided_v2.json`
- from `~/POPE_v3/evals/`: `v3a_format.json` (and `v3b_format_solver.json` once run)
- from `~/POPE_v3/hard/`: `after_v3a.json`
- from `~/POPE_v3/audits/`: `pope_guided_v2_judge.json` (and the `_solver.json` audit once run)
- from `~/POPE_v3/`: `rescore.py` goes to `../v3/rescore.py`; from `~/POPE/`: `check_pope.py` goes to `../v2/check_pope.py`

Do not copy `runs/` (LoRA adapters) or any `.log` files.
