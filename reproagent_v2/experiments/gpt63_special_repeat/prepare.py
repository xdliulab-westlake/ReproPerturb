"""Reproduce the single-task variant using the panel run's special input."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

source = Path("../gpt63_threshold_loop")
folders = ("prompts", "raw_responses", "parsed_decisions", "decisions", "audits", "logs", "results")
files = ("inputs.json", "config.json", "api.py", "run.py", "auditor.py")
if not __debug__:
    raise SystemExit("Run without Python optimization flags.")
if any(Path(p).exists() for p in (*folders, *files, "freeze.json", "sealed.json", "reference", "hypoblast_evaluation_only.json")):
    raise SystemExit("Prepare in a fresh copy of the repeat directory.")

inputs = (source / "inputs.json").read_bytes()
freeze = json.loads((source / "freeze.json").read_bytes())
assert hashlib.sha256(inputs).hexdigest() == freeze["inputs.json"]
special = json.loads(inputs)["special"]
api = (source / "api.py").read_text(encoding="utf-8-sig")
original = "reasoning={'effort':'high'}"
assert api.count(original) == 1
api = api.replace(original, "reasoning={'effort':'high','summary':'auto'}")

for folder in folders:
    Path(folder).mkdir()
for name in ("config.json", "run.py", "auditor.py"):
    copyfile(source / name, name)
Path("api.py").write_bytes(api.encode("utf-8"))
Path("inputs.json").write_bytes(json.dumps({"special": special}, ensure_ascii=False, indent=2).encode())
hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
Path("freeze.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
