"""Build a standalone F04 viewer from local raw trials. No server or CDN."""
import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("session")
args = parser.parse_args()
if not args.session.isidentifier():
    parser.error("Expected live run ID")
folder = root / "data/experiments/runs" / args.session
trials = []
for path in sorted(folder.glob("trial_*.json")):
    record = json.loads(path.read_text())
    if record["summary"]["index"]:
        trials.append(record)
if len(trials) != 192:
    raise ValueError("Expected 192 F04 trials")
data = json.dumps(trials, separators=(",", ":")).replace("<", r"\u003c")
html = (root/"src/stardeep/monitor/static/fishing.html").read_text(encoding="utf8")
output = folder / "F04.html"
output.write_text(html.replace("/*TRIALS*/[]", data), encoding="utf8")
print(output)
