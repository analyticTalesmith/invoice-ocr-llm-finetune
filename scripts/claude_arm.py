"""Claude arm smoke test: `claude -p` headless, JSON output, on the toy test set.

usage: python scripts/claude_arm.py [MODEL] [--schema]
Writes one JSON line per example to logs/claude_arm_<model>[_schema].jsonl.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
model = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "sonnet"
use_schema = "--schema" in sys.argv
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["vendor", "invoice_number", "date", "total", "currency"],
          "properties": {k: {"type": "string"} for k in
                         ["vendor", "invoice_number", "date", "total", "currency"]}}

out = ROOT / "logs" / f"claude_arm_{model}{'_schema' if use_schema else ''}.jsonl"
rows = [json.loads(line) for line in open(ROOT / "data" / "test.jsonl", encoding="utf-8")]
neutral_cwd = tempfile.mkdtemp()  # no CLAUDE.md, no project settings
with open(out, "w", encoding="utf-8") as f:
    for row in rows:
        system, user, gold = (m["content"] for m in row["messages"])
        cmd = ["claude", "-p", "--output-format", "json", "--model", model,
               "--system-prompt", system, "--tools", "", "--strict-mcp-config",
               "--no-session-persistence"]
        if use_schema:
            cmd += ["--json-schema", json.dumps(SCHEMA)]
        t = time.perf_counter()
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True,
                              encoding="utf-8", cwd=neutral_cwd, shell=sys.platform == "win32")
        wall = time.perf_counter() - t
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            res = {"raw_stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
        answer = res.get("structured_output") or res.get("result")
        try:
            pred = answer if isinstance(answer, dict) else json.loads(answer)
            exact = pred == json.loads(gold)
        except (TypeError, json.JSONDecodeError):
            exact = False
        rec = {"wall_s": round(wall, 2), "exact_match": exact, "gold": json.loads(gold), "cli": res}
        f.write(json.dumps(rec) + "\n")
        print(f"wall {wall:.1f}s exact={exact} result={str(answer)[:120]!r}", flush=True)
print("wrote", out)
