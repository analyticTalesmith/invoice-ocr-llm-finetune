"""Claude arm on the shared sets (03's synthetic invoices, or public ones with private details removed; never DocILE).

Same system prompt and OCR text as the local models, through `claude -p` on the subscription.
usage: python scripts/pilot_claude.py [MODEL] [SET]   (default sonnet, pilot)
  pilot:   data/pilot/shared.jsonl     -> data/pilot/preds_pilot_shared_claude.jsonl, logs/pilot_claude_envelopes.jsonl
  heldout: data/heldout/heldout.jsonl  -> data/heldout/preds_heldout_claude.jsonl, logs/heldout_claude_envelopes.jsonl
  heldout_tree: data/heldout/heldout_v3.jsonl (layout-tree text) -> data/heldout/preds_heldout_claude_tree.jsonl
  real:    data/real_pilot/pilot.jsonl (public invoices redacted by real_pilot_build.py) -> data/real_pilot/preds_claude.jsonl
Resumes: ids already in the predictions file are skipped.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "sonnet"
SET = sys.argv[2] if len(sys.argv) > 2 else "pilot"
IN, PREDS, ENVELOPES = {
    "pilot": ("data/pilot/shared.jsonl", "data/pilot/preds_pilot_shared_claude.jsonl", "logs/pilot_claude_envelopes.jsonl"),
    "heldout": ("data/heldout/heldout.jsonl", "data/heldout/preds_heldout_claude.jsonl", "logs/heldout_claude_envelopes.jsonl"),
    "heldout_tree": ("data/heldout/heldout_v3.jsonl", "data/heldout/preds_heldout_claude_tree.jsonl",
                     "logs/heldout_claude_tree_envelopes.jsonl"),
    "real": ("data/real_pilot/pilot.jsonl", "data/real_pilot/preds_claude.jsonl", "data/real_pilot/claude_envelopes.jsonl"),
    "real_both": ("data/real_pilot/pilot_both.jsonl", "data/real_pilot/preds_both_claude.jsonl",
                  "data/real_pilot/claude_both_envelopes.jsonl"),
    "real_test": ("data/real_test/pilot_both.jsonl", "data/real_test/preds_both_claude.jsonl",
                  "data/real_test/claude_both_envelopes.jsonl"),
    "real_final": ("data/final_test/pilot_both.jsonl", "data/final_test/preds_both_claude.jsonl",
                   "data/final_test/claude_both_envelopes.jsonl"),
}[SET]
ALLOWED_IDS = ("cdd-", "fcc-", "test-", "final-") if SET.startswith("real") else ("inv-",)
rows = [json.loads(line) for line in open(ROOT / IN, encoding="utf-8")]
if any(not r["id"].startswith(ALLOWED_IDS) for r in rows):
    sys.exit("refusing: this set must contain only 03's synthetic invoices, or the redacted public ones for 'real'")

neutral_cwd = tempfile.mkdtemp()  # no CLAUDE.md, no project settings
done = set()
if (ROOT / PREDS).exists():
    done = {json.loads(line)["id"] for line in open(ROOT / PREDS, encoding="utf-8") if line.strip()}
with open(ROOT / PREDS, "a", encoding="utf-8") as preds, \
        open(ROOT / ENVELOPES, "a", encoding="utf-8") as envelopes:
    for row in rows:
        if row["id"] in done:
            continue
        system, user = row["messages"][0]["content"], row["messages"][1]["content"]
        cmd = ["claude", "-p", "--output-format", "json", "--model", MODEL, "--system-prompt", system,
               "--tools", "", "--strict-mcp-config", "--no-session-persistence"]
        start = time.perf_counter()
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                              cwd=neutral_cwd, shell=sys.platform == "win32")
        wall = round(time.perf_counter() - start, 2)
        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError:
            envelope = {"is_error": True, "raw_stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
        preds.write(json.dumps({"id": row["id"], "output": envelope.get("result") or ""}) + "\n")
        envelopes.write(json.dumps({"id": row["id"], "wall_s": wall, "cli": envelope}) + "\n")
        preds.flush(); envelopes.flush()
        print(json.dumps({"id": row["id"], "wall_s": wall, "is_error": envelope.get("is_error"),
                          "cost_usd": envelope.get("total_cost_usd")}), flush=True)
