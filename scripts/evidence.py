"""Evidence for the 06 case study: intervals, paired differences, speed, cost and loss curves.

Reads only 03 (synthetic) predictions, saved timings, Claude envelopes and training log histories.
DocILE appears only as aggregate losses and the published dev rates. Writes evidence/evidence.json
and the charts in evidence/.

usage: uv run --no-sync python scripts/evidence.py
"""
import json
import random
import sys
from math import sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from counts_only import run_counts_only  # noqa: E402
from heldout_score import four, read  # noqa: E402
from invoice_extract import parse_prediction, score_document  # noqa: E402

H = Path("data/heldout")
OUT = Path("evidence")
LADDER = [("rules_tree", "Rules only, no model (layout-tree text)"), ("untuned", "Untuned, row text"), ("v2_untuned", "Untuned, column text"),
          ("v3_untuned", "Untuned, layout-tree text"),
          ("run1_on_v2", "DocILE fine-tune (run 1)"), ("run3", "+ 03 invoices (run 3)"),
          ("v3_run5", "+ layout-tree text, wrapped names (run 5)"), ("claude_tree", "Claude Sonnet 5.5, layout-tree text")]
DISJOINT = [("rules_tree", "Rules only, no model"), ("run1_on_v2", "DocILE only (run 1)"), ("run4", "Column text (run 4)"),
            ("v3_run6", "Layout-tree text, wrapped names (run 6)"), ("claude_tree", "Claude Sonnet 5.5, layout-tree text")]
PAIRS = [("v3_run5", "claude_tree", None), ("v3_run3", "v3_run5", None), ("v3_run6", "claude_tree", "vendor_disjoint"),
         ("run4", "v3_run6", "vendor_disjoint"), ("claude_tree", "claude", None), ("v2_untuned", "untuned", None),
         ("rules_tree", "v3_untuned", None), ("rules_tree", "v3_run5", None)]
B = 10_000


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def correct_by_id(arm, golds):
    preds = {p["id"]: p["output"] for p in read(H / f"preds_heldout_{arm}.jsonl")}
    return {g["id"]: four(score_document(parse_prediction(preds.get(g["id"], "")), g["gold"])) for g in golds}


def paired_bootstrap(a, b, ids, seed=0):
    rng = random.Random(seed)
    diffs = [a[i] - b[i] for i in ids]
    n = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return round(sum(diffs) / n, 3), (round(stats[int(0.025 * B)], 3), round(stats[int(0.975 * B)], 3))


def arm_table(arms, golds):
    rows = []
    for arm, label in arms:
        c = correct_by_id(arm, golds)
        k, n = sum(c.values()), len(c)
        rows.append({"arm": arm, "label": label, "correct": k, "n": n, "rate": round(k / n, 3), "ci95": wilson(k, n)})
    return rows


def api_equivalent_cost(input_tokens, prompt_chars, output_tokens, input_usd_per_mtok, output_usd_per_mtok):
    """Estimate what the calls would cost as plain API requests, without the CLI's fixed overhead.

    Fits input_tokens = overhead + slope * prompt_chars by least squares; the intercept is the
    tokens every call carries whatever the prompt (Claude Code's own system prompt and tools).
    Returns the overhead, the mean lean input, and the list and Batch API cost per 1,000 calls.
    Output tokens (thinking included) are billed as they were.
    """
    n = len(prompt_chars)
    mx, my = sum(prompt_chars) / n, sum(input_tokens) / n
    slope = (sum((x - mx) * (y - my) for x, y in zip(prompt_chars, input_tokens))
             / sum((x - mx) ** 2 for x in prompt_chars))
    overhead = my - slope * mx
    lean_input = my - overhead
    mean_output = sum(output_tokens) / n
    per_call = (lean_input * input_usd_per_mtok + mean_output * output_usd_per_mtok) / 1e6
    return {"overhead_tokens": round(overhead), "mean_lean_input_tokens": round(lean_input),
            "mean_output_tokens": round(mean_output),
            "per_1000_usd": round(1000 * per_call, 2), "batch_per_1000_usd": round(500 * per_call, 2)}


def speed_and_cost():
    env = read(Path("logs/heldout_claude_tree_envelopes.jsonl"))
    prompts = {r["id"]: r["messages"] for r in read(Path("data/heldout/heldout_v3.jsonl"))}
    usage = [e["cli"]["usage"] for e in env]
    api = api_equivalent_cost(
        [u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"] for u in usage],
        [len(prompts[e["id"]][0]["content"]) + len(prompts[e["id"]][1]["content"]) for e in env],
        [u["output_tokens"] for u in usage],
        input_usd_per_mtok=2.0, output_usd_per_mtok=10.0)  # Sonnet 5.5 list prices, checked 2026-12-13
    cost = [e["cli"]["total_cost_usd"] for e in env]
    wall = sorted(e["wall_s"] for e in env)
    thinking = [e["cli"]["usage"]["output_tokens_details"]["thinking_tokens"] for e in env]
    # Run 6 on its 115 held-out invoices in layout-tree text, uninterrupted (logs/run6_chain.log). Run 5
    # has no full-set timing: it was stopped and resumed, and only its 160 longest invoices were timed.
    local_docs_per_s = 0.787
    watts = 180  # board power limit (nvidia-smi); an upper bound on draw
    kwh_per_1000 = watts * (1000 / local_docs_per_s) / 3_600_000
    return {
        "claude": {"model": "claude-sonnet-5-5 via claude -p", "calls": len(env),
                   "api_equivalent": api,
                   "cli_cost_per_1000_usd_upper_bound": round(1000 * sum(cost) / len(cost), 2),
                   "median_wall_s": wall[len(wall) // 2], "p90_wall_s": wall[int(0.9 * len(wall))],
                   "mean_thinking_tokens": round(sum(thinking) / len(thinking)),
                   "note": "api_equivalent is the plain Messages API cost at list price: the CLI's fixed "
                           "per-call overhead (the regression intercept) removed, our system prompt still billed "
                           "on every call (no caching), thinking billed as output. The CLI figure is an upper "
                           "bound that includes Claude Code's overhead. Paid here from an existing subscription."},
        "local": {"model": "Qwen3-4B-Instruct-2507 4-bit + LoRA, batched", "docs_per_s": local_docs_per_s,
                  "seconds_per_1000": round(1000 / local_docs_per_s), "peak_gpu_gib": 4.05,
                  "energy_kwh_per_1000_upper_bound": round(kwh_per_1000, 3),
                  "note": "speed from run 6 (115 invoices); peak memory from run 5 (its 160 longest invoices); "
                          "energy is an upper bound at the 180 W board limit; multiply by the local electricity rate"},
    }


def losses():
    out = {}
    for name, path in [("run1_docile", "data/docile/runs/run1"), ("run3_03", "data/o3dev/runs/run3"),
                       ("run4_03_vendor_disjoint", "data/o3dev_vd/runs/run4"), ("run5_03_tree", "data/o3dev_tree/runs/run5"),
                       ("run6_03_tree_vendor_disjoint", "data/o3dev_tree_vd/runs/run6")]:
        hist = json.loads((Path(path) / "log_history.json").read_text(encoding="utf-8"))
        out[name] = {"train": [(h["epoch"], round(h["loss"], 5)) for h in hist if "loss" in h],
                     "dev": [(h["epoch"], round(h["eval_loss"], 6)) for h in hist if "eval_loss" in h]}
    return out


def charts(ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bars(rows, title, path, highlight):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        labels = [r["label"] for r in rows]
        rates = [100 * r["rate"] for r in rows]
        lo = [100 * (r["rate"] - r["ci95"][0]) for r in rows]
        hi = [100 * (r["ci95"][1] - r["rate"]) for r in rows]
        colors = ["#2f6f9f" if r["arm"] in highlight else ("#8a8a8a" if r["arm"].startswith("claude")
                  else "#e3d3b8" if r["arm"].startswith("rules") else "#b9c9d6") for r in rows]
        ax.barh(labels, rates, xerr=[lo, hi], color=colors, capsize=3)
        for y, (v, r) in enumerate(zip(rates, rows)):
            ax.text(100 * r["ci95"][1] + 1.2, y, f"{v:.1f}%", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Invoices with vendor, number, date and total all correct (95% interval)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    bars(ev["heldout"]["arms"], "318 held-out invoices, layouts never seen in training", OUT / "ladder.png", {"v3_run5"})
    bars(ev["vendor_disjoint"]["arms"], "115 invoices from 5 vendors and layouts never seen in training",
         OUT / "vendor_disjoint.png", {"v3_run6"})

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (name, title) in zip(axes, [("run1_docile", "Run 1: DocILE (5,180 docs)"),
                                        ("run5_03_tree", "Run 5: + 03 invoices (432)"),
                                        ("run6_03_tree_vendor_disjoint", "Run 6: vendor-disjoint (258)")]):
        d = ev["losses"][name]
        ax.plot(*zip(*d["train"]), label="training loss", color="#b9c9d6")
        ax.plot(*zip(*d["dev"]), marker="o", label="dev loss", color="#2f6f9f")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    golds = read(H / "heldout_gold.jsonl")
    vd_ids = set(json.loads((H / "vendor_disjoint_ids.json").read_text(encoding="utf-8"))["ids"])
    vd_golds = [g for g in golds if g["id"] in vd_ids]
    ev = {"heldout": {"n": len(golds), "arms": arm_table(LADDER, golds)},
          "vendor_disjoint": {"n": len(vd_golds), "arms": arm_table(DISJOINT, vd_golds)},
          "paired_differences": {}}
    cache = {}
    for a, b, subset in PAIRS:
        ids = sorted(vd_ids) if subset else [g["id"] for g in golds]
        for arm in (a, b):
            cache.setdefault(arm, correct_by_id(arm, golds))
        diff, ci = paired_bootstrap(cache[a], cache[b], ids)
        ev["paired_differences"][f"{a}_minus_{b}" + (f"_{subset}" if subset else "")] = {
            "n": len(ids), "difference": diff, "ci95_bootstrap": ci}
    ev["docile_dev_all_five"] = {name: {"rate": r, "ci95": wilson(round(r * 400), 400)} for name, r in
                                 [("untuned", 0.155), ("run1_epoch2", 0.458), ("run2_epoch2", 0.420)]}
    ev["speed_and_cost"] = speed_and_cost()
    ev["losses"] = losses()
    ev["scorer"] = ("Dates that don't exist (e.g. September 31) are compared by year, month and day "
                    "(fix of 2026-12-22); every rate here uses it.")
    ev["caveat"] = ("Intervals resample invoices, which are clustered within 8 templates (5 vendors on the "
                    "disjoint set), so they understate the true uncertainty.")
    (OUT / "evidence.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    charts(ev)
    print(json.dumps({k: ev[k] for k in ("heldout", "vendor_disjoint", "paired_differences", "speed_and_cost")}, indent=1))


if __name__ == "__main__":
    run_counts_only(main)
