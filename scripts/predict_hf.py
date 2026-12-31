"""Batched local inference with transformers (NF4, as in training). Prints progress counts only.

Usage: uv run python scripts/predict_hf.py MODEL_ID INPUT.jsonl OUTPUT.jsonl [--adapter DIR]
       [--limit N] [--max-batch-tokens 8192] [--max-new-tokens 200]

INPUT.jsonl rows are chat examples {"id", "messages"}; the last (assistant) message is dropped.
OUTPUT.jsonl rows are {"id", "output"}. Reruns skip ids already in OUTPUT, so a run can resume.
Memory is capped to what is free now: Windows would otherwise spill into system RAM silently.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HEADROOM_BYTES = 300 * 1024**2
PREFILL_CHUNK = 1024


def load_model(model_id, adapter):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16,
        use_kernels=False,  # the default pulls Hub kernels that need Triton
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def prompt_messages(messages):
    """The messages without a trailing assistant answer, if the example carries one."""
    return messages[:-1] if messages[-1]["role"] == "assistant" else messages


def batches(items, max_batch_tokens, max_batch_size=8):
    """Group length-sorted items so batch size x longest prompt stays under the budget."""
    batch = []
    for item in items:
        longest = max([len(i["ids"]) for i in batch] + [len(item["ids"])])
        if batch and (len(batch) + 1) * longest > max_batch_tokens or len(batch) == max_batch_size:
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def generate(model, tokenizer, batch, max_new_tokens, **options):
    encoded = tokenizer.pad({"input_ids": [i["ids"] for i in batch]}, return_tensors="pt").to(0)
    with torch.no_grad():
        out = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tokenizer.pad_token_id, **options)
    new = out[:, encoded["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new, skip_special_tokens=True), int((new != tokenizer.pad_token_id).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(max(0.1, (free - HEADROOM_BYTES) / total))
    print(f"memory cap: {(free - HEADROOM_BYTES) / 1024**3:.2f} GiB of {total / 1024**3:.2f} GiB")

    output = Path(args.output)
    done = set()
    if output.exists():
        done = {json.loads(line)["id"] for line in output.open(encoding="utf-8")}

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    items = []
    with open(args.input, encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["id"] in done:
                continue
            prompt = tokenizer.apply_chat_template(prompt_messages(row["messages"]), add_generation_prompt=True,
                                                   enable_thinking=False,  # Qwen3-8B thinks by default; the 4B's template ignores this
                                                   tokenize=True, return_dict=True)["input_ids"]
            items.append({"id": row["id"], "ids": prompt})
            if args.limit and len(items) >= args.limit:
                break
    items.sort(key=lambda i: len(i["ids"]))
    print(f"to do: {len(items)} (already done: {len(done)})")

    model = load_model(args.model_id, args.adapter)
    start, written, new_tokens, failed, in_pieces = time.time(), 0, 0, 0, 0
    with output.open("a", encoding="utf-8") as out:
        queue = [(batch, False) for batch in batches(items, args.max_batch_tokens)]
        while queue:
            batch, pieces = queue.pop(0)
            try:
                texts, n_new = generate(model, tokenizer, batch, args.max_new_tokens,
                                        **({"prefill_chunk_size": PREFILL_CHUNK} if pieces else {}))
                in_pieces += pieces
            except torch.OutOfMemoryError:
                texts = None
            if texts is None:  # retry out here: inside the handler, the failed attempt still holds its memory
                gc.collect()
                torch.cuda.empty_cache()
                if len(batch) > 1:
                    half = len(batch) // 2
                    queue[:0] = [(batch[:half], False), (batch[half:], False)]
                    continue
                if not pieces:  # read a prompt that doesn't fit whole in pieces; the answer is the same
                    queue.insert(0, (batch, True))
                    continue
                texts, n_new = [""], 0  # scored as invalid
                failed += 1
            for item, text in zip(batch, texts):
                out.write(json.dumps({"id": item["id"], "output": text}, ensure_ascii=False) + "\n")
            out.flush()
            written += len(batch)
            new_tokens += n_new
            elapsed = time.time() - start
            print(f"{written}/{len(items)} done, {elapsed:.0f}s, {written / elapsed:.2f} docs/s", flush=True)

    elapsed = time.time() - start
    print(json.dumps({"RESULT": {"documents": written, "seconds": round(elapsed, 1),
                                 "docs_per_s": round(written / max(elapsed, 1e-9), 3),
                                 "generated_tokens": new_tokens, "oom_failed": failed, "read_in_pieces": in_pieces,
                                 "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2)}}))


if __name__ == "__main__":
    main()
