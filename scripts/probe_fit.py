"""Probe QLoRA memory fit: 4-bit model + LoRA r=16 on all linear layers, batch 1,
non-reentrant gradient checkpointing (as TRL's SFTTrainer sets up), paged 8-bit AdamW;
three train steps per sequence length.

The process is capped at BUDGET_GIB of VRAM so an over-budget run raises OOM. Without
the cap the Windows driver's sysmem fallback silently spills into system RAM.

usage: python scripts/probe_fit.py MODEL_ID LEN [LEN ...]
"""
import json
import sys
import time

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

BUDGET_GIB = 6.5  # 8 GB card minus ~1.3 GB the Windows desktop holds, Ollama unloaded
torch.cuda.set_per_process_memory_fraction(
    BUDGET_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory)

use_liger = "--liger" in sys.argv
args = [a for a in sys.argv[1:] if a != "--liger"]
model_id, lengths = args[0], [int(x) for x in args[1:]]
if use_liger:  # fused linear cross-entropy: never materializes the full-vocab logits
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3
    apply_liger_kernel_to_qwen3(fused_linear_cross_entropy=True, cross_entropy=False)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                         task_type="CAUSAL_LM"))
model.train()  # HF applies gradient checkpointing only in training mode
opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=2e-4)
weights_mib = torch.cuda.memory_allocated() // 2**20
vocab = model.config.vocab_size

for n in lengths:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        times = []
        for _ in range(3):  # first step warms up; time the last two
            ids = torch.randint(0, vocab, (1, n), device="cuda")
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(input_ids=ids, labels=ids).loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        row = {"ok": True, "sec_per_step": round(sum(times[1:]) / 2, 3)}
    except torch.OutOfMemoryError:
        row = {"ok": False, "error": "OOM"}
        opt.zero_grad(set_to_none=True)
    row.update(model=model_id, liger=use_liger, seq_len=n, weights_mib=weights_mib,
               peak_alloc_mib=torch.cuda.max_memory_allocated() // 2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved() // 2**20)
    print("PROBE", json.dumps(row), flush=True)
    if not row["ok"]:
        break
