"""Tiny QLoRA loop (PEFT + TRL SFTTrainer) to prove the stack and measure VRAM/throughput.

usage: python scripts/train_qlora.py MODEL_ID OUT_DIR [MAX_STEPS]
"""
import json
import sys
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

model_id, out_dir = sys.argv[1], sys.argv[2]
max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40


class StepTimer(TrainerCallback):
    def __init__(self):
        self.times = []

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.times.append(time.perf_counter())


tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    dtype=torch.bfloat16, device_map={"": 0},
    use_kernels=False)  # default pulls Hub kernels (Liger) that need Triton: none on Windows
print("load peak MiB", torch.cuda.max_memory_allocated() // 2**20)

ds = load_dataset("json", data_files="data/train.jsonl", split="train")
timer = StepTimer()
trainer = SFTTrainer(
    model=model,
    processing_class=tok,
    train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                           task_type="CAUSAL_LM"),
    args=SFTConfig(
        output_dir=out_dir, max_steps=max_steps, per_device_train_batch_size=4,
        gradient_accumulation_steps=1, learning_rate=2e-4, lr_scheduler_type="constant",
        logging_steps=5, save_strategy="no", bf16=True, gradient_checkpointing=True,
        max_length=512, assistant_only_loss=False, completion_only_loss=None,
        optim="paged_adamw_8bit", report_to=[]),
    callbacks=[timer],
)
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
trainer.train()
elapsed = time.perf_counter() - t0
trainer.model.save_pretrained(out_dir + "/adapter")
tok.save_pretrained(out_dir + "/adapter")

steady = timer.times[5:]  # skip warm-up steps
sps = (len(steady) - 1) / (steady[-1] - steady[0]) if len(steady) > 1 else float("nan")
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
result = {
    "model": model_id, "steps": max_steps, "batch": 4, "max_length": 512,
    "train_seconds": round(elapsed, 1), "steady_steps_per_sec": round(sps, 3),
    "peak_alloc_mib": torch.cuda.max_memory_allocated() // 2**20,
    "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
}
print("RESULT", json.dumps(result))
