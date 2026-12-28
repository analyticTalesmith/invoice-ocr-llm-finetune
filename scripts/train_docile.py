"""QLoRA fine-tune of Qwen3-4B-Instruct-2507 on DocILE (run 1: standard settings).

Up to 4 epochs on a cosine schedule; stops after the first epoch that doesn't lower dev loss.

Runs in WSL2 (scripts/wsl_run.sh): Windows application control can block torch's CUDA libraries.
Logs only losses, learning rate, timing and memory; never document content.

Data: data/docile/derived/train_fit.jsonl (training) and dev.jsonl (dev loss), from
docile_build.py and docile_dev_split.py. Each chat example becomes prompt (system + user) and
completion (assistant), so the loss covers only the answer.

usage: python scripts/train_docile.py OUT_DIR [--data DIR] [--epochs 4] [--max-steps N] [--resume]
                                       [--init-adapter DIR] [--lr 2e-4]
  --data: folder with train_fit.jsonl and dev.jsonl (default data/docile/derived; run 2 uses derived_v2)
  --init-adapter: continue training an existing LoRA adapter instead of starting a new one (run 3)
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback,
                          TrainerCallback)
from trl import SFTConfig, SFTTrainer

from counts_only import run_counts_only

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DERIVED = Path("data/docile/derived")
BUDGET_GIB = 6.5  # cap so an over-budget step raises OOM instead of spilling past the card


class StepTimer(TrainerCallback):
    """Prints optimizer steps per second and an ETA every logging step."""

    def __init__(self):
        self.start = None

    def on_step_begin(self, args, state, control, **kwargs):
        if self.start is None:
            self.start = (time.perf_counter(), state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.start is None or state.global_step == self.start[1]:
            return
        elapsed = time.perf_counter() - self.start[0]
        rate = (state.global_step - self.start[1]) / elapsed
        eta_min = (state.max_steps - state.global_step) / rate / 60
        print(json.dumps({"step": state.global_step, "of": state.max_steps,
                          "sec_per_step": round(1 / rate, 2), "eta_min": round(eta_min, 1),
                          "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}),
              flush=True)


def to_prompt_completion(example):
    return {"prompt": example["messages"][:2], "completion": example["messages"][2:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--data", type=Path, default=DERIVED)
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(
        BUDGET_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        dtype=torch.bfloat16, device_map={"": 0},
        use_kernels=False)  # Hub kernels need a download; Liger comes from the liger-kernel package

    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)

    data = load_dataset("json", data_files={"train": str(args.data / "train_fit.jsonl"),
                                            "dev": str(args.data / "dev.jsonl")})
    data = data.map(to_prompt_completion, remove_columns=["messages", "id"])

    timing_run = args.max_steps > 0
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=None if timing_run else data["dev"],
        peft_config=None if args.init_adapter else LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=args.out_dir,
            num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=1, gradient_accumulation_steps=16,  # effective batch 16
            per_device_eval_batch_size=1,
            learning_rate=args.lr, lr_scheduler_type="cosine", weight_decay=0.0,
            warmup_steps=0.03,  # a float below 1 is a ratio of total steps
            max_length=4096, completion_only_loss=True, use_liger_kernel=True,
            bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            logging_steps=5 if timing_run else 10,
            # One dev evaluation and one saved checkpoint per epoch. Training stops early once an
            # epoch fails to lower dev loss, and the best epoch's adapter is kept as the result.
            eval_strategy="no" if timing_run else "epoch",
            save_strategy="no" if timing_run else "epoch",
            load_best_model_at_end=not timing_run, metric_for_best_model="eval_loss",
            seed=42, report_to=[]),
        callbacks=[StepTimer()] + ([] if timing_run else [EarlyStoppingCallback(early_stopping_patience=1)]),
    )
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=args.resume or None)
    elapsed = time.perf_counter() - t0

    out = Path(args.out_dir)
    if not timing_run:
        trainer.model.save_pretrained(out / "adapter")
        tokenizer.save_pretrained(out / "adapter")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("RESULT", json.dumps({
        "steps": trainer.state.global_step, "train_minutes": round(elapsed / 60, 1),
        "sec_per_step": round(elapsed / max(1, trainer.state.global_step), 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "examples": len(data["train"]), "steps_per_epoch": -(-len(data["train"]) // 16),
    }), flush=True)


if __name__ == "__main__":
    run_counts_only(main)
