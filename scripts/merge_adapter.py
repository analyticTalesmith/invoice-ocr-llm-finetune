"""Merge a LoRA adapter into its bf16 base model (on CPU) and save safetensors.

usage: python scripts/merge_adapter.py BASE_ID ADAPTER_DIR OUT_DIR
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id, adapter_dir, out_dir = sys.argv[1:4]
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map={"": "cpu"},
                                            use_kernels=False)
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
merged.save_pretrained(out_dir, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
print("merged ->", out_dir)
