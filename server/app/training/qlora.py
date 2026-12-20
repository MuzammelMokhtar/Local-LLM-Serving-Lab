"""QLoRA fine-tuning that fits in 4 GB.

Run:
    python -m app.training.qlora --epochs 3 --name lab-voice

The adapter lands in data/adapters/<name>/ and the running server can attach
it without a restart: POST /api/lab/adapter {"name": "lab-voice"}.

Why the defaults are what they are on a 4 GB card:
  * NF4 base weights + double quantisation -> the 0.5B base sits under 500 MB.
  * Gradient checkpointing trades ~20% step time for activation memory.
  * batch=1 with grad accumulation 8 gives an effective batch of 8 without
    ever materialising 8 sequences of activations.
  * paged_adamw_8bit survives the fragmentation spikes that kill fp32 Adam.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


class JsonlChat(Dataset):
    """Each line: {"messages": [{"role": ..., "content": ...}, ...]}"""

    def __init__(self, path: Path, tokenizer, max_len: int = 512):
        self.rows, self.tok, self.max_len = [], tokenizer, max_len
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.rows.append(json.loads(line)["messages"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        text = self.tok.apply_chat_template(self.rows[i], tokenize=False)
        enc = self.tok(text, truncation=True, max_length=self.max_len)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default=str(HERE / "data" / "style.jsonl"))
    ap.add_argument("--name", default="lab-voice")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
        device_map={"": 0} if torch.cuda.is_available() else "cpu")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    out = ROOT / "data" / "adapters" / args.name
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ROOT / "data" / "runs" / args.name),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            fp16=torch.cuda.is_available(),
            logging_steps=5,
            save_strategy="no",
            optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
            gradient_checkpointing=True,
            report_to=[],
        ),
        train_dataset=JsonlChat(Path(args.data), tok, args.max_len),
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    trainer.train()
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    if torch.cuda.is_available():
        print(f"peak VRAM during training: "
              f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    print(f"adapter saved to {out}  ->  POST /api/lab/adapter {{\"name\": \"{args.name}\"}}")


if __name__ == "__main__":
    main()
