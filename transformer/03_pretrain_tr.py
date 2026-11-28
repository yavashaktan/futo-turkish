"""Phase 3: Pretrain ~36M FUTO-compatible Turkish Llama model on corpus shards."""

from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import IterableDataset
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments


class PackedCorpusDataset(IterableDataset):
    """Stream corpus shards, tokenize with SentencePiece, and pack into fixed seq_len blocks."""

    def __init__(self, files: list[str], spm_path: str, seq_len: int = 512, seed: int = 42):
        self.files = files
        self.spm_path = spm_path
        self.seq_len = seq_len
        self.seed = seed

    def __iter__(self):
        sp = spm.SentencePieceProcessor()
        sp.load(self.spm_path)
        bos_id = sp.bos_id()
        eos_id = sp.eos_id()

        rng = random.Random(self.seed)
        files = list(self.files)
        buf: list[int] = []

        while True:
            rng.shuffle(files)
            for fp in files:
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        ids = [bos_id] + sp.encode(line, out_type=int) + [eos_id]
                        buf.extend(ids)
                        while len(buf) >= self.seq_len:
                            chunk = buf[: self.seq_len]
                            buf = buf[self.seq_len :]
                            yield {
                                "input_ids": torch.tensor(chunk, dtype=torch.long),
                                "labels": torch.tensor(chunk, dtype=torch.long),
                            }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="corpus/shard_*.txt")
    parser.add_argument("--spm", default="tokenizer/spm_tr.model")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/lm/pretrain"))
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    files = sorted(glob.glob(args.corpus))
    if not files:
        raise SystemExit(f"No corpus files found: {args.corpus}")

    config = LlamaConfig(
        vocab_size=15008,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = LlamaForCausalLM(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized Turkish Llama: {n_params / 1e6:.2f}M params", flush=True)

    train_ds = PackedCorpusDataset(files, args.spm, seq_len=args.seq_len)

    training_args = TrainingArguments(
        output_dir=str(args.out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=min(1000, args.max_steps // 10),
        lr_scheduler_type="cosine",
        weight_decay=0.1,
        bf16=torch.cuda.is_available(),
        logging_steps=100,
        save_steps=2500,
        save_total_limit=2,
        report_to=["none"],
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
    )
    trainer.train()
    trainer.save_model(str(args.out_dir / "final"))
    print(f"Saved pretrained model to {args.out_dir / 'final'}")


if __name__ == "__main__":
    main()
