"""Supervised Turkish ASR fine-tuning for openai/whisper-small (v2 base before ACFT)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def load_parquet_asr(path: Path, text_col: str, max_samples: int = 0) -> Dataset:
    ds = load_dataset("parquet", data_files=str(path), split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    def normalize_cols(ex: dict) -> dict:
        txt = (ex.get(text_col) or "").strip()
        return {"audio": ex["audio"], "text": txt}

    keep = {"audio", "text"}
    ds = ds.map(normalize_cols, remove_columns=[c for c in ds.column_names if c not in keep])
    ds = ds.filter(lambda x: bool(x["text"]) and 0.5 <= (len(x["audio"]["array"]) / 16000.0) <= 29.0)
    return ds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--fleurs-train", type=Path, default=Path("data/fleurs_tr_train.parquet"))
    parser.add_argument("--cv17-train", type=Path, default=Path("data/cv17_tr_train.parquet"))
    parser.add_argument("--fleurs-val", type=Path, default=Path("data/fleurs_tr_val.parquet"))
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/whisper-small-tr-asr-v2"))
    args = parser.parse_args()

    processor = WhisperProcessor.from_pretrained(args.base_model, language="turkish", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    model.generation_config.language = "turkish"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    print("Loading datasets...", flush=True)
    train_parts = []
    if args.fleurs_train.exists():
        f_train = load_parquet_asr(args.fleurs_train, "raw_transcription")
        print(f"  fleurs_train: {len(f_train)} samples", flush=True)
        train_parts.append(f_train)
    if args.cv17_train.exists():
        c_train = load_parquet_asr(args.cv17_train, "transcription")
        print(f"  cv17_train: {len(c_train)} samples", flush=True)
        train_parts.append(c_train)

    train_ds = concatenate_datasets(train_parts).shuffle(seed=42)
    val_ds = load_parquet_asr(args.fleurs_val, "raw_transcription", max_samples=200)
    print(f"Total train={len(train_ds)} | val={len(val_ds)}", flush=True)

    def prepare(batch: dict) -> dict:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    train_ds = train_ds.map(prepare, remove_columns=train_ds.column_names, writer_batch_size=200)
    val_ds = val_ds.map(prepare, remove_columns=val_ds.column_names, writer_batch_size=200)

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100.0 * wer_metric.compute(predictions=pred_str, references=label_str)
        wer_uncased = 100.0 * wer_metric.compute(
            predictions=[p.lower() for p in pred_str],
            references=[r.lower() for r in label_str],
        )
        return {"wer": round(wer, 2), "wer_uncased": round(wer_uncased, 2)}

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=150,
        lr_scheduler_type="cosine",
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=300,
        save_strategy="steps",
        save_steps=300,
        save_total_limit=2,
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=50,
        report_to=["none"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=2,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()
    trainer.save_model(str(args.out_dir))
    processor.save_pretrained(str(args.out_dir))
    print(f"Saved best v2 ASR model to {args.out_dir}")


if __name__ == "__main__":
    main()
