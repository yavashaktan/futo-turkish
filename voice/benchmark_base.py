"""Benchmark Turkish Whisper base/small candidates on Google FLEURS tr_tr."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import evaluate
import torch
from datasets import Audio, load_dataset
from transformers import pipeline

DEFAULT_MODELS = [
    "openai/whisper-base",
    "openai/whisper-small",
    "emredeveloper/whisper-small-tr",
    "Sercan/whisper-small-tr-2",
    "ogulcanakca/whisper-small-tr",
]


def evaluate_model(
    model_id: str,
    samples: list[dict],
    device: str,
    batch_size: int,
) -> dict:
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    asr = pipeline(
        task="automatic-speech-recognition",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )

    audio_inputs = [
        {"array": s["audio"]["array"], "sampling_rate": s["audio"]["sampling_rate"]}
        for s in samples
    ]
    references = [s["transcription"].strip() for s in samples]

    t0 = time.perf_counter()
    outputs = asr(
        audio_inputs,
        batch_size=batch_size,
        generate_kwargs={"language": "turkish", "task": "transcribe"},
    )
    elapsed = time.perf_counter() - t0

    predictions = [out["text"].strip() for out in outputs]

    wer = wer_metric.compute(predictions=predictions, references=references)
    cer = cer_metric.compute(predictions=predictions, references=references)
    wer_lower = wer_metric.compute(
        predictions=[p.lower() for p in predictions],
        references=[r.lower() for r in references],
    )

    return {
        "model_id": model_id,
        "num_samples": len(samples),
        "wer": round(wer * 100, 2),
        "wer_uncased": round(wer_lower * 100, 2),
        "cer": round(cer * 100, 2),
        "elapsed_sec": round(elapsed, 2),
        "samples_preview": [
            {"ref": r, "pred": p} for r, p in zip(references[:5], predictions[:5])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/fleurs_tr_base_results.json"),
    )
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    ds = load_dataset("google/fleurs", "tr_tr", split="test", streaming=True, trust_remote_code=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    if args.max_samples > 0:
        ds = ds.take(args.max_samples)
    samples = list(ds)

    results = []
    for model_id in args.models:
        print(f"\nEvaluating {model_id} on {len(samples)} FLEURS tr_tr samples...")
        try:
            res = evaluate_model(model_id, samples, device, args.batch_size)
            print(
                f"  WER: {res['wer']}% | Uncased WER: {res['wer_uncased']}% | "
                f"CER: {res['cer']}% | Time: {res['elapsed_sec']}s"
            )
            results.append(res)
        except Exception as exc:
            print(f"  FAILED: {exc}")
            results.append({"model_id": model_id, "error": str(exc)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
