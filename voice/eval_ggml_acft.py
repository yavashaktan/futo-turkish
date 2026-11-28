"""Evaluate GGML Whisper models with dynamic audio_ctx (-ac) on FLEURS tr_tr test."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import evaluate
import soundfile as sf
from datasets import Audio, load_dataset


def run_whisper_cli(
    cli_bin: Path,
    model_bin: Path,
    wav_path: Path,
    audio_ctx: int | None,
) -> tuple[str, float]:
    cmd = [
        str(cli_bin),
        "-m", str(model_bin),
        "-f", str(wav_path),
        "-l", "tr",
        "--no-timestamps",
        "-nt",
    ]
    if audio_ctx is not None:
        cmd.extend(["-ac", str(audio_ctx)])

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    text = " ".join(line.strip() for line in res.stdout.splitlines() if line.strip())
    return text, dt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, default=Path("whisper.cpp/build/bin/whisper-cli"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--dynamic-ac", action="store_true", help="Pass dynamic -ac scaled to clip duration")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/ggml_acft_results.json"))
    args = parser.parse_args()

    if args.parquet_path and args.parquet_path.exists():
        ds = load_dataset("parquet", data_files=str(args.parquet_path), split="train")
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        samples = list(ds.select(range(min(args.max_samples, len(ds)))))
    else:
        ds = load_dataset("google/fleurs", "tr_tr", split="test", streaming=True, trust_remote_code=True)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        samples = list(ds.take(args.max_samples))

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        wavs: list[tuple[Path, str, float]] = []
        for i, s in enumerate(samples):
            arr = s["audio"]["array"]
            sr = s["audio"]["sampling_rate"]
            dur = len(arr) / sr
            wav_path = tmp / f"sample_{i:03d}.wav"
            sf.write(wav_path, arr, sr)
            ref = (s.get("raw_transcription") or s["transcription"]).strip()
            wavs.append((wav_path, ref, dur))

        results = []
        for model_str in args.models:
            model_path = Path(model_str)
            preds, refs, times = [], [], []
            for wav_path, ref, dur in wavs:
                ac = None
                if args.dynamic_ac:
                    ac = max(64, min(1500, int(round((1500.0 / 30.0) * dur)) + 64))
                pred, dt = run_whisper_cli(args.cli, model_path, wav_path, ac)
                preds.append(pred)
                refs.append(ref)
                times.append(dt)

            wer = wer_metric.compute(predictions=preds, references=refs)
            wer_uncased = wer_metric.compute(
                predictions=[p.lower() for p in preds],
                references=[r.lower() for r in refs],
            )
            cer = cer_metric.compute(predictions=preds, references=refs)
            entry = {
                "model": model_path.name,
                "dynamic_ac": args.dynamic_ac,
                "num_samples": len(wavs),
                "wer": round(wer * 100, 2),
                "wer_uncased": round(wer_uncased * 100, 2),
                "cer": round(cer * 100, 2),
                "avg_sec_per_clip": round(sum(times) / len(times), 3),
                "preview": [{"ref": r, "pred": p} for r, p in zip(refs[:5], preds[:5])],
            }
            print(
                f"{entry['model']} (dynamic_ac={args.dynamic_ac}): "
                f"WER={entry['wer']}% | Uncased={entry['wer_uncased']}% | "
                f"CER={entry['cer']}% | Avg={entry['avg_sec_per_clip']}s/clip"
            )
            results.append(entry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
