"""Audio Context Fine-Tuning (ACFT) for Turkish Whisper models (FUTO Voice Input)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from torch import nn
from transformers import (
    WhisperForConditionalGeneration,
    WhisperModel,
    WhisperProcessor,
)


def compute_partially_encoder(
    model: WhisperModel,
    input_features: torch.Tensor,
    n_audio_ctx: int,
) -> torch.Tensor:
    """Run Whisper encoder with a dynamic audio context length (n_audio_ctx <= 1500)."""
    diffy = 2 * n_audio_ctx - input_features.shape[2]
    if diffy > 0:
        input_features = nn.functional.pad(input_features, [0, diffy, 0, 0, 0, 0], "constant", 0.0)
    elif diffy < 0:
        input_features = input_features[:, :, :diffy]

    if n_audio_ctx == 1500:
        return model.encoder(input_features).last_hidden_state

    input_embeds = nn.functional.gelu(model.encoder.conv1(input_features))
    input_embeds = nn.functional.gelu(model.encoder.conv2(input_embeds))
    input_embeds = input_embeds.permute(0, 2, 1)

    embed_pos = model.encoder.embed_positions.weight[:n_audio_ctx]
    hidden_states = input_embeds + embed_pos
    hidden_states = nn.functional.dropout(
        hidden_states,
        p=model.encoder.dropout,
        training=model.encoder.training,
    )

    for encoder_layer in model.encoder.layers:
        if model.encoder.training and torch.rand([]).item() < model.encoder.layerdrop:
            continue
        hidden_states = encoder_layer(hidden_states, attention_mask=None)

    return model.encoder.layer_norm(hidden_states)


def build_decoder_input_ids(processor: WhisperProcessor, text: str) -> torch.Tensor:
    """Build Turkish transcription decoder prompt + target token ids."""
    prompt_ids = processor.get_decoder_prompt_ids(language="turkish", task="transcribe")
    sot_id = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    prefix = [sot_id] + [tok_id for _, tok_id in prompt_ids]
    text_ids = processor.tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor([prefix + text_ids], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run all epochs")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = load all train samples")
    parser.add_argument("--parquet-path", type=Path, default=None, help="Optional local parquet file")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/whisper-small-tr-acft"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ACFT on {device} | base={args.base_model}")

    processor = WhisperProcessor.from_pretrained(args.base_model)
    model_train = WhisperModel.from_pretrained(args.base_model).to(device).train()
    model_base = WhisperModel.from_pretrained(args.base_model).to(device).eval()
    for p in model_base.parameters():
        p.requires_grad_(False)

    if args.parquet_path and args.parquet_path.exists():
        ds_local = load_dataset("parquet", data_files=str(args.parquet_path), split="train")
        ds_local = ds_local.cast_column("audio", Audio(sampling_rate=16000))
        if args.max_samples > 0:
            ds_local = ds_local.select(range(min(args.max_samples, len(ds_local))))
        samples = ds_local
    else:
        ds_stream = load_dataset(
            "google/fleurs", "tr_tr", split="train", streaming=True, trust_remote_code=True
        )
        ds_stream = ds_stream.cast_column("audio", Audio(sampling_rate=16000))
        if args.max_samples > 0:
            ds_stream = ds_stream.take(args.max_samples)
        samples = list(ds_stream)
    print(f"Loaded {len(samples)} training samples.", flush=True)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model_train.parameters(), lr=args.lr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    optimizer.zero_grad()

    for epoch in range(args.epochs):
        perm = torch.randperm(len(samples), generator=torch.Generator().manual_seed(epoch)).tolist()
        running_loss = 0.0
        epoch_steps = 0
        t0 = time.perf_counter()

        for idx in perm:
            ex = samples[idx]
            waveform = ex["audio"]["array"]
            sr = ex["audio"]["sampling_rate"]
            duration = len(waveform) / sr
            if duration > 29.0 or duration < 0.5:
                continue

            text = (ex.get("raw_transcription") or ex.get("transcription") or "").strip()
            if not text:
                continue

            input_features = processor(
                waveform, sampling_rate=sr, return_tensors="pt"
            ).input_features.to(device)
            input_ids = build_decoder_input_ids(processor, text).to(device)

            n_ctx = int(round((1500.0 / 30.0) * duration))
            jitter_bound = max(1, min(64, n_ctx // 3))
            extra_ctx = torch.randint(-jitter_bound, jitter_bound + 1, (1,)).item()
            n_ctx = max(50, min(1500, n_ctx + extra_ctx))

            enc_partial = compute_partially_encoder(model_train, input_features, n_ctx)
            out_partial = model_train.decoder(
                input_ids=input_ids,
                encoder_hidden_states=enc_partial,
                output_hidden_states=True,
            )

            with torch.no_grad():
                enc_full = compute_partially_encoder(model_base, input_features, 1500)
                out_full = model_base.decoder(
                    input_ids=input_ids,
                    encoder_hidden_states=enc_full,
                    output_hidden_states=True,
                )

            loss = criterion(
                torch.cat(out_partial.hidden_states, 0),
                torch.cat(out_full.hidden_states, 0),
            )
            (loss / args.grad_accum).backward()

            running_loss += loss.item()
            epoch_steps += 1
            global_step += 1

            if global_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model_train.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if global_step % 50 == 0:
                avg = running_loss / max(1, epoch_steps)
                print(
                    f"epoch={epoch} step={global_step} avg_loss={avg:.6f} "
                    f"last_loss={loss.item():.6f} n_ctx={n_ctx} dur={duration:.1f}s",
                    flush=True,
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if global_step % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model_train.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        elapsed = time.perf_counter() - t0
        avg = running_loss / max(1, epoch_steps)
        print(f"Epoch {epoch} finished in {elapsed:.1f}s | steps={epoch_steps} | avg_loss={avg:.6f}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    print(f"Saving WhisperForConditionalGeneration checkpoint to {args.out_dir}...")
    full_model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    full_model.model = model_train.eval().cpu()
    full_model.save_pretrained(args.out_dir)
    processor.save_pretrained(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
