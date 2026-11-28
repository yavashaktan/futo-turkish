"""Phase 1: Build balanced Turkish corpus shards (opus-100 + wikipedia + fineweb-2)."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from datasets import load_dataset

WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def iter_opus_tr(max_docs: int):
    ds = load_dataset("Helsinki-NLP/opus-100", "en-tr", split="train", streaming=True)
    count = 0
    for row in ds:
        txt = clean_text(row["translation"].get("tr", ""))
        if 8 <= len(txt) <= 500:
            yield txt
            count += 1
            if count >= max_docs:
                break


def iter_wikipedia_tr(max_docs: int):
    ds = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)
    count = 0
    for row in ds:
        txt = clean_text(row.get("text", ""))
        if len(txt) >= 120:
            yield txt
            count += 1
            if count >= max_docs:
                break


def iter_fineweb_tr(max_docs: int):
    ds = load_dataset("HuggingFaceFW/fineweb-2", "tur_Latn", split="train", streaming=True)
    count = 0
    for row in ds:
        txt = clean_text(row.get("text", ""))
        if 80 <= len(txt) <= 8000:
            yield txt
            count += 1
            if count >= max_docs:
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--target-mb", type=int, default=600, help="Total corpus size in MB")
    parser.add_argument("--shard-mb", type=int, default=128)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()

    # Balanced mix: casual dialogue (opus), formal (wiki), modern web (fineweb-2)
    sources = [
        ("opus", iter_opus_tr(1_000_000)),
        ("fineweb", iter_fineweb_tr(350_000)),
        ("wiki", iter_wikipedia_tr(150_000)),
    ]

    shard_idx = 0
    shard_bytes = 0
    total_bytes = 0
    target_bytes = args.target_mb * 1024 * 1024
    shard_limit = args.shard_mb * 1024 * 1024

    f = (args.out_dir / f"shard_{shard_idx:05d}.txt").open("w", encoding="utf-8")
    active = list(sources)
    docs_written = 0

    try:
        while active and total_bytes < target_bytes:
            next_active = []
            for name, it in active:
                for _ in range(200):
                    try:
                        doc = next(it)
                    except StopIteration:
                        break
                    sig = hashlib.blake2b(doc[:200].encode("utf-8"), digest_size=8).hexdigest()
                    if sig in seen_hashes:
                        continue
                    seen_hashes.add(sig)
                    payload = doc + "\n"
                    b = len(payload.encode("utf-8"))
                    f.write(payload)
                    shard_bytes += b
                    total_bytes += b
                    docs_written += 1

                    if shard_bytes >= shard_limit:
                        f.close()
                        shard_idx += 1
                        shard_bytes = 0
                        f = (args.out_dir / f"shard_{shard_idx:05d}.txt").open("w", encoding="utf-8")

                    if total_bytes >= target_bytes:
                        break
                else:
                    next_active.append((name, it))
                if total_bytes >= target_bytes:
                    break
            active = next_active
            if docs_written % 20000 == 0 and docs_written > 0:
                print(
                    f"docs={docs_written} total_mb={total_bytes / (1024*1024):.1f} "
                    f"shards={shard_idx + 1}",
                    flush=True,
                )
    finally:
        f.close()

    print(f"Done: {docs_written} docs, {total_bytes / (1024*1024):.1f} MB across {shard_idx + 1} shards")


if __name__ == "__main__":
    main()
