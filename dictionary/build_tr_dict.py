"""Build frequency-corrected, bigram-enriched Turkish AOSP dictionaries (.combined + .dict)."""

from __future__ import annotations

import argparse
import glob
import gzip
import math
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

TR_WORD_RE = re.compile(r"^[a-zçğıöşüA-ZÇĞIÖŞÜ]{1,28}$")
TOKEN_RE = re.compile(r"[a-zçğıöşüA-ZÇĞIÖŞÜ]+")
TR_LOWER = str.maketrans("ÇĞIİÖŞÜ", "çğıiöşü")


def tr_lower(s: str) -> str:
    return s.translate(TR_LOWER).lower()


def load_orig_words(gz_path: Path) -> dict[str, tuple[int, str]]:
    """Load base words and flags from FUTO's original tr_wordlist.combined.gz."""
    orig: dict[str, tuple[int, str]] = {}
    if not gz_path.exists():
        return orig
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith(" word="):
                continue
            parts = line.strip().split(",")
            kv = dict(p.split("=", 1) for p in parts if "=" in p)
            w = kv.get("word", "")
            if not TR_WORD_RE.match(w):
                continue
            freq = int(kv.get("f", "10"))
            flags = kv.get("flags", "")
            orig[w] = (freq, flags)
    return orig


def count_corpus(files: list[str], weight: int = 1) -> tuple[Counter[str], dict[str, Counter[str]]]:
    unigrams: Counter[str] = Counter()
    bigrams: dict[str, Counter[str]] = defaultdict(Counter)
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                toks = [m.group(0) for m in TOKEN_RE.finditer(line)]
                valid = [t for t in toks if TR_WORD_RE.match(t)]
                for i, w in enumerate(valid):
                    unigrams[w] += weight
                    if i + 1 < len(valid):
                        bigrams[w][valid[i + 1]] += weight
    return unigrams, bigrams


def scale_freq(raw: float, max_raw: float, lo: int = 15, hi: int = 225) -> int:
    if raw <= 0 or max_raw <= 0:
        return lo
    ratio = math.log1p(raw) / math.log1p(max_raw)
    return max(lo, min(hi, int(round(lo + (hi - lo) * ratio))))


def write_combined(
    out_path: Path,
    orig: dict[str, tuple[int, str]],
    unigrams: Counter[str],
    bigrams: dict[str, Counter[str]],
    max_words: int = 200_000,
    max_bigrams_per_word: int = 4,
) -> tuple[int, int]:
    merged: dict[str, float] = {}
    flags_map: dict[str, str] = {}

    for w, (ofreq, flags) in orig.items():
        # Downweight 2014 Wiki artifacts unless supported by modern corpus
        merged[w] = max(1.0, ofreq * 0.25)
        if flags:
            flags_map[w] = flags

    for w, cnt in unigrams.items():
        if cnt >= 4 or w in orig or w.islower():
            merged[w] = merged.get(w, 0.0) + cnt

    top_words = sorted(merged.items(), key=lambda x: x[1], reverse=True)[:max_words]
    if not top_words:
        raise SystemExit("No words collected!")
    max_raw = top_words[0][1]
    top_set = {w for w, _ in top_words}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    word_count = 0
    bigram_count = 0
    ts = int(time.time())

    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"dictionary=main:tr,locale=tr,description=Türkçe (futo-turkish),date={ts},version=55\n")
        for w, raw in top_words:
            freq = scale_freq(raw, max_raw, lo=15, hi=225)
            flags = flags_map.get(w, "")
            f.write(f" word={w},f={freq},flags={flags},originalFreq={freq}\n")
            word_count += 1

            bg_counter = bigrams.get(w)
            if bg_counter:
                top_bg = [(w2, c) for w2, c in bg_counter.most_common(12) if w2 in top_set and c >= 3][:max_bigrams_per_word]
                if top_bg:
                    max_bg = top_bg[0][1]
                    for w2, c in top_bg:
                        bf = scale_freq(c, max_bg, lo=90, hi=210)
                        f.write(f"  bigram={w2},f={bf}\n")
                        bigram_count += 1

    return word_count, bigram_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig-gz", type=Path, default=Path("dictionary/futo_orig_tr.combined.gz"))
    parser.add_argument("--corpus", default="corpus/shard_*.txt")
    parser.add_argument("--personal-corpus", type=Path, default=None)
    parser.add_argument("--jar", type=Path, default=Path("dictionary/aosp-dictionary-tools/dicttool_aosp.jar"))
    parser.add_argument("--out-combined", type=Path, required=True)
    parser.add_argument("--out-dict", type=Path, required=True)
    args = parser.parse_args()

    orig = load_orig_words(args.orig_gz)
    print(f"Loaded {len(orig)} base words from {args.orig_gz}", flush=True)

    files = sorted(glob.glob(args.corpus))
    print(f"Counting unigrams & bigrams across {len(files)} corpus shards...", flush=True)
    unigrams, bigrams = count_corpus(files, weight=1)

    if args.personal_corpus and args.personal_corpus.exists():
        print(f"Boosting with personal corpus: {args.personal_corpus}", flush=True)
        p_uni, p_bi = count_corpus([str(args.personal_corpus)], weight=250)
        unigrams.update(p_uni)
        for w, bg in p_bi.items():
            bigrams[w].update(bg)

    wc, bc = write_combined(args.out_combined, orig, unigrams, bigrams)
    print(f"Wrote {args.out_combined}: {wc} words, {bc} bigrams", flush=True)

    args.out_dict.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["java", "-jar", str(args.jar), "makedict", "-s", str(args.out_combined), "-d", str(args.out_dict)],
        check=True,
    )
    print(f"Compiled {args.out_dict} ({args.out_dict.stat().st_size / (1024*1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
