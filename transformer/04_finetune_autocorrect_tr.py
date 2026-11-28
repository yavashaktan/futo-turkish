"""Phase 4: 3-stage Turkish autocorrect + next-word fine-tuning for FUTO Keyboard LM."""

from __future__ import annotations

import argparse
import glob
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import IterableDataset
from transformers import LlamaForCausalLM, Trainer, TrainingArguments

TR_LOWER_MAP = str.maketrans("ÇĞIİÖŞÜ", "çğıiöşü")
TR_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

QWERTY_NEIGHBORS = {
    "q": "wa", "w": "qesa", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh",
    "u": "yıhj", "ı": "uojk", "o": "ıpşl", "p": "oğşi", "ğ": "püiş", "ü": "ği",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huıkmn", "k": "jıolöm", "l": "kopşçö", "ş": "plğiç",
    "i": "şğü", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njkö", "ö": "mkçl", "ç": "ölş",
}

TR_SHORTCUTS = {
    "selam": ["slm", "sa"],
    "merhaba": ["mrb", "slm"],
    "tamam": ["tmm", "tm", "ok"],
    "naber": ["nbr"],
    "teşekkürler": ["tsk", "tşk", "tskr"],
    "teşekkür": ["tsk", "tşk"],
    "eyvallah": ["eyw", "eyv"],
    "bir": ["bi"],
    "cevap": ["cvp"],
    "hayır": ["hyr"],
    "evet": ["evt"],
    "nasıl": ["nsl"],
    "neden": ["ndn"],
    "çünkü": ["cnk", "cunku"],
    "görüşürüz": ["grs", "grsrz"],
    "inşallah": ["ins", "inş"],
    "geliyorum": ["geliyom", "glyrm"],
    "gidiyorum": ["gidiyom", "gdyrm"],
    "bilmiyorum": ["bilmiyom", "blmyrm"],
    "yapıyorum": ["yapiyom", "ypyrm"],
}

WORD_RE = re.compile(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+")


def to_keypress_tokens(typed: str) -> list[str]:
    """Convert typed characters to FUTO <CHAR_A>.. <CHAR_Z> tokens."""
    out: list[str] = []
    for ch in typed:
        ch_mapped = ch.translate(TR_ASCII_MAP)
        decomposed = unicodedata.normalize("NFD", ch_mapped)
        base = "".join(c for c in decomposed if not unicodedata.combining(c))
        for c in base.upper():
            if "A" <= c <= "Z":
                out.append(f"<CHAR_{c}>")
    return out


def corrupt_word_tr(word: str, rng: random.Random) -> str:
    """Synthesize realistic Turkish mobile keyboard typos."""
    low = word.translate(TR_LOWER_MAP).lower()
    if low in TR_SHORTCUTS and rng.random() < 0.35:
        return rng.choice(TR_SHORTCUTS[low])

    # Drop Turkish diacritics (dominant mobile typo class)
    ascii_ver = word.translate(TR_ASCII_MAP)
    if ascii_ver != word and rng.random() < 0.45:
        return ascii_ver

    chars = list(ascii_ver if rng.random() < 0.5 else word)
    if len(chars) < 2:
        return "".join(chars)

    op = rng.choice(["neighbor", "transpose", "drop", "double"])
    idx = rng.randrange(len(chars))
    if op == "neighbor":
        c_low = chars[idx].lower()
        if c_low in QWERTY_NEIGHBORS:
            rep = rng.choice(QWERTY_NEIGHBORS[c_low])
            chars[idx] = rep.upper() if chars[idx].isupper() else rep
    elif op == "transpose" and len(chars) >= 2:
        i = rng.randrange(len(chars) - 1)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == "drop" and len(chars) >= 3:
        chars.pop(idx)
    elif op == "double":
        chars.insert(idx, chars[idx])
    return "".join(chars)


def build_word_freq(files: list[str], max_lines: int = 400_000) -> tuple[list[str], list[float]]:
    counts: Counter[str] = Counter()
    seen_lines = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                for m in WORD_RE.finditer(line):
                    w = m.group(0)
                    if 2 <= len(w) <= 20:
                        counts[w] += 1
                seen_lines += 1
                if seen_lines >= max_lines:
                    break
        if seen_lines >= max_lines:
            break

    vocab_words = [w for w, c in counts.items() if c >= 3]
    weights = [math.log(counts[w] + 1.0) for w in vocab_words]
    return vocab_words, weights


class IsolatedAutocorrectDataset(IterableDataset):
    """Stage 4a: <XBU><CHAR_*>...<XBC>correct <XEC> with loss masked to correction span."""

    def __init__(self, words: list[str], weights: list[float], spm_path: str, seq_len: int = 64, seed: int = 42):
        self.words = words
        self.weights = weights
        self.spm_path = spm_path
        self.seq_len = seq_len
        self.seed = seed

    def __iter__(self):
        sp = spm.SentencePieceProcessor()
        sp.load(self.spm_path)
        rng = random.Random(self.seed)

        bos_id = sp.bos_id()
        pad_id = sp.pad_id()
        xbu_id = sp.piece_to_id("<XBU>")
        xbc_id = sp.piece_to_id("<XBC>")
        xec_id = sp.piece_to_id("<XEC>")

        while True:
            batch_words = rng.choices(self.words, weights=self.weights, k=512)
            for w in batch_words:
                typo = corrupt_word_tr(w, rng)
                kp = to_keypress_tokens(typo)
                if not kp:
                    continue
                kp_ids = [sp.piece_to_id(t) for t in kp]
                corr_ids = sp.encode(w + " ", out_type=int)
                seq = [bos_id, xbu_id] + kp_ids + [xbc_id] + corr_ids + [xec_id]
                if len(seq) > self.seq_len:
                    continue
                xbc_pos = seq.index(xbc_id)
                labels = [-100] * len(seq)
                for k in range(xbc_pos + 1, len(seq)):
                    labels[k] = seq[k]

                pad_n = self.seq_len - len(seq)
                seq.extend([pad_id] * pad_n)
                labels.extend([-100] * pad_n)
                attn = [1] * (self.seq_len - pad_n) + [0] * pad_n

                yield {
                    "input_ids": torch.tensor(seq, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }


class InContextAutocorrectDataset(IterableDataset):
    """Stage 4b/4c: full sentences with in-place <XBU><CHAR_*>...<XBC>word <XEC> injection."""

    def __init__(
        self,
        files: list[str],
        spm_path: str,
        typo_rate: float = 0.22,
        seq_len: int = 512,
        seed: int = 42,
    ):
        self.files = files
        self.spm_path = spm_path
        self.typo_rate = typo_rate
        self.seq_len = seq_len
        self.seed = seed

    def __iter__(self):
        sp = spm.SentencePieceProcessor()
        sp.load(self.spm_path)
        rng = random.Random(self.seed)

        bos_id = sp.bos_id()
        eos_id = sp.eos_id()
        xbu_id = sp.piece_to_id("<XBU>")
        xbc_id = sp.piece_to_id("<XBC>")
        xec_id = sp.piece_to_id("<XEC>")

        buf: list[int] = []
        files = list(self.files)
        while True:
            rng.shuffle(files)
            for fp in files:
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if len(line) < 10:
                            continue
                        ids = [bos_id]
                        last_end = 0
                        for m in WORD_RE.finditer(line):
                            if m.start() > last_end:
                                ids.extend(sp.encode(line[last_end : m.start()], out_type=int))
                            word = m.group(0)
                            if len(word) >= 2 and rng.random() < self.typo_rate:
                                typo = corrupt_word_tr(word, rng)
                                kp = to_keypress_tokens(typo)
                                if kp:
                                    ids.append(xbu_id)
                                    ids.extend(sp.piece_to_id(t) for t in kp)
                                    ids.append(xbc_id)
                                    ids.extend(sp.encode(word, out_type=int))
                                    ids.append(xec_id)
                                else:
                                    ids.extend(sp.encode(word, out_type=int))
                            else:
                                ids.extend(sp.encode(word, out_type=int))
                            last_end = m.end()
                        if last_end < len(line):
                            ids.extend(sp.encode(line[last_end:], out_type=int))
                        ids.append(eos_id)

                        buf.extend(ids)
                        while len(buf) >= self.seq_len:
                            chunk = buf[: self.seq_len]
                            buf = buf[self.seq_len :]
                            yield {
                                "input_ids": torch.tensor(chunk, dtype=torch.long),
                                "labels": torch.tensor(chunk, dtype=torch.long),
                            }


def run_stage(model_dir: Path, out_dir: Path, ds: IterableDataset, max_steps: int, batch: int, grad_accum: int, lr: float) -> Path:
    model = LlamaForCausalLM.from_pretrained(str(model_dir))
    args = TrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=min(300, max_steps // 10),
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_available(),
        logging_steps=100,
        save_steps=max(1000, max_steps // 2),
        save_total_limit=1,
        report_to=["none"],
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    trainer.train()
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-dir", type=Path, default=Path("checkpoints/lm/pretrain/final"))
    parser.add_argument("--corpus", default="corpus/shard_*.txt")
    parser.add_argument("--personal-corpus", type=Path, default=None, help="Optional personal chat .txt for Stage 4c")
    parser.add_argument("--spm", default="tokenizer/spm_tr.model")
    parser.add_argument("--out-root", type=Path, default=Path("checkpoints/lm"))
    parser.add_argument("--stage", choices=["a", "b", "c", "all"], default="all")
    args = parser.parse_args()

    files = sorted(glob.glob(args.corpus))
    if not files:
        raise SystemExit(f"No corpus files found: {args.corpus}")

    cur_dir = args.pretrain_dir

    if args.stage in ("a", "all"):
        print("=== Stage 4a: Isolated Autocorrect ===", flush=True)
        words, weights = build_word_freq(files)
        print(f"Sampled {len(words)} Turkish words for synthetic typos", flush=True)
        ds_a = IsolatedAutocorrectDataset(words, weights, args.spm, seq_len=64)
        cur_dir = run_stage(cur_dir, args.out_root / "stage_a", ds_a, max_steps=3000, batch=64, grad_accum=4, lr=1e-4)

    if args.stage in ("b", "all"):
        print("=== Stage 4b: In-Context Autocorrect ===", flush=True)
        b_in = cur_dir if args.stage == "all" else args.out_root / "stage_a/final"
        ds_b = InContextAutocorrectDataset(files, args.spm, typo_rate=0.22, seq_len=512)
        cur_dir = run_stage(b_in, args.out_root / "stage_b", ds_b, max_steps=4000, batch=8, grad_accum=4, lr=5e-5)

    if args.stage in ("c", "all"):
        print("=== Stage 4c: Conversational Adaptation ===", flush=True)
        c_in = cur_dir if args.stage == "all" else args.out_root / "stage_b/final"
        c_files = [str(args.personal_corpus)] if args.personal_corpus and args.personal_corpus.exists() else files[:1]
        ds_c = InContextAutocorrectDataset(c_files, args.spm, typo_rate=0.10, seq_len=256)
        cur_dir = run_stage(c_in, args.out_root / "stage_c", ds_c, max_steps=1500, batch=16, grad_accum=2, lr=2e-5)

    print(f"Final fine-tuned checkpoint ready at: {cur_dir}")


if __name__ == "__main__":
    main()
