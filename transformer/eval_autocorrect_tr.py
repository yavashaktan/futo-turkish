"""Verify FUTO GGUF v2 structure and evaluate Turkish autocorrect accuracy."""

from __future__ import annotations

import argparse
import json
import struct
import unicodedata
from pathlib import Path

import sentencepiece as spm
import torch
from gguf import GGUFReader, GGUFValueType
from transformers import LlamaForCausalLM

TR_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

TEST_CASES = [
    ("", "slm", "selam"),
    ("", "mrb", "merhaba"),
    ("", "tmm", "tamam"),
    ("", "tesekkurler", "teşekkürler"),
    ("", "gorusuruz", "görüşürüz"),
    ("Bugün hava çok ", "guzel", "güzel"),
    ("Yarın sabah ", "gelyorum", "geliyorum"),
    ("Bunu hiç ", "bilmiyom", "bilmiyorum"),
    ("Çok ", "onemli", "önemli"),
    ("Dışarıda ", "yagmur", "yağmur"),
    ("Türkçe klavye ", "calisiyor", "çalışıyor"),
    ("Akşam ", "gorusmek", "görüşmek"),
    ("Şimdi ", "gidiyom", "gidiyorum"),
    ("Bence bu ", "dogru", "doğru"),
    ("Sana ", "soyledim", "söyledim"),
    ("Benim ", "bilgisayr", "bilgisayar"),
    ("Üniversitede ", "ogrenci", "öğrenci"),
    ("Neden ", "boyle", "böyle"),
    ("Seninle ", "konusmak", "konuşmak"),
    ("Lütfen ", "bekle", "bekle"),
    ("Her şey ", "yolunda", "yolunda"),
    ("İyi ", "geceler", "geceler"),
    ("Kolay ", "gelsin", "gelsin"),
    ("Gerçekten ", "harika", "harika"),
    ("Yani ", "aslında", "aslında"),
]


def to_keypress_tokens(typed: str) -> list[str]:
    out = []
    for ch in typed.translate(TR_ASCII_MAP):
        base = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
        for c in base.upper():
            if "A" <= c <= "Z":
                out.append(f"<CHAR_{c}>")
    return out


def verify_gguf(gguf_path: Path) -> dict:
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        ver = struct.unpack("<I", f.read(4))[0]
    assert magic == b"GGUF", f"Invalid magic: {magic!r}"
    assert ver == 2, f"Expected GGUF v2, got v{ver}"

    r = GGUFReader(str(gguf_path))
    required = [
        "keyboardlm.languages",
        "keyboardlm.finetuning_count",
        "keyboardlm.history",
        "keyboardlm.features",
        "keyboardlm.ext_tokenizer_type",
        "keyboardlm.ext_tokenizer_data",
    ]
    for k in required:
        assert k in r.fields, f"Missing GGUF field: {k}"

    tok_field = r.fields["keyboardlm.ext_tokenizer_data"]
    assert tok_field.types[0] == GGUFValueType.ARRAY and tok_field.types[1] == GGUFValueType.UINT8, (
        f"ext_tokenizer_data must be [UINT8], got {tok_field.types}"
    )

    feats = bytes(r.fields["keyboardlm.features"].parts[r.fields["keyboardlm.features"].data[0]]).decode()
    assert "char_embed_mixing_v1" in feats, f"Missing char_embed_mixing_v1 in {feats}"
    assert "xbu_char_autocorrect_v1" in feats, f"Missing xbu_char_autocorrect_v1 in {feats}"

    return {
        "gguf_version": ver,
        "kv_count": len(r.fields),
        "tensor_count": len(r.tensors),
        "features": feats,
        "size_mb": round(gguf_path.stat().st_size / (1024 * 1024), 2),
    }


def eval_hf_autocorrect(ckpt_dir: Path, spm_path: Path) -> dict:
    sp = spm.SentencePieceProcessor()
    sp.load(str(spm_path))
    model = LlamaForCausalLM.from_pretrained(str(ckpt_dir)).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    bos = sp.bos_id()
    xbu = sp.piece_to_id("<XBU>")
    xbc = sp.piece_to_id("<XBC>")
    xec = sp.piece_to_id("<XEC>")

    top1 = 0
    details = []
    for ctx, typed, expected in TEST_CASES:
        ids = [bos]
        if ctx:
            ids.extend(sp.encode(ctx, out_type=int))
        ids.append(xbu)
        ids.extend(sp.piece_to_id(t) for t in to_keypress_tokens(typed))
        ids.append(xbc)

        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(
                inp,
                max_new_tokens=12,
                do_sample=False,
                eos_token_id=xec,
                pad_token_id=0,
            )
        gen_ids = out[0, len(ids) :].tolist()
        if xec in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(xec)]
        pred = sp.decode(gen_ids).replace("▁", " ").strip()
        ok = pred.lower() == expected.lower()
        top1 += int(ok)
        details.append({"ctx": ctx, "typed": typed, "expected": expected, "pred": pred, "ok": ok})

    return {
        "total": len(TEST_CASES),
        "top1_correct": top1,
        "top1_pct": round(100.0 * top1 / len(TEST_CASES), 1),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--spm", type=Path, default=Path("tokenizer/spm_tr.model"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/lm_eval_results.json"))
    args = parser.parse_args()

    gguf_info = verify_gguf(args.gguf)
    print(f"GGUF verified: {gguf_info}")
    eval_info = eval_hf_autocorrect(args.ckpt, args.spm)
    print(f"Autocorrect Top-1: {eval_info['top1_correct']}/{eval_info['total']} ({eval_info['top1_pct']}%)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"gguf": gguf_info, "autocorrect": eval_info}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
