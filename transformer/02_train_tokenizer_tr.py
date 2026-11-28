"""Phase 2: Train FUTO-compatible Turkish SentencePiece BPE tokenizer (vocab=15008)."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import sentencepiece as spm

SPACE = "▁"

TR_CHAT = [
    "slm", "mrb", "tmm", "nbr", "cvp", "tşk", "eyw", "bi", "noldu", "napıyosun",
    "iyiyim", "tamam", "selam", "merhaba", "evet", "hayır", "yok", "var", "olur",
    "olmaz", "tabii", "lütfen", "teşekkürler", "sağol", "görüşürüz", "inşallah",
    "maşallah", "aynen", "zaten", "galiba", "belki", "keşke", "sanki", "yani",
]

TR_FUNCTION = [
    "ve", "ile", "ama", "fakat", "lakin", "çünkü", "için", "gibi", "kadar",
    "göre", "karşı", "rağmen", "dolayı", "sonra", "önce", "şimdi", "artık",
    "hâlâ", "henüz", "bile", "dahi", "de", "da", "ki", "mi", "mı", "mu", "mü",
    "bu", "şu", "o", "bunlar", "şunlar", "onlar", "ben", "sen", "biz", "siz",
    "beni", "seni", "onu", "bizi", "sizi", "bana", "sana", "ona", "bize", "size",
    "benim", "senin", "onun", "bizim", "sizin", "onların", "kendi", "kendim",
    "bir", "iki", "üç", "dört", "beş", "çok", "az", "daha", "en", "pek",
    "her", "hiç", "bazı", "birçok", "biraz", "bütün", "tüm", "hepsi", "kimse",
    "ne", "nasıl", "neden", "niye", "niçin", "kim", "nereye", "nerede", "nereden",
    "zaman", "hangi", "kaç", "eğer", "şayet", "ise", "değil", "olarak", "üzere",
]

TR_VERBS = [
    "var", "yok", "oldu", "olur", "oluyor", "olacak", "olmuş", "olabilir",
    "gel", "geldi", "geliyor", "gelecek", "git", "gitti", "gidiyor", "gidecek",
    "yap", "yaptı", "yapıyor", "yapacak", "et", "etti", "ediyor", "edecek",
    "dedi", "diyor", "diye", "biliyorum", "bilmiyorum", "istiyorum", "lazım",
]

def with_suffix(words: list[str]) -> list[str]:
    return [w + SPACE for w in words]

# Deduplicate while preserving order
_seen: set[str] = set()
TR_SLOT_28_173: list[str] = []
for w in with_suffix(TR_CHAT + TR_FUNCTION + TR_VERBS):
    if w not in _seen:
        _seen.add(w)
        TR_SLOT_28_173.append(w)

while len(TR_SLOT_28_173) < 146:
    TR_SLOT_28_173.append(f"<FUTO{24 + len(TR_SLOT_28_173)}>")
TR_SLOT_28_173 = TR_SLOT_28_173[:146]

TR_SLOT_208_263 = with_suffix([
    "bugün", "yarın", "dün", "sabah", "akşam", "gece", "hemen", "şimdilik",
    "burada", "orada", "şurada", "böyle", "şöyle", "öyle", "güzel", "iyi",
    "kötü", "büyük", "küçük", "yeni", "eski", "doğru", "yanlış", "kolay",
    "zor", "önemli", "gerek", "gerçekten", "aslında", "özellikle", "örneğin",
    "ancak", "yalnızca", "sadece", "hem", "veya", "yada", "yahut", "madem",
    "çalışıyor", "görüyorum", "düşünüyorum", "sanırım", "umarım", "teşekkür",
    "merhabalar", "günaydın", "iyi geceler", "kolay gelsin", "hoşça kal",
    "tamamdır", "anladım", "bekliyorum", "geliyorum", "gidiyorum", "hazırım",
])
assert len(TR_SLOT_208_263) == 56

EMOJI = [
    "😂", "❤", "😍", "😭", "😘", "🙏", "👌", "👍", "💕", "🔥",
    "👀", "💯", "✨", "🥺", "😊", "💗", "🎂", "🎁", "🌟", "🎈",
    "💜", "💙", "✅", "😢", "😳", "💪", "💖", "🎶", "🙌", "⬅",
    "😋", "🙈", "💀", "😄", "🌹", "✌", "👉", "😞", "💛", "😜",
]
assert len(EMOJI) == 40


def build_user_defined_symbols() -> list[str]:
    symbols: list[str] = []
    symbols += [f"<FUTO{i}>" for i in range(24)]
    symbols += TR_SLOT_28_173
    symbols += ["<XBU>", "<XBC>", "<XEC>"]
    symbols += [f"<XC{i}>" for i in range(5)]
    symbols += [f"<CHAR_{c}>" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    symbols += TR_SLOT_208_263
    symbols += EMOJI
    assert len(symbols) == 300, f"Expected 300, got {len(symbols)}"
    return symbols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Corpus directory or glob")
    parser.add_argument("--out", default="tokenizer/spm_tr")
    parser.add_argument("--vocab-size", type=int, default=15008)
    parser.add_argument("--input-sentence-size", type=int, default=1_500_000)
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if corpus_path.is_dir():
        files = sorted(str(p) for p in corpus_path.glob("shard_*.txt"))
    else:
        files = sorted(glob.glob(args.corpus))
    if not files:
        raise SystemExit(f"No corpus files found at {args.corpus}")

    user_defined = build_user_defined_symbols()
    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out_prefix) + ".user_defined.json").write_text(
        json.dumps(user_defined, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    spm.SentencePieceTrainer.train(
        input=",".join(files),
        input_format="text",
        model_prefix=str(out_prefix),
        vocab_size=args.vocab_size,
        character_coverage=0.9995,
        model_type="bpe",
        treat_whitespace_as_suffix=True,
        user_defined_symbols=user_defined,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        byte_fallback=True,
        input_sentence_size=args.input_sentence_size,
        shuffle_input_sentence=True,
    )

    sp = spm.SentencePieceProcessor()
    sp.load(f"{out_prefix}.model")
    assert sp.get_piece_size() == args.vocab_size
    char_ids = [sp.piece_to_id(f"<CHAR_{c}>") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    assert char_ids == list(range(char_ids[0], char_ids[0] + 26)), "CHAR IDs must be sequential"
    for tok in ("<XBU>", "<XBC>", "<XEC>", "<XC0>", "<CHAR_A>"):
        assert sp.piece_to_id(tok) > 3, f"Missing {tok}"
    print(
        f"Tokenizer verified: vocab={sp.get_piece_size()} | "
        f"<XBU>={sp.piece_to_id('<XBU>')} | <CHAR_A>..Z={char_ids[0]}..{char_ids[-1]}"
    )


if __name__ == "__main__":
    main()
