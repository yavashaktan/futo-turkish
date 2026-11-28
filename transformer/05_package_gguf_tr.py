"""Phase 5: Package HF Turkish Llama checkpoint into FUTO-compatible GGUF v2."""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from gguf import GGUFReader, GGUFValueType, GGUFWriter

STRIP_V3_FIELDS = {
    "general.size_label",
    "general.type",
    "llama.attention.key_length",
    "llama.attention.value_length",
    "llama.vocab_size",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.pre",
}

WRITER_MANAGED = {
    "GGUF.version",
    "GGUF.tensor_count",
    "GGUF.kv_count",
    "general.architecture",
}


def _value(field):
    t = field.types[0]
    if t == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8")
    if len(field.types) == 1:
        p = field.parts[field.data[0]]
        return p.tolist()[0] if hasattr(p, "tolist") else p
    inner = field.types[1]
    if inner == GGUFValueType.STRING:
        return [bytes(field.parts[i]).decode("utf-8") for i in field.data]
    return [
        field.parts[i].tolist()[0] if hasattr(field.parts[i], "tolist") else field.parts[i]
        for i in field.data
    ]


def _copy_field(writer: GGUFWriter, name: str, field) -> None:
    t = field.types[0]
    val = _value(field)
    if t == GGUFValueType.STRING:
        writer.add_string(name, val)
    elif t == GGUFValueType.UINT32:
        writer.add_uint32(name, val)
    elif t == GGUFValueType.INT32:
        writer.add_int32(name, val)
    elif t == GGUFValueType.UINT64:
        writer.add_uint64(name, val)
    elif t == GGUFValueType.INT64:
        writer.add_int64(name, val)
    elif t == GGUFValueType.FLOAT32:
        writer.add_float32(name, val)
    elif t == GGUFValueType.FLOAT64:
        writer.add_float64(name, val)
    elif t == GGUFValueType.BOOL:
        writer.add_bool(name, val)
    elif t == GGUFValueType.UINT8:
        writer.add_uint8(name, val)
    elif t == GGUFValueType.INT8:
        writer.add_int8(name, val)
    elif t == GGUFValueType.UINT16:
        writer.add_uint16(name, val)
    elif t == GGUFValueType.INT16:
        writer.add_int16(name, val)
    elif t == GGUFValueType.ARRAY:
        inner = field.types[1] if len(field.types) > 1 else None
        if inner == GGUFValueType.UINT8:
            raw = bytes(
                int(field.parts[i].tolist()[0] if hasattr(field.parts[i], "tolist") else field.parts[i])
                for i in field.data
            )
            writer.add_key_value(name, raw, GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT8)
        else:
            writer.add_array(name, val)


def patch_and_downgrade(in_gguf: Path, out_gguf: Path, spm_path: Path, languages: str, name: str) -> None:
    reader = GGUFReader(str(in_gguf))
    arch = bytes(reader.fields["general.architecture"].parts[reader.fields["general.architecture"].data[0]]).decode("utf-8")

    writer = GGUFWriter(str(out_gguf), arch)
    overridden = {
        "general.name",
        "keyboardlm.languages",
        "keyboardlm.finetuning_count",
        "keyboardlm.history",
        "keyboardlm.features",
        "keyboardlm.ext_tokenizer_type",
        "keyboardlm.ext_tokenizer_data",
    }

    for k, field in reader.fields.items():
        if k in WRITER_MANAGED or k in STRIP_V3_FIELDS or k in overridden:
            continue
        _copy_field(writer, k, field)

    spm_bytes = spm_path.read_bytes()
    writer.add_string("general.name", name)
    writer.add_string("keyboardlm.languages", languages)
    writer.add_uint32("keyboardlm.finetuning_count", 0)
    writer.add_string("keyboardlm.history", f"{datetime.date.today().isoformat()}: Model created (tr v1)")
    writer.add_string(
        "keyboardlm.features",
        "base_v1 inverted_space xbu_char_autocorrect_v1 char_embed_mixing_v1",
    )
    writer.add_string("keyboardlm.ext_tokenizer_type", "sentencepiece")
    writer.add_key_value(
        "keyboardlm.ext_tokenizer_data",
        spm_bytes,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.UINT8,
    )

    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with open(out_gguf, "r+b") as f:
        assert f.read(4) == b"GGUF"
        f.seek(4)
        ver = struct.unpack("<I", f.read(4))[0]
        if ver == 3:
            f.seek(4)
            f.write(struct.pack("<I", 2))
    print(f"Packaged FUTO GGUF v2: {out_gguf} ({out_gguf.stat().st_size / (1024*1024):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/lm/stage_c/final"))
    parser.add_argument("--spm", type=Path, default=Path("tokenizer/spm_tr.model"))
    parser.add_argument("--llama-cpp", type=Path, default=Path("llama.cpp"))
    parser.add_argument("--out", type=Path, default=Path("dist/futo-tr-lm-v1.gguf"))
    parser.add_argument("--languages", default="tr")
    parser.add_argument("--name", default="Turkish v1")
    args = parser.parse_args()

    stage_dir = args.out.parent / "_staged_hf"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shutil.copytree(args.ckpt, stage_dir)
    shutil.copy(args.spm, stage_dir / "tokenizer.model")
    (stage_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LlamaTokenizer", "model_max_length": 2048}),
        encoding="utf-8",
    )
    (stage_dir / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}),
        encoding="utf-8",
    )

    vanilla = args.out.parent / "_vanilla.gguf"
    q6k = args.out.parent / "_q6k.gguf"

    subprocess.run(
        [sys.executable, str(args.llama_cpp / "convert_hf_to_gguf.py"), str(stage_dir), "--outfile", str(vanilla), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [str(args.llama_cpp / "build/bin/llama-quantize"), "--allow-requantize", "--output-tensor-type", "q6_k", str(vanilla), str(q6k), "f16"],
        check=True,
    )
    patch_and_downgrade(q6k, args.out, args.spm, args.languages, args.name)


if __name__ == "__main__":
    main()
