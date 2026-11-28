**🇬🇧 English** | [🇹🇷 Türkçe](README.tr.md)

# futo-turkish

Turkish on-device AI models, AOSP dictionary, and reproducible training pipelines for **FUTO Keyboard** & **FUTO Voice Input**.

* **Pre-built Models (Hugging Face):** https://huggingface.co/haktanyavas/futo-turkish
* **Pre-built Models (GitHub Releases):** https://github.com/yavashaktan/futo-turkish/releases/tag/v1.0.0

## 1. Voice Input (`voice/`) — Turkish Whisper + ACFT

- **v1 (`ggml-whisper-small-tr-acft-q8_0.bin`, 252 MB):** `openai/whisper-small` + Audio Context Fine-Tuning (`futo-org/whisper-acft`, 6 epochs on FLEURS `tr_tr` train).
- **v2 (`ggml-whisper-small-tr-v2-acft-q8_0.bin`, 252 MB):** Supervised Turkish ASR fine-tuning (`google/fleurs` `tr_tr` + `ysdede/commonvoice_17_tr_fixed`, 1800 steps) followed by 6-epoch ACFT.

### FLEURS `tr_tr` Test Benchmark (30 clips, `whisper-cli -ac` dynamic context)

| Model | WER | Uncased WER | CER | Avg Time |
|---|---|---|---|---|
| `v1` (`openai/whisper-small` + ACFT) | 22.20% | 20.40% | 5.00% | 1.501 s/clip |
| `v2` (Turkish ASR + ACFT) | **19.13%** | **17.51%** | **4.43%** | 1.519 s/clip |

## 2. Transformer LM (`transformer/`) — ~36M Turkish Llama (GGUF v2)

- **Architecture:** `LlamaConfig` (`vocab_size=15008`, `hidden_size=512`, `intermediate_size=1024`, `num_hidden_layers=8`, `num_attention_heads=8`, `max_position_embeddings=2048`, `rms_norm_eps=1e-6`).
- **Tokenizer (`02_train_tokenizer_tr.py`):** SentencePiece BPE with `treat_whitespace_as_suffix=True`, 300 structured user-defined symbols (`<XBU>`, `<XBC>`, `<XEC>`, `<XC0..4>`, sequential `<CHAR_A>..<CHAR_Z>`, Turkish frequent words/shortcuts, emoji).
- **Training:**
  1. `01_build_corpus_tr.py` — 500 MB balanced Turkish corpus (`opus-100` `en-tr`, `fineweb-2` `tur_Latn`, `wikimedia/wikipedia` `20231101.tr`).
  2. `03_pretrain_tr.py` — 15,000 steps (`seq_len=512`, `bf16`).
  3. `04_finetune_autocorrect_tr.py` — 3-stage autocorrect fine-tuning (Turkish diacritic restoration, QWERTY neighbor/transposition typos, shortcuts, in-context injection, conversational adaptation).
  4. `05_package_gguf_tr.py` — `Q6_K` output tensor, `keyboardlm.*` metadata (`char_embed_mixing_v1`), `UINT8` embedded SentencePiece, GGUF v2 downgrade (`61.5 MB`).

### Autocorrect Evaluation (`eval_autocorrect_tr.py`, 25 Turkish test cases)

- `futo-tr-lm-v1-public.gguf` (61.5 MB, GGUF v2): **21/25 (84.0%) Top-1**
- `futo-tr-lm-v1-personal.gguf` (61.5 MB, GGUF v2, WhatsApp Stage 4c): **21/25 (84.0%) Top-1** (`slm→selam`, `mrb→Merhaba`, `tmm→Tamam` learned cleanly)

## 3. Side-loading into FUTO Keyboard

- **Voice Input:** *FUTO Keyboard Settings → Languages & Models → Voice Input → Import from file* → select `ggml-whisper-small-tr-v2-acft-q8_0.bin` → assign to `tr`.
- **Transformer LM:** *FUTO Keyboard Settings → Languages & Models → Add Model* → select `.gguf` → assign to `tr` → *Text Prediction* → enable **Transformer LM**.
