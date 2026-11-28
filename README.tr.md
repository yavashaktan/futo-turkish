[🇬🇧 English](README.md) | **🇹🇷 Türkçe**

# futo-turkish

**FUTO Keyboard** ve **FUTO Voice Input** için cihaz içi (on-device) Türkçe yapay zekâ modelleri, AOSP ikili sözlük ve tekrarlanabilir eğitim/paketleme araçları.

* **Hazır Modeller (Hugging Face):** https://huggingface.co/haktanyavas/futo-turkish
* **Hazır Modeller (GitHub Releases):** https://github.com/yavashaktan/futo-turkish/releases/tag/v1.0.0

---

## 1. Sesle Yazma / Dikte (`voice/`) — Türkçe Whisper + ACFT

FUTO Voice Input, hız için sesi sabit 30 saniye yerine dinamik kısa pencerelerle işler. Standart Whisper modelleri bu modda tekrar/halüsinasyon döngüsüne girer; bu nedenle **FUTO `whisper-acft`** (Audio Context Fine-Tuning) yöntemi kullanılmıştır.

* **`ggml-whisper-small-tr-v2-acft-q8_0.bin` (252 MB):**
  1. `openai/whisper-small` üzerinde Türkçe denetimli ASR fine-tuning (`google/fleurs` `tr_tr` + `ysdede/commonvoice_17_tr_fixed`, 1800 adım).
  2. Üzerine 6 epoch ACFT (dinamik ses bağlamı uyarlaması) ve `whisper.cpp` `q8_0` kuantizasyonu.

### FLEURS `tr_tr` Test Kıyaslaması (30 klip, `whisper-cli -ac` dinamik bağlam)

| Model | WER | Uncased WER | CER | Ortalama Süre |
|---|---|---|---|---|
| `v1` (`openai/whisper-small` + ACFT) | 22.20% | 20.40% | 5.00% | 1.501 s/klip |
| **`v2` (Türkçe ASR + ACFT)** | **19.13%** | **17.51%** | **4.43%** | 1.519 s/klip |

---

## 2. Türkçe Transformer LM (`transformer/`) — ~36M Llama (GGUF v2)

FUTO Keyboard'un dahili Transformer motoru varsayılan olarak yalnızca İngilizce destekler. Bu proje, FUTO'nun `llama.cpp` tabanlı `ModelManager` formatıyla birebir uyumlu Türkçe GGUF v2 modeli üretir.

* **Mimari:** `LlamaConfig` (`vocab_size=15008`, `hidden_size=512`, `intermediate_size=1024`, `num_hidden_layers=8`, `num_attention_heads=8`, `max_position_embeddings=2048`, `rms_norm_eps=1e-6`).
* **Tokenizer (`02_train_tokenizer_tr.py`):** `treat_whitespace_as_suffix=True` (inverted space) ile 15.008 vocab SentencePiece BPE; 300 yapılandırılmış kullanıcı tanımlı slot (`<XBU>`, `<XBC>`, `<XEC>`, `<XC0..4>`, ardışık `<CHAR_A>..<CHAR_Z>`, sık Türkçe kelimeler ve emojiler).
* **Eğitim Aşamaları:**
  1. `01_build_corpus_tr.py` — 500 MB dengeli Türkçe derlem (`opus-100` `en-tr`, `fineweb-2` `tur_Latn`, `wikimedia/wikipedia` `20231101.tr`).
  2. `03_pretrain_tr.py` — 15.000 adım temel dil modeli ön eğitimi (`seq_len=512`, `bf16`).
  3. `04_finetune_autocorrect_tr.py` — 3 aşamalı yazım düzeltme eğitimi (Türkçe noktalama/aksan geri kazanımı `c/g/i/o/s/u → ç/ğ/ı/ö/ş/ü`, QWERTY komşu tuş, harf kayması ve cümle içi düzeltme).
  4. `05_package_gguf_tr.py` — `Q6_K` output tensörü, `keyboardlm.*` metadata (`char_embed_mixing_v1`), `UINT8` gömülü SentencePiece ve GGUF v2 uyumluluğu.
* **Autocorrect Testi (25 Türkçe test vakası):** **21/25 (%84.0) Top-1**

---

## 3. Türkçe AOSP Sözlüğü (`dictionary/`)

FUTO'nun varsayılan Türkçe sözlüğü 2014 Wikipedia verisine dayanıyordu (`köy`, `iklimi`, `km` gibi yapay frekanslar ve **0 bigram**).

* **`futo-tr-dict-public.dict` (2.8 MB):** 500 MB modern Türkçe derlemden çıkarılan güncel kelime frekanslarıyla yeniden ağırlıklandırılmış **200.000 kelime** ve **415.250 bigram** içeren derlenmiş AOSP ikili sözlüğü.

---

## 4. Telefona Kurulum (FUTO Keyboard)

İlgili dosyaları Hugging Face veya GitHub Releases üzerinden telefonuna indirdikten sonra:

1. **Sesle Yazma (Dikte):** *Ayarlar → Diller ve Modeller → Ses Girişi → Dosyadan içe aktar* → `ggml-whisper-small-tr-v2-acft-q8_0.bin` seç → **Türkçe (`tr`)** diline ata.
2. **Transformer LM:** *Ayarlar → Diller ve Modeller → Model Ekle* → `futo-tr-lm-v1-public.gguf` seç → **Türkçe (`tr`)** diline ata → *Metin Tahmini* altından **Transformer LM**'i etkinleştir.
3. **Sözlük:** *Ayarlar → Diller ve Modeller → Türkçe → Sözlük* → `futo-tr-dict-public.dict` dosyasını içe aktar.
