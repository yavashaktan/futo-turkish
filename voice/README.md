# FUTO Voice Input — Turkish Whisper + ACFT Pipeline

## Pipeline Overview

1. **Base Model Selection (`benchmark_base.py`)**
   Compare `openai/whisper-small` and community Turkish fine-tunes on `google/fleurs` (`tr_tr`) to pick the strongest base checkpoint (WER, uncased WER, CER, punctuation quality).
2. **Audio Context Fine-Tuning (`futo-org/whisper-acft`)**
   Adapt the winning Turkish model to dynamic `audio_ctx` so short mobile voice clips (2–8s) do not trigger repetition loops.
3. **GGML Export & Quantization (`whisper.cpp`)**
   Convert to `whisper.cpp` GGML `.bin` and quantize to `q8_0` and `q5_0`.
4. **Dynamic Context Verification**
   Verify with `whisper-cli -ac <ctx>` on short Turkish audio clips before importing into FUTO Keyboard (`Settings -> Languages & Models -> Voice Input -> Import from file`).
