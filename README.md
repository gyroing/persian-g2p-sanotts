# Persian G2P & sanoTTS

> **🇬🇧 English** | **[🇮🇷 فارسی (README.fa.md)](README.fa.md)**

**Persian G2P** is a standalone, zero-dependency, pure-C99 **Persian + English Grapheme-to-Phoneme (G2P)** engine — **100% independent of eSpeak-ng** — featuring automatic language-tagged streaming (`FA` / `EN` / `PUNCT`), an 8-class contextual Viterbi Persian POS tagger (`FPOS v1`), a high-accuracy 30-feature Persian Ezafe scorer (`FEZF v2`), context-aware homograph disambiguation for both languages, natural Jalali & Gregorian date reading, and compact memory-mappable binary tables.

Bundled alongside it are **two zero-dependency pure-C99 neural TTS engines** sharing the exact same G2P frontend and `dbmo/` directory:
1. **sanoTTS Nano (`fa_tts.c`)**: ultra-compact **sub-1 MB (667.6 KB)** `int8` neural TTS (22.05 kHz).
2. **sanoTTS PiperLite (`fa_tts_hq.c`)**: higher-fidelity **6.1 MB** `fp32` neural TTS (22.05 kHz, RTF ≈ 0.13 on CPU, ARM NEON / OpenMP friendly).

**License:** [CC BY 4.0](LICENSE) (Creative Commons Attribution 4.0 International)

---

## Architecture Overview

This standalone, zero-dependency, pure-C99 bilingual (Persian + English) G2P engine operates completely independently of eSpeak-ng, Python, or neural runtimes, emitting standard IPA streams with automatic token-level language tagging (`FA / EN / PUNCT`). Its Persian pipeline combines a binary lexicon and morphological/phonotactic rules with a **Lexicon-Constrained Viterbi Averaged Perceptron** POS tagger (`FPOS v1`), a 30-feature **Feature-Hashed Averaged Perceptron** Ezafe predictor (`FEZF v2`), and a **3-Layer Hybrid Homograph Disambiguator** (bigrams, SOV syntactic rules, and directional cue-voting with POS scoring), paired with a symmetric English engine using a compact delta dictionary, SVO homograph disambiguation (`EHOM v2`), and **CART decision trees** for OOV words. All tables and `int8` weights pack into under 3 MB of memory-mappable `.bin` files and integrate effortlessly either as header-only C99 (`fa_g2p.h` / `en_g2p.h`) for native TTS/ASR backends (sanoTTS, Piper, VITS, Matcha) or via the `fa2ipa` CLI from Python, Go, Rust, and Node.js at thousands of sentences per second on CPU.

---

## Highlights

- **Zero Dependencies (Pure C99 + `libm`)**: No eSpeak-ng, no ONNX Runtime, no PyTorch, no ICU, no Python at runtime. Compiles anywhere with a C99 compiler (`gcc`, `clang`, Termux, Android NDK, embedded Linux, Raspberry Pi, HaikuOS, WebAssembly).
- **True Bilingual G2P with Language Detection**: `fa_g2p_stream()` automatically separates Persian (`FA_LANG_FA`), English (`FA_LANG_EN`), and punctuation (`FA_LANG_PUNCT`) spans, outputting standard Persian IPA and standard US English IPA independently — ready for any external TTS/ASR engine.
- **Context-Aware POS Tagging, Ezafe Prediction & Homograph Disambiguation**:
  - **Persian Contextual POS Tagger (`FPOS v1`, 256.1 KB `int8`)**: Lexicon-constrained 8-class Viterbi Averaged Perceptron (**32,768** buckets) paired with a `DFAB v3` 1-byte POS bitmask and runtime OOV morphological analyzer (`NOUN`, `ADJ`, `VERB`, `PREP`, `DET`, `PRON`, `ADV`, `CONJ`).
  - **Persian Ezafe Scorer (`FEZF v2`, 512.0 KB `int8`)**: **524,288**-bucket, **30-feature** contextual hashed Averaged Perceptron (word/POS bigrams & trigrams, `prev_ez` chaining, suffixes, `FPOS v1` tags, plus multiword-homograph ezafe pass-through), trained on **533,639** leak-free CC0-1.0 sentences (670,374 clauses) + `data/fa_corpus.tsv` (`F1=95.28%` on CC0 dev; **`F1=90.86%` (`P=89.9% / R=91.8%`)** on strictly held-out `SentenceBench`, outperforming 596M-parameter neural models at **~3,500–4,500+ sent/s** on CPU).
  - **Persian Homographs (`FHOM v3`)**: 3-layer disambiguator (bigrams → 10 SOV syntactic rule families + explicit diacritic filtering + ezafe constraints → directional `prev`/`next` & 2× `strong` cue voting + `FPOS v1`/`DFAB v3` contextual POS scoring + 4096-bit Bloom filter).
  - **English Homographs (`EHOM v2`)**: 3-layer disambiguator (idiomatic bigrams → directional left/right SVO syntactic rules + capitalization signal + clause/duplicate-homograph windowing → weighted semantic cue voting).
- **Two Pure-C99 Neural Speech Engines (Nano 667 KB + PiperLite 6.1 MB)**: Pick sub-1 MB footprint (`fa_tts`) or higher vocal fidelity (`fa_tts_hq`) with identical CLI flags (`-m dbmo`).
- **Data-Driven Binary Architecture**: All dictionaries, homographs, rules, POS/Ezafe weights, and English CART LTS trees live in `dbmo/*.bin`, built from editable JSONs in `data/` using pure Python 3 stdlib scripts (`tools/`), plus a browser-based homograph editor (`tools/homograph_editor-v4.html`).

---

## What Is Inside This G2P? (Dataset & Engine Stats)

### Persian G2P ([`include/fa_g2p.h`](include/fa_g2p.h))

| Component | Source | Runtime Binary | Size | Counts & Capabilities |
| :--- | :--- | :--- | ---: | :--- |
| **Persian Dictionary** | `data/dic.json` | `dbmo/dic_fa.bin` (`DFAB v3`) | 1.42 MB | **40,490+** base entries (incl. conjugated & written colloquial verbs/clitics, world/contemporary political & historical figures, Greek philosophy, universities, press, scientific/AI terminology & Arabic `الله`/`الـ` constructs) + **3,277** disambiguating bigrams + auto-mirrored `می`/`نمی` forms = **44,671** runtime keys + **1-byte POS bitmask** per entry (**4,288** tagged verbs, **433** `\|ez`, **265** `\|adj`) |
| **Persian Homographs** | `data/homograph_bundle.json` | `dbmo/homograph.bin` (`FHOM v3`) | 387.1 KB | **748** homograph entries (**279** with directional `prev`/`next`/`strong` cues), **2,316** normalized cue sets, **40** lexical rule tables, **10** SOV rule families |
| **Persian Rules & Morphology** | `data/fa_rules.json` | `dbmo/fa_rules.bin` (`FG2P v2`) | 48.5 KB | **734** attached clitic/affix rules (consonant / vowel-ɑ / vowel-u,i / silent-h allomorphs + stress shift), **345** nominal clitics, **39** symbol mappings, **22** compound prefixes, **130** rule KV tables (incl. Jalali & Gregorian months, Arabic `الـ`/`الله`, Latin letter-digit codes, plural & ezafe guards) |
| **Persian POS Tagger** | `tools/train_pos.c` + `dbmo/dic_fa.bin` + `data/fa_corpus.tsv` | `dbmo/pos_model.bin` (`FPOS v1`) | 256.1 KB | **8-class** lexicon-constrained Viterbi `int8` Averaged Perceptron (**32,768** hashed buckets + `8×8` transition matrix + runtime OOV morphology; `99.07%` dev / `95.22%` real-dev / `100.00%` held-out; trains in ~0.5s in C99) |
| **Persian Ezafe Scorer** | `tools/train_ezafe.c` + CC0 `HomoRich` (533k leak-free) + `data/fa_corpus.tsv` | `dbmo/ezafe_model.bin` (`FEZF v2`) | 512.0 KB | **524,288**-bucket, **30-feature** `int8` hashed Averaged Perceptron powered by `FPOS v1` (`F1=95.28%` CC0 dev; **`Ezafe F1=90.86%`** & **`Homograph 80.19%/83.96%`** on strictly held-out `SentenceBench` at **~3,500–4,500+ sent/s** on CPU) |

### Benchmark Comparison (`SentenceBench`, 400 Sentences, 0.00% Data Leakage)

Evaluated strictly held-out on `SentenceBench` (all 402 overlapping sentences excluded before training `FEZF v2` on CC0-1.0 `HomoRich`), compared against published neural & rule-based Persian G2P models:

| Model | Engine / Size | PER (no `ʔ`) | Homograph Acc (212) | Ezafe P / R / **F1** | Speed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `eSpeak NG` | Rule-based (C) | 6.92% | 43.87% | — | ~59 sent/s (CPU) |
| `HomoFast eSpeak` | Hybrid (Python) | 6.33% | 74.53% | — | ~119 sent/s (CPU) |
| `Homo-T5` (220M) | T5 Transformer | 4.12% | 76.32% | — | 2.4 sent/s |
| `Homo-GE2PE` (8.26M, *403 leaked*) | ByT5 (~33 MB) | 3.21–3.98% | 70.28–76.89% | 84.2% / 89.5% / **86.76%** | 43.7 sent/s (A100) |
| `mehdi-hf/persian-g2p-tiny` (8.26M) | Transformer (16 MB) | 3.20% | 69.81% | 80.0% / 95.5% / **87.07%** | 49.5 sent/s (A100) |
| `mehdi-hf/persian-g2p-0.6b` (596M) | Qwen3 (1.2 GB) | **3.18%** | 72.17% | 83.1% / 95.5% / **88.89%** | 26.5 sent/s (A100) |
| **Persian G2P (`FEZF v2`, ours)** | **Pure C99 (2.5 MB)** | 4.45% (3.65%) | **🏆 80.19% / 83.96%*** | **89.9% / 91.8% / 🏆 90.86%** | **🏆 ~3,500–4,500+ sent/s (CPU)** |

*\*Homograph accuracy: `80.19%` (170/212) exact strict match / `83.96%` (178/212) including comma-separated pronunciation variants in `SentenceBench`. Explicit user kasra override (`ـِ` / `ـٔ`): `10/10` (`100%`).*

**Persian Text Normalization & Linguistic Features:**
- Numbers up to **999 trillion** (15 digits), fractions (`1/2`, `3/4`), decimals, percentages, currencies (`$`, `€`, `£`, `¥`, `﷼`), **natural Jalali & Gregorian dates** (`1404/05/12` & `12/05/1404` → *«دوازدهمِ مردادِ هزار و چهارصد و چهار»*; `2026-12-25` & `12/25/2026` → *«بیست و پنجمِ دسامبرِ دو هزار و بیست و شش»*), times (`14:30`, `08:05:12`), phone numbers (`021-88776655`, `0912-345-6789`, `+98-21-...`), version/IP chains (`v2.4.1`, `192.168.1.1`), sports scores (`3-1`) vs ranges (`14-15`), math operators (`+`, `-`, `*`, `^`, `<=`, `>=`, `!=`), temperatures (`-5°C`), Roman numerals (`فصل III`, `لویی XIV`).
- Arabic/Urdu folding, ZWNJ & *vav-e-atf* (`و` → `o` vs `va`), explicit *kasra-ye ezafe* (`کتابِ من`, `خانهٔ بزرگ`), contextual `FPOS v1` + `FEZF v2` ezafe prediction, compound splitting, and a phonotactic OOV syllabifier fallback.

### English G2P ([`include/en_g2p.h`](include/en_g2p.h))

| Component | Source | Runtime Binary | Size | Counts & Capabilities |
| :--- | :--- | :--- | ---: | :--- |
| **English Dictionary (Delta)** | `data/en_dic.json` | `dbmo/en_dic.bin` (`LDIC v1`) | 188.5 KB | **6,884** base entries (**26** A–Z letter names, **672** exact acronyms/brands/tech tokens like `C++`, `C#`, `F#`, `.NET`, `ChatGPT`, **6,186** lowercase delta/irregulars/contractions) + **197** bigrams (distilled from a 51,854-word lexicon) |
| **English Homographs** | `data/en_homograph_bundle.json` | `dbmo/en_homograph.bin` (`EHOM v2`) | 36.8 KB | **425** heteronyms, **92** cue sets, PoS tags + directional SVO rules + capitalization preference + clause/duplicate windowing |
| **English LTS Rules (CART)** | `data/en_rules.json` | `dbmo/en_rules.bin` (`ERUL v2`) | 120.7 KB | **26** letter-to-sound CART decision trees (**20,338** nodes, **176** phoneme symbols) + phonological inflection/derivation stemming (`-ing`, `-ed`, `-s/-es`, prefixes/suffixes, `'s` possessives, CamelCase splitting) |

---

## Neural Speech Engines (Nano vs PiperLite)

Both engines are pure C99 + `libm`, run at **22,050 Hz** (`s16le` default, `--f32` optional), and share the exact same G2P binaries in `dbmo/`:

| Engine | Binary | Model Files | Model Size | Highlights |
| :--- | :--- | :--- | ---: | :--- |
| **sanoTTS Nano** (`fa_tts.c`) | `./fa_tts` | `dbmo/nano/front_q8.bin` (277.5 KB) + `dbmo/nano/model_q8.bin` (390.2 KB) | **667.6 KB** (`int8`) | Sub-1 MB total neural TTS; ultra-tiny footprint for mobile/embedded; ARM NEON / dotprod accelerated |
| **sanoTTS PiperLite** (`fa_tts_hq.c`) | `./fa_tts_hq` | `dbmo/piperlite/front/` (3.2 MB) + `dbmo/piperlite/decoder/` (2.8 MB) | **6.1 MB** (`fp32`) | Higher vocal clarity & naturalness; mmap zero-copy loading; line/paragraph streaming (`RTF ≈ 0.13` on CPU) |

Model-specific phoneme adaptation (mapping English IPA to the 31-phoneme Persian Piper/sanoTTS inventory and `q → q1`) lives strictly inside `fa_tts.c` and `fa_tts_hq.c`, keeping `include/fa_g2p.h` and `include/en_g2p.h` 100% standard IPA.

---

## Quick Start & Unified Build (Zero Dependencies)

Pre-built runtime `.bin` files are already included in `dbmo/`.

### Option A — Build Everything with One Command (`./build.sh`)

Rebuilds all 8 G2P/POS/Ezafe `.bin` files (Python 3 stdlib only, no `pip`) and compiles **both** TTS engines (`fa_tts` + `fa_tts_hq`) plus the standalone tools (`extra/fa2ipa`, `extra/fa_lf_formant`):

```bash
./build.sh
```

### Option B — Compile Only What You Need (Pure C99, No Python Needed)

```bash
# 1) sanoTTS Nano (sub-1 MB int8 neural TTS + G2P)
cc -O3 -std=c99 -Iinclude fa_tts.c -lm -o fa_tts

# 2) sanoTTS PiperLite (6.1 MB high-quality fp32 neural TTS + G2P)
cc -O3 -std=c99 -Iinclude fa_tts_hq.c src/snt_front_f32.c src/snt_piperlite.c -lm -o fa_tts_hq

# 3) Standalone pure-IPA / POS / language-tagged G2P CLI
cc -O3 -std=c99 -Iinclude extra/fa2ipa.c -lm -o extra/fa2ipa

# 4) Standalone C99 LF-Klatt formant synthesizer (optional, zero model files)
cc -O3 -std=c99 extra/fa_lf_formant.c -lm -o extra/fa_lf_formant
```

---

## Running Both TTS Engines

### 1. Run sanoTTS Nano (`fa_tts` — Sub-1 MB)

```bash
# Play directly with ALSA (aplay)
./fa_tts -m dbmo "سلام! تاریخ 1404/05/12 است و این پروژه با Python ساخته شده است." | \
  aplay -r 22050 -f S16_LE -c 1

# Play with PulseAudio / PipeWire (pacat)
./fa_tts -m dbmo "اعمال قانون جدید و اعمال نیک انسان." | \
  pacat --rate=22050 --format=s16le --channels=1

# Save directly to WAV via ffmpeg
./fa_tts -m dbmo "قیمت این گوشی $999.99 و 25% تخفیف دارد." | \
  ffmpeg -f s16le -ar 22050 -ac 1 -i - out_nano.wav

# Debug mode (NORM, language-tagged STREAM, IPA, phoneme IDs)
./fa_tts -m dbmo --debug -o /dev/null "تاریخ 1404/05/12 درباره Python"
```

### 2. Run sanoTTS PiperLite (`fa_tts_hq` — High Quality)

Uses the exact same `-m dbmo` flag (automatically finds G2P `.bin` files in `dbmo/` and PiperLite weights in `dbmo/piperlite/{front,decoder}`):

```bash
# Play directly with ALSA (aplay)
./fa_tts_hq -m dbmo "سلام! تاریخ 1404/05/12 است و این پروژه با Python ساخته شده است." | \
  aplay -r 22050 -f S16_LE -c 1

# Play with PulseAudio / PipeWire (pacat)
./fa_tts_hq -m dbmo "دونالد ترامپ اظهار داشت و دولت برنامه جدیدی ارائه داد." | \
  pacat --rate=22050 --format=s16le --channels=1

# Save to WAV via ffmpeg (with speed -l and gain -g)
./fa_tts_hq -m dbmo -l 1.05 -g 0.95 "در بحران انرژی محرومیت افزایش نیابد." | \
  ffmpeg -f s16le -ar 22050 -ac 1 -i - out_hq.wav

# Stream multi-line / multi-paragraph text from stdin
cat article.txt | ./fa_tts_hq -m dbmo --sentence-silence 0.25 --paragraph-silence 0.55 | \
  aplay -r 22050 -f S16_LE -c 1

# Write raw PCM file directly (-o) or output float32 (--f32)
./fa_tts_hq -m dbmo --f32 "پره پنکه شکست و کله ایران خبر دارد." -o out_hq.f32
```

**Common CLI flags (`fa_tts` & `fa_tts_hq`):**
- `-m <dir>`: base directory for G2P `.bin` files and TTS weights (default: `.`)
- `-d`, `-H`, `-r`, `-P`, `-Z`, `-L`, `-E`, `-R`: override individual `.bin` paths (`dic_fa`, `homograph`, `fa_rules`, `pos_model`, `ezafe_model`, `en_dic`, `en_homograph`, `en_rules`)
- `--front <dir>` / `--decoder <dir>` (`fa_tts_hq` only): override PiperLite weight directories
- `-o <file>`: write raw PCM to file instead of `stdout`
- `-l <float>`: length scale / speaking rate (default: `1.0`, higher = slower)
- `-s <float>`: sentence pause in seconds (default: `0.22`)
- `-g <float>`: output gain (default: `1.0`)
- `--f32`: output 32-bit float PCM instead of `s16le`
- `--debug`: print `NORM`, language-tagged `STREAM`, `IPA`, and phoneme IDs to `stderr`

---

## Standalone G2P Integration Guide (Use PersianG2P in Any Other Engine)

If you want to use **only the Persian + English G2P** inside your own TTS (Piper, VITS, Matcha, Kokoro, XTTS, formant synths), ASR, or NLP project **without** either sanoTTS neural model:

### 1. Minimal Files You Need to Copy

| Purpose | Headers (`include/`) | Binary Tables (`dbmo/`) | Total Size |
| :--- | :--- | :--- | ---: |
| **Persian Only (Minimal)** | `fa_g2p.h`, `en_g2p.h` | `dic_fa.bin`, `homograph.bin`, `fa_rules.bin` | ~1.88 MB |
| **Persian + Contextual POS & Ezafe** | `fa_g2p.h`, `en_g2p.h` | + `pos_model.bin`, `ezafe_model.bin` | ~2.65 MB |
| **Full Persian + English Bilingual** | `fa_g2p.h`, `en_g2p.h` | + `en_dic.bin`, `en_homograph.bin`, `en_rules.bin` | ~3.00 MB |
| **English Only** | `en_g2p.h` | `en_dic.bin`, `en_homograph.bin`, `en_rules.bin` | ~346 KB |

> Neither `dbmo/nano/`, `dbmo/piperlite/`, `fa_tts*.c`, nor `src/snt_*.c` is required for standalone G2P. You can delete them completely in G2P-only deployments; all top-level `dbmo/*.bin` files are strictly G2P tables.

### 1b. G2P-Only Build (Without TTS Engines)

- **Compile only the G2P CLI** (using the pre-built `dbmo/*.bin` files):
  ```bash
  cc -O3 -std=c99 -Iinclude extra/fa2ipa.c -lm -o fa2ipa
  ```
- **Rebuild only G2P `.bin` tables + `fa2ipa` after editing `data/*.json`** (or simply remove the `fa_tts` / `fa_tts_hq` / `fa_lf_formant` compile lines at the bottom of `build.sh`):
  ```bash
  python3 tools/build_dic_bin.py --in data/dic.json --homograph data/homograph_bundle.json --out dbmo/dic_fa.bin
  python3 tools/build_homograph_bin.py --in data/homograph_bundle.json --out dbmo/homograph.bin
  python3 tools/build_fa_rules_bin.py --in data/fa_rules.json --out dbmo/fa_rules.bin
  cc -O3 -std=c99 -Iinclude tools/train_pos.c -lm -o /tmp/fa_train_pos && \
    /tmp/fa_train_pos --dic dbmo/dic_fa.bin --corpus data/fa_corpus.tsv --out dbmo/pos_model.bin && rm -f /tmp/fa_train_pos
  python3 tools/build_en_dic_bin.py --in data/en_dic.json --homograph data/en_homograph_bundle.json --out dbmo/en_dic.bin
  python3 tools/build_en_homograph_bin.py --in data/en_homograph_bundle.json --out dbmo/en_homograph.bin
  python3 tools/build_en_rules_bin.py --in data/en_rules.json --out dbmo/en_rules.bin
  cc -O3 -std=c99 -Iinclude extra/fa2ipa.c -lm -o fa2ipa
  ```
  *(Pass `--retrain-ezafe` to `build.sh` or run `tools/train_ezafe.c` only if you want to retrain `dbmo/ezafe_model.bin` from scratch.)*

### 2. Minimal C99 Embedding Example (`my_g2p_app.c`)

```c
#include <stdio.h>
#include <stdlib.h>
#include "fa_g2p.h"

static uint8_t *read_bin(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    uint8_t *b = (uint8_t *)malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    *sz = (size_t)n;
    return b;
}

static void on_token(FaLangTag lang, const char *ipa, size_t len, void *user) {
    (void)user;
    const char *tag = (lang == FA_LANG_FA) ? "FA" : (lang == FA_LANG_EN ? "EN" : "P");
    printf("[%s:%.*s] ", tag, (int)len, ipa);
}

int main(void) {
    size_t d_sz, h_sz, r_sz, p_sz, z_sz, ed_sz, eh_sz, er_sz;
    uint8_t *d  = read_bin("dbmo/dic_fa.bin",       &d_sz);
    uint8_t *h  = read_bin("dbmo/homograph.bin",    &h_sz);
    uint8_t *r  = read_bin("dbmo/fa_rules.bin",     &r_sz);
    uint8_t *p  = read_bin("dbmo/pos_model.bin",    &p_sz);  /* optional */
    uint8_t *z  = read_bin("dbmo/ezafe_model.bin",  &z_sz);  /* optional */
    uint8_t *ed = read_bin("dbmo/en_dic.bin",       &ed_sz); /* optional */
    uint8_t *eh = read_bin("dbmo/en_homograph.bin", &eh_sz); /* optional */
    uint8_t *er = read_bin("dbmo/en_rules.bin",     &er_sz); /* optional */

    FaG2P g2p;
    fa_g2p_init(&g2p, d, d_sz, NULL, 0, h, h_sz, r, r_sz);
    if (p) fa_g2p_init_pos(&g2p, p, p_sz);
    if (z) fa_g2p_init_ezafe(&g2p, z, z_sz);
    if (ed || eh || er) fa_g2p_init_en(&g2p, ed, ed_sz, eh, eh_sz, er, er_sz);

    /* 1) Language-tagged standard IPA stream (ideal for bilingual TTS routing) */
    fa_g2p_stream(&g2p, "تاریخ 1404/05/12 درباره Python و C++.", on_token, NULL);
    printf("\n");

    /* 2) Single concatenated standard IPA string */
    char *ipa = fa_g2p_text_to_ipa(&g2p, "دونالد ترامپ اظهار داشت.");
    printf("IPA: %s\n", ipa);
    free(ipa);

    /* 3) Pure English-only IPA (directly via EnG2P) */
    char *en = en_g2p_text_to_ipa(&g2p.en_g2p, "I will record the record.");
    printf("EN : %s\n", en);
    free(en);

    free(d); free(h); free(r); free(p); free(z); free(ed); free(eh); free(er);
    return 0;
}
```

Compile with zero external dependencies:

```bash
cc -O3 -std=c99 -Iinclude my_g2p_app.c -lm -o my_g2p_app && ./my_g2p_app
```

### 3. Output Modes & Using PersianG2P from Python / Node.js / Go / Rust (`extra/fa2ipa`)

```bash
# 1) Plain standard IPA (stdout or -o file, or read from stdin)
./extra/fa2ipa -m dbmo "او کار را خیلی کند انجام می‌دهد و ممکن است کار را کند."
echo "رادیو و تلویزیون و کتاب و دفتر." | ./extra/fa2ipa -m dbmo -o out.ipa

# 2) Language-tagged stream ([FA:...] [EN:...] [P:...]) for bilingual TTS/ASR routing
./extra/fa2ipa -m dbmo --stream "تاریخ 1404/05/12 درباره Python و C++"

# 3) Contextual Viterbi POS tags (--pos) + IPA stream, or normalized text (--debug)
./extra/fa2ipa -m dbmo --pos --stream "شکست تیم ما تلخ بود و پره پنکه شکست."
# POS: شکست/NOUN تیم/NOUN ما/PRON تلخ/ADJ بود/VERB و/CONJ پره/NOUN پنکه/NOUN شکست/VERB ./PUNCT
# [FA:ʃˈekaste tˈime mˈɑ tˈalx bˈuːd va parrˈeːje pˈankeː ʃˈekast] [P:.]
```

**Available Output Formats:**
- **Plain IPA (`fa_g2p_text_to_ipa` / default `fa2ipa`)**: single UTF-8 string of standard IPA phonemes + punctuation — drop-in for single-inventory TTS or evaluation scripts.
- **Language-Tagged Stream (`fa_g2p_stream` / `fa2ipa --stream`)**: emits each span with `FA_LANG_FA` (`[FA:...]`), `FA_LANG_EN` (`[EN:...]`), or `FA_LANG_PUNCT` (`[P:...]`) so your backend can map Persian and English IPA to different phoneme IDs or acoustic voices.
- **Selective Table Loading**: omit `pos_model.bin`, `ezafe_model.bin`, or `en_*.bin` if you want a smaller footprint (pass `NULL, 0` in C or override individual paths with `-d/-H/-r/-P/-Z/-L/-E/-R` in `fa2ipa`).

> **Tip for non-sanoTTS models (e.g., Piper, VITS, Matcha, Kokoro):** `fa_g2p_stream()` always emits **pure standard IPA** for both `FA_LANG_FA` and `FA_LANG_EN` without any model-specific phoneme hacks. In your `on_token()` callback, map `FA_LANG_FA` and `FA_LANG_EN` spans to your target acoustic model's symbol table (see `fa_tts_map_en_ipa_to_fa()` and `q -> q1` in `fa_tts.c` for a reference adapter).

---

## Editing Homographs & Running Tests

- Open [`tools/homograph_editor-v4.html`](tools/homograph_editor-v4.html) in any browser to visually inspect and edit `data/homograph_bundle.json`, then run `./build.sh`.
- Run the **227-case** automated regression suite (Persian, Conjugated Verbs, Colloquial Persian, Dates, Ezafe, `و` `va`/`o`, Contemporary Political Figures, Anti-FP News, Viterbi POS, Mixed Code-Switching, English & Homographs):

```bash
python3 tests/run_tests.py
```

---

## Project Structure

```text
.
├── fa_tts.c                    # sanoTTS Nano (667 KB int8) + PersianG2P CLI
├── fa_tts_hq.c                 # sanoTTS PiperLite (6.1 MB fp32) + PersianG2P CLI
├── build.sh                    # Builds all 8 G2P .bin files + compiles fa_tts, fa_tts_hq & extra/*
├── include/
│   ├── fa_g2p.h                # Standalone Persian G2P + FHOM v3 + FPOS v1 + FEZF v2 + stream API
│   ├── en_g2p.h                # Standalone US English G2P + EHOM v2 + CART LTS v2
│   ├── cp_id_table.h           # IPA codepoint -> sanoTTS/Piper phoneme ID table
│   ├── front_q8_meta.h         # Byte offsets for Nano dbmo/nano/front_q8.bin
│   ├── fsd_q8_meta.h           # Byte offsets for Nano dbmo/nano/model_q8.bin
│   ├── snt_front_f32.h         # sanoTTS PiperLite duration + acoustic frontend header
│   └── snt_piperlite.h         # sanoTTS PiperLite waveform decoder header
├── src/
│   ├── snt_front_f32.c         # sanoTTS PiperLite frontend runtime (pure C99 + NEON/OpenMP)
│   └── snt_piperlite.c         # sanoTTS PiperLite decoder runtime (pure C99 + NEON/OpenMP)
├── data/                       # Human-editable JSON/TSV source lexicons, corpus, homographs & rules
│   ├── dic.json                # 39,276 Persian words (formal + conjugated verbs + colloquial + |ez/|adj)
│   ├── fa_corpus.tsv           # Annotated real Persian POS + Ezafe corpus (1,081 sentences, CC BY 4.0)
│   ├── homograph_bundle.json   # 746 Persian homographs, 2,292 cues (276 directional), 3,252 bigrams
│   ├── fa_rules.json           # 734 Persian clitics, numbers, dates, symbols, normalization rules
│   ├── en_dic.json             # 6,884 English runtime delta entries (abb + exact + lower)
│   ├── en_homograph_bundle.json# 425 English heteronyms, 92 cues, 197 bigrams
│   └── en_rules.json           # 26 English CART LTS trees (20,338 nodes)
├── dbmo/                       # Shared runtime G2P binaries (~2.85 MB) + both TTS neural models
│   ├── dic_fa.bin              # Persian dictionary + bigrams + 1B POS (DFAB v3, 1.37 MB)
│   ├── homograph.bin           # Persian homograph engine (FHOM v3, 379.0 KB)
│   ├── fa_rules.bin            # Persian G2P rules & dates (FG2P v2, 48.5 KB)
│   ├── pos_model.bin           # Contextual 8-class Viterbi Persian POS tagger (FPOS v1, 256.1 KB)
│   ├── ezafe_model.bin         # Contextual 30-feature Persian Ezafe scorer (FEZF v2, 512.0 KB)
│   ├── en_dic.bin              # English dictionary + bigrams (LDIC v1, 188.5 KB)
│   ├── en_homograph.bin        # English homograph engine (EHOM v2, 36.8 KB)
│   ├── en_rules.bin            # English CART LTS trees (ERUL v2, 120.7 KB)
│   ├── nano/                   # sanoTTS Nano sub-1 MB int8 model (667.6 KB)
│   │   ├── front_q8.bin        # duration + acoustic frontend (277.5 KB)
│   │   └── model_q8.bin        # spectral decoder/vocoder (390.2 KB)
│   └── piperlite/              # sanoTTS PiperLite high-quality fp32 model (6.1 MB)
│       ├── front/              # meta.bin + front_weights_f32.bin (3.2 MB)
│       └── decoder/            # meta.bin + weights_f32.bin (2.8 MB)
├── tools/                      # Pure-Python JSON->.bin packers, pure-C99 POS/Ezafe trainers & HTML editor
│   ├── train_pos.c             # Pure-C99 FPOS v1 Viterbi POS trainer (~0.5s)
│   └── train_ezafe.c           # Pure-C99 FEZF v2 30-feature Ezafe trainer
├── extra/
│   ├── fa2ipa.c                # Standalone text -> IPA / POS / language-tagged stream CLI
│   └── fa_lf_formant.c         # Standalone C99 LF-Klatt formant synthesizer
├── tests/
│   └── run_tests.py            # Automated 227-case Persian/Homograph/POS/Ezafe/Date/English regression suite
└── LICENSE                     # CC BY 4.0
```
