# PersianG2P & sanoTTS Nano

> **🇬🇧 English** | **[🇮🇷 فارسی (README.fa.md)](README.fa.md)**

**PersianG2P** is a standalone, zero-dependency, pure-C99 **Persian + English Grapheme-to-Phoneme (G2P)** engine — **100% independent of eSpeak-ng** — featuring automatic language-tagged streaming (`FA` / `EN` / `PUNCT`), context-aware homograph disambiguation for both languages, Persian ezafe detection, and compact memory-mappable binary lexicons.

Bundled alongside it is **sanoTTS Nano** (`fa_tts.c`), an ultra-lightweight **sub-1 MB (667.6 KB)** int8-quantized neural Text-to-Speech engine in pure C99 that synthesizes natural 22.05 kHz Persian (and code-switched English) speech with zero external libraries.

**License:** [CC BY 4.0](LICENSE) (Creative Commons Attribution 4.0 International)

---

## Highlights

- **Zero Dependencies (Pure C99 + `libm`)**: No eSpeak-ng, no ONNX Runtime, no PyTorch, no ICU, no Python at runtime. Compiles anywhere with a C99 compiler (`gcc`, `clang`, Termux, Android NDK, embedded Linux, Raspberry Pi, HaikuOS, WebAssembly).
- **True Bilingual G2P with Language Detection**: `fa_g2p_stream()` automatically separates Persian (`FA_LANG_FA`), English (`FA_LANG_EN`), and punctuation (`FA_LANG_PUNCT`) spans, outputting standard Persian IPA and standard US English IPA independently — ready for any TTS frontend or speech pipeline.
- **Context-Aware Homograph Disambiguation**:
  - **Persian (`FHOM v2`)**: 3-layer disambiguator (bigrams → 10 SOV syntactic rule families + multi-position explicit diacritic filtering + ezafe constraints → weighted sentence cue voting with local duplicate-homograph windowing and 4096-bit Bloom filter).
  - **English (`EHOM v2`)**: 3-layer disambiguator (idiomatic bigrams → directional left/right SVO syntactic rules + capitalization signal + clause/duplicate-homograph windowing → weighted semantic cue voting).
- **Sub-1 MB Neural TTS (`sanoTTS Nano`)**: Complete neural duration predictor + acoustic frontend + spectral vocoder in just **683,672 bytes (667.6 KB)** of int8 weights, with optional ARM NEON / dotprod SIMD acceleration.
- **Data-Driven Binary Architecture**: All dictionaries, homographs, clitics, symbols, and English CART LTS trees live in external `.bin` files built from human-editable JSON using pure Python stdlib tools (`tools/build_*.py`) plus a browser-based homograph editor (`tools/homograph_editor-v4.html`).

---

## What Is Inside This G2P? (Dataset & Engine Stats)

### Persian G2P ([`include/fa_g2p.h`](include/fa_g2p.h))

| Component | Source JSON | Runtime Binary | Size | Counts & Capabilities |
| :--- | :--- | :--- | ---: | :--- |
| **Persian Dictionary** | `data/dic.json` | `dbmo/dic_fa.bin` (`DFAB v2`) | 1.21 MB | **36,476** base entries + **3,020** disambiguating bigrams = **39,507** runtime keys (**428** `\|ez` + **213** `\|adj` ezafe-tagged entries) |
| **Persian Homographs** | `data/homograph_bundle.json` | `dbmo/homograph.bin` (`FHOM v2`) | 117.8 KB | **594** homograph entries, **754** normalized cue sets, **39** lexical rule tables, **10** SOV rule families |
| **Persian Rules & Morphology** | `data/g2p_rules.json` | `dbmo/g2p_rules.bin` (`FG2P v2`) | 45.2 KB | **734** attached clitic/affix rules (allomorphs for consonant / vowel-ɑ / vowel-u,i / silent-h + stress shift), **345** nominal clitics, **39** symbol mappings, **17** compound prefixes, **13** honorifics/abbreviations |

**Persian Text Normalization & Linguistic Features:**
- Numbers up to **999 trillion** (15 digits), fractions (`1/2`, `3/4`), decimals, percentages, currencies (`$`, `€`, `£`, `¥`, `﷼`), dates (`1403/09/15`), times (`14:30`, `08:05:12`), phone numbers (`021-88776655`, `0912-345-6789`, `+98-21-...`), version/IP chains (`v2.4.1`, `192.168.1.1`), sports scores (`3-1`) vs ranges (`14-15`), math operators (`+`, `-`, `*`, `^`, `<=`, `>=`, `!=`), temperatures (`-5°C`), Roman numerals (`فصل III`, `لویی XIV`).
- Arabic/Urdu character & presentation-form folding, ZWNJ & *vav-e-atf* (`و` → `o` vs `va`), explicit *kasra-ye ezafe* (`کتابِ من`, `خانهٔ بزرگ`), predicate-safe automatic adjective ezafe (`کتابِ بزرگ روی میز است` vs `این کتاب بزرگ است`), compound splitting, and a phonotactic OOV syllabifier fallback.

### English G2P ([`include/en_g2p.h`](include/en_g2p.h))

| Component | Source JSON | Runtime Binary | Size | Counts & Capabilities |
| :--- | :--- | :--- | ---: | :--- |
| **English Dictionary (Delta)** | `data/en_dic.json` | `dbmo/en_dic.bin` (`LDIC v1`) | 188.1 KB | **6,866** base entries (**26** A–Z letter names, **672** exact acronyms/brands/tech tokens like `C++`, `C#`, `F#`, `.NET`, `ChatGPT`, **6,168** lowercase delta/irregulars/contractions) + **197** bigrams (distilled from **51,853**-word `data/en_dic-full.json`) |
| **English Homographs** | `data/en_homograph_bundle.json` | `dbmo/en_homograph.bin` (`EHOM v2`) | 36.8 KB | **425** heteronyms, **92** cue sets, PoS tags + directional SVO rules + capitalization preference + clause/duplicate windowing |
| **English LTS Rules (CART)** | `data/en_rules.json` | `dbmo/en_rules.bin` (`ERUL v2`) | 120.7 KB | **26** letter-to-sound CART decision trees (**20,338** nodes, **176** phoneme symbols) + phonological inflection/derivation stemming (`-ing`, `-ed`, `-s/-es`, prefixes/suffixes, `'s` possessives, CamelCase splitting) |

**English Normalization Features:**
- Full English contractions (`I'm`, `you're`, `we've`, `they'll`, `don't`, `won't`, `can't`, `isn't`, `shouldn't`, ...), possessives (`Python's`, `John's`), cardinals/ordinals (`1st`, `2nd`, `3rd`), years & decades (`2026`, `1990s`), decimals, currencies (`$25.50`), percentages (`15%`), and alphanumeric tech tokens (`G2P`, `3D`, `MP3`, `H2O`, `C++`, `C#`, `F#`, `.NET`).

---

## sanoTTS Nano — Sub-1 MB Neural Speech Engine

[`fa_tts.c`](fa_tts.c) pairs **PersianG2P** with **sanoTTS Nano** (R7 int8), a fully self-contained neural TTS runtime written in ~1,200 lines of pure C99 with zero external dependencies:

| Model File | Size | Architecture |
| :--- | ---: | :--- |
| `dbmo/front_q8.bin` | **277.5 KB** (284,128 B) | int8 Duration Predictor (3 ResNet blocks, hidden=32, k=5) + Acoustic Frontend (3 token-level + 5 frame-level ResNet blocks, hidden=48, k=5 → 40-dim acoustic codes, 157-token vocab) |
| `dbmo/model_q8.bin` | **390.2 KB** (399,544 B) | int8 LRC / FSD Spectral Decoder (5 depthwise-separable ConvNeXt + FiLM blocks, dim=76, pw_hidden=304, FiLM rank=12, head rank=48 → 513-bin mag/phase → 1024-pt real-IFFT + ring OLA) |
| **Total Neural Model** | **667.6 KB** (683,672 B) | **< 0.67 MB total**, 22,050 Hz output, hop=256, chunked streaming synthesis, ARM NEON / dotprod accelerated |

Model-specific phoneme mapping (e.g., mapping English IPA to the 31-phoneme Persian Piper/sanoTTS acoustic inventory and `q → q1`) is kept strictly inside `fa_tts.c`, leaving `fa_g2p.h` and `en_g2p.h` 100% standard IPA and reusable with any other TTS backend (Piper, VITS, Matcha, Kokoro, formant synths, etc.).

---

## Quick Start & Compilation (Zero Dependencies)

Pre-built runtime `.bin` tables are already included in `dbmo/`, so you only need a standard C compiler (`cc`, `gcc`, or `clang`):

### 1. Compile `fa_tts` (G2P + sanoTTS Nano)

```bash
cc -O3 -std=c99 -Iinclude fa_tts.c -lm -o fa_tts
```

### 2. Compile Extra Standalone Tools (Optional)

```bash
# Pure IPA G2P CLI (outputs standard IPA or language-tagged stream)
cc -O3 -std=c99 -Iinclude extra/fa2ipa.c -lm -o extra/fa2ipa

# Pure-C99 LF-Klatt formant synthesizer (16 kHz, zero model files)
cc -O3 -std=c99 extra/fa_lf_formant.c -lm -o extra/fa_lf_formant
```

### 3. Rebuild All `.bin` Files from JSON + Compile Everything

Only requires Python 3 standard library (no `pip install`):

```bash
./build.sh
```

---

## Usage Examples

### Speak Persian & Mixed Persian-English Audio (`fa_tts`)

```bash
# Play directly with ALSA (aplay)
./fa_tts -m dbmo "سلام! این پروژه با Python و C++ ساخته شده است." | aplay -r 22050 -f S16_LE -c 1

# Play with PulseAudio / PipeWire (pacat)
./fa_tts -m dbmo "اعمال قانون جدید و اعمال نیک انسان." | pacat --rate=22050 --format=s16le --channels=1

# Save to WAV using ffmpeg
./fa_tts -m dbmo "قیمت این گوشی $999.99 و 25% تخفیف دارد." | \
  ffmpeg -f s16le -ar 22050 -ac 1 -i - out.wav

# Debug mode (shows normalized text, language-tagged FA/EN/P stream, IPA, and phoneme IDs)
./fa_tts -m dbmo --debug -o /dev/null "درباره Python و اعمال قانون جدید"
```

**`fa_tts` CLI options:**
- `-m <dir>`: directory containing `front_q8.bin`, `model_q8.bin`, and G2P `.bin` files (default: `.`)
- `-o <file>`: output raw PCM file (default: `stdout`)
- `-l <float>`: length scale / speaking speed (default: `1.0`, higher = slower)
- `-s <float>`: silence between sentences in seconds (default: `0.22`)
- `-g <float>`: output gain (default: `1.0`)
- `--f32`: output 32-bit float PCM instead of `s16le`
- `--debug`: print `NORM`, language-tagged `STREAM`, `IPA`, and token IDs to `stderr`

### Pure IPA & Language-Tagged G2P CLI (`extra/fa2ipa`)

```bash
# Standard IPA output
./extra/fa2ipa -m dbmo "او کار را خیلی کند انجام می‌دهد و ممکن است کار را کند."

# Language-tagged stream output ([FA:...] [EN:...] [P:...])
./extra/fa2ipa -m dbmo --stream "درباره Python و C++ و اعمال قانون"
# -> [FA:darbɑrˈeːje] [EN:ˈpaɪθɑn] [FA:o] [EN:si ˈpɫəs ˈpɫəs] [FA:o ʔeʔmˈɑl qɑnˈuːn]
```

### Using `fa_g2p.h` Directly in Your Own C/C++ Project

```c
#include <stdio.h>
#include "fa_g2p.h"

static void on_token(FaLangTag lang, const char *ipa, size_t len, void *user) {
    (void)user;
    const char *tag = (lang == FA_LANG_FA) ? "FA" : (lang == FA_LANG_EN ? "EN" : "P");
    printf("[%s:%.*s] ", tag, (int)len, ipa);
}

/* Load dbmo/*.bin into memory, then initialize: */
FaG2P g2p;
fa_g2p_init(&g2p, dic_buf, dic_sz, NULL, 0, homo_buf, homo_sz, rules_buf, rules_sz);
fa_g2p_init_en(&g2p, en_dic_buf, en_dic_sz, en_homo_buf, en_homo_sz, en_rules_buf, en_rules_sz);

/* Stream language-tagged standard IPA: */
fa_g2p_stream(&g2p, "درباره Python و اعمال قانون جدید.", on_token, NULL);
```

### Editing Homographs & Running Tests

- Open [`tools/homograph_editor-v4.html`](tools/homograph_editor-v4.html) in any browser to visually inspect and edit `data/homograph_bundle.json`, then run `./build.sh` to regenerate `dbmo/homograph.bin` and `dbmo/dic_fa.bin`.
- Run the 55-case Persian + Mixed + English + Homograph regression test suite:

```bash
python3 tests/run_tests.py
```

---

## Project Structure

```text
.
├── fa_tts.c                    # sanoTTS Nano int8 neural TTS + PersianG2P CLI
├── build.sh                    # Builds all 6 G2P .bin files + compiles C binaries
├── include/
│   ├── fa_g2p.h                # Standalone Persian G2P + FHOM v2 homograph + language-tagged stream
│   ├── en_g2p.h                # Standalone US English G2P + EHOM v2 homograph + CART LTS v2
│   ├── cp_id_table.h           # IPA codepoint -> sanoTTS/Piper phoneme ID table
│   ├── front_q8_meta.h         # Byte offsets for dbmo/front_q8.bin
│   └── fsd_q8_meta.h           # Byte offsets for dbmo/model_q8.bin
├── data/                       # Human-editable JSON source lexicons, homographs & rules
│   ├── dic.json                # 36,476 Persian words (+ |ez / |adj tags)
│   ├── homograph_bundle.json   # 594 Persian homographs, 754 cues, 3,020 bigrams
│   ├── g2p_rules.json          # 734 Persian clitics, numbers, symbols, normalization rules
│   ├── en_dic.json             # 6,866 English runtime delta entries (abb + exact + lower)
│   ├── en_dic-full.json        # 51,853-entry full English reference lexicon
│   ├── en_homograph_bundle.json# 425 English heteronyms, 92 cues, 197 bigrams
│   └── en_rules.json           # 26 English CART LTS trees (20,338 nodes)
├── dbmo/                       # Ready-to-use runtime binaries (< 2.5 MB total)
│   ├── front_q8.bin            # sanoTTS Nano duration + acoustic frontend (277.5 KB)
│   ├── model_q8.bin            # sanoTTS Nano spectral decoder/vocoder (390.2 KB)
│   ├── dic_fa.bin              # Compiled Persian dictionary + bigrams (DFAB v2)
│   ├── homograph.bin           # Compiled Persian homograph engine (FHOM v2)
│   ├── g2p_rules.bin           # Compiled Persian G2P rules (FG2P v2)
│   ├── en_dic.bin              # Compiled English dictionary + bigrams (LDIC v1)
│   ├── en_homograph.bin        # Compiled English homograph engine (EHOM v2)
│   └── en_rules.bin            # Compiled English CART LTS trees (ERUL v2)
├── tools/                      # Pure-Python stdlib binary builders + browser homograph editor
├── extra/
│   ├── fa2ipa.c                # Standalone text -> IPA / language-tagged stream CLI
│   └── fa_lf_formant.c         # Standalone C99 LF-Klatt formant synthesizer
├── tests/
│   └── run_tests.py            # Automated Persian/English/Homograph regression suite
└── LICENSE                     # CC BY 4.0
```
