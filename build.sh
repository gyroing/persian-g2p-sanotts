#!/usr/bin/env bash
set -euo pipefail

mkdir -p dbmo

python3 tools/build_dic_bin.py --in data/dic.json --homograph data/homograph_bundle.json --out dbmo/dic_fa.bin
python3 tools/build_homograph_bin.py --in data/homograph_bundle.json --out dbmo/homograph.bin
python3 tools/build_fa_rules_bin.py --in data/fa_rules.json --out dbmo/fa_rules.bin

TMP_DIR="${TMPDIR:-/tmp}"
cc -O3 -std=c99 -Wall -Wvla -Wextra -Wpedantic -Iinclude tools/train_pos.c -lm -o "$TMP_DIR/fa_train_pos"
"$TMP_DIR/fa_train_pos" --dic dbmo/dic_fa.bin --corpus data/fa_corpus.tsv --out dbmo/pos_model.bin
rm -f "$TMP_DIR/fa_train_pos"

# Preserve pre-trained FEZF v2 (512 KB, 533k CC0 sentences) unless missing or --retrain-ezafe is passed
if [ ! -f dbmo/ezafe_model.bin ] || [ "${1:-}" = "--retrain-ezafe" ]; then
  cc -O3 -std=c99 -Wall -Wvla -Wextra -Wpedantic -Iinclude tools/train_ezafe.c -lm -o "$TMP_DIR/fa_train_ezafe"
  "$TMP_DIR/fa_train_ezafe" --corpus data/fa_corpus.tsv --out dbmo/ezafe_model.bin
  rm -f "$TMP_DIR/fa_train_ezafe"
fi

python3 tools/build_en_dic_bin.py --in data/en_dic.json --homograph data/en_homograph_bundle.json --out dbmo/en_dic.bin
python3 tools/build_en_homograph_bin.py --in data/en_homograph_bundle.json --out dbmo/en_homograph.bin
python3 tools/build_en_rules_bin.py --in data/en_rules.json --out dbmo/en_rules.bin

cc -O3 -std=c99 -Wall -Wvla -Wextra -Wpedantic -Iinclude fa_tts.c -lm -o fa_tts
if [ -f fa_tts_hq.c ]; then
  cc -O3 -std=c99 -Wall -Wextra -Wpedantic -Iinclude fa_tts_hq.c src/snt_front_f32.c src/snt_piperlite.c -lm -o fa_tts_hq
fi
if [ -f extra/fa2ipa.c ]; then
  cc -O3 -std=c99 -Wall -Wvla -Wextra -Wpedantic -Iinclude extra/fa2ipa.c -lm -o extra/fa2ipa
fi
if [ -f extra/fa_lf_formant.c ]; then
  cc -O3 -std=c99 -Wall -Wvla -Wextra -Wpedantic extra/fa_lf_formant.c -lm -o extra/fa_lf_formant
fi
