#!/usr/bin/env python3
"""Automated regression suite for PersianG2P (FA + EN + Homographs + Language Detection)."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNNER_C = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fa_g2p.h"

static unsigned char *load_bin(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    unsigned char *b = (unsigned char *)malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) exit(1);
    fclose(f);
    *sz = (size_t)n;
    return b;
}

static void emit_cb(FaLangTag lang, const char *ipa, size_t len, void *user) {
    (void)user;
    const char *tag = (lang == FA_LANG_FA) ? "FA" : (lang == FA_LANG_EN ? "EN" : "P");
    printf("[%s:%.*s] ", tag, (int)len, ipa);
}

int main(int argc, char **argv) {
    size_t d_sz, h_sz, r_sz, ed_sz, eh_sz, er_sz;
    unsigned char *d  = load_bin("dbmo/dic_fa.bin", &d_sz);
    unsigned char *h  = load_bin("dbmo/homograph.bin", &h_sz);
    unsigned char *r  = load_bin("dbmo/g2p_rules.bin", &r_sz);
    unsigned char *ed = load_bin("dbmo/en_dic.bin", &ed_sz);
    unsigned char *eh = load_bin("dbmo/en_homograph.bin", &eh_sz);
    unsigned char *er = load_bin("dbmo/en_rules.bin", &er_sz);

    FaG2P g2p;
    if (fa_g2p_init(&g2p, d, d_sz, NULL, 0, h, h_sz, r, r_sz) != 0) return 1;
    if (fa_g2p_init_en(&g2p, ed, ed_sz, eh, eh_sz, er, er_sz) != 0) return 1;

    int mode_en = (argc > 1 && strcmp(argv[1], "--en") == 0);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        if (mode_en) {
            char *res = en_g2p_text_to_ipa(&g2p.en_g2p, line);
            printf("OUT: %s\n", res ? res : "");
            free(res);
        } else {
            printf("OUT: ");
            fa_g2p_stream(&g2p, line, emit_cb, NULL);
            printf("\n");
        }
    }
    return 0;
}
'''

FA_CASES = [
    ("اعمال قانون جدید و اعمال نیک انسان", ["ʔeʔmˈɑl", "ʔaʔmˈɑl"]),
    ("او کار را خیلی کند انجام می‌دهد و ممکن است کار را کند.", ["kˈond", "konˈad"]),
    ("او زمین را می‌کَند و چاله می‌کند.", ["mˈiːkanad", "tʃɑlˈeː mˈiːkanad"]),
    ("او آن را می‌کَند و او آن را می‌کُند.", ["mˈiːkanad", "mˈiːkonad"]),
    ("روی میز یک تکه فلز روی است و تو به کجا می‌روی؟", ["rˈuːje", "rˈuːj ˈast", "mˈiːraviː"]),
    ("در این بُعد زمانی، بعد از ظهر به بعد می‌آیم.", ["bˈoʔd", "bˈaʔd", "mˈiːʔɑjam"]),
    ("بیش از دو بعد دارد و بعد از آن رفت.", ["bˈoʔd", "bˈaʔd"]),
    ("او دیروز کتاب را خواند و فردا هم خواهد خواند.", ["xˈɑnd", "xɑhˈad xˈɑnd"]),
    ("او باید کتاب را بخواند و سپس برگرداند.", ["barɡardɑnˈad"]),
    ("یک تن برنج و صد گرم شکر و هوای گرم", ["tˈon", "ɡerˈam", "havˈɑje ɡˈarm"]),
    ("گلزار بازیگر سینما است.", ["ɡolzˈɑr"]),
    ("می‌کشد نفس عمیق و قاتل او را با تفنگ می‌کشد.", ["mˈiːkeʃad", "mˈiːkoʃad"]),
    ("دور خانه دوید و راه بسیار دور است.", ["dˈor xɑnˈeː", "dˈuːr ˈast"]),
    ("این پروژه با Python و C++ و C# و F# و .NET ساخته شده است.", ["[EN:ˈpaɪθɑn]", "[EN:si ˈpɫəs ˈpɫəs]", "[EN:si ˈʃɑɹp]", "[EN:ɛf ˈʃɑɹp]", "[EN:dɑt ˈnɛt]"]),
    ("درباره Python و رئیس Google", ["darbɑrˈeːje", "[EN:ˈpaɪθɑn]", "rˈaiːse", "[EN:ˈɡuɡəɫ]"]),
    ("من در Python یک project جدید دارم و بعداً در Go یک certificate گرفتم.", ["[EN:ˈpɹɑˌdʒɛkt]", "[EN:sɝˈtɪfɪkət]"]),
    ("دمای هوا -5°C است.", ["damˈɑje hˈavɑ mˈanfi pˈandʒ"]),
    ("1/2 و 3/4 کیلو و 10000000000000 ریال و 2 + 3 = 5", ["jˈek dovvˈom", "sˈeː tʃˈɑhɑrˌom", "dˈah terˈiljun", "dˈo beʔalɑvˈeː sˈeː"]),
    ("ایمیل من test@example.com است.", ["[EN:kɑm]"]),
    ("I have 3 cats and 25 dollars in 2026.", ["[EN:ˈθɹi]", "[EN:ˈtwɛnti]", "[EN:ˈdɑɫɝz]", "[EN:ˈtwɛnti] [EN:ˈtwɛnti] [EN:ˈsɪks]"]),
    ("نامه مورخ ۱۵ مهر و یک مورخ ایرانی و میل به غذا و میل باستانی", ["movarrˈax", "mˈehr", "movarrˈexe", "mˈejl", "mˈiːle"]),
    ("هلدینگ بزرگ", ["hˈoldinɡ"]),
]

EN_CASES = [
    ("I will record the song and play the record.", ["ɹəˈkɔɹd", "ˈɹɛkɝd"]),
    ("Please close the door, he is very close to me.", ["ˈpɫiz", "ˈkɫoʊz", "ˈkɫoʊs"]),
    ("I read the book yesterday and I will read it tomorrow.", ["aɪ ˈɹɛd", "wɪɫ ˈɹid"]),
    ("They live in London and watch the live stream.", ["ˈɫɪv", "ˈɫəndən", "ˈɫaɪv ˈstɹim"]),
    ("Do not tear the paper or shed a tear.", ["ˈtɛɹ", "ˈʃɛd", "ˈtɪɹ"]),
    ("The wind is strong so wind up the clock.", ["ˈwɪnd", "ˈwaɪnd ˈəp"]),
    ("Lead pipes contain lead, please lead the team.", ["ˈɫɛd", "ˈpɫiz ˈɫid"]),
    ("He gave a bow and shot an arrow with his bow.", ["ˈbaʊ", "ˈboʊ"]),
    ("She had a row with him in the front row.", ["ˈɹaʊ", "ˈfɹənt ˈɹoʊ"]),
    ("He caught a bass while playing bass guitar.", ["ˈbæs", "ˈbeɪs ɡɪˈtɑɹ"]),
    ("I use the tool for daily use.", ["aɪ ˈjuz", "ˈdeɪɫi ˈjus"]),
    ("He is absent today.", ["ˈæbsənt"]),
    ("She has a French accent.", ["ˈæksˌɛnt"]),
    ("I got my certificate today.", ["sɝˈtɪfɪkət"]),
    ("Write an essay about this complex topic.", ["ˈɛsˌeɪ", "ˈkɑmpɫɛks"]),
    ("He is closer than before.", ["ˈkɫoʊsɝ"]),
    ("I will resume my work after sending my resume.", ["wɪɫ ɹəˈzum", "maɪ ˈɹɛzəmeɪ"]),
    ("They object to the object on the table.", ["əbˈdʒɛkt", "ˈɑbdʒɛkt"]),
    ("The content of the box made him content.", ["ˈkɑntɛnt", "kənˈtɛnt"]),
    ("Wait a minute, that is a minute detail.", ["ˈmɪnət", "ˌmaɪˈnut dɪˈteɪɫ"]),
    ("He will desert the army in the desert.", ["dəˈzɝt", "ˈdɛzɝt"]),
    ("The bandage was wound around the wound.", ["ˈwɑz ˈwaʊnd", "ðə ˈwund"]),
    ("The dove dove into the water.", ["ðə ˈdʌv ˈdoʊv"]),
    ("I bought Polish shoe polish.", ["ˈpoʊɫəʃ ˈʃu ˈpɑɫɪʃ"]),
    ("Don't refuse to take out the refuse.", ["doʊnt ɹəˈfjuz", "ˈɹɛˌfjus"]),
    ("He is a learned scholar who learned fast.", ["ˈɫɝnəd", "ˈɫɝnd"]),
    ("My aged father is aged eighty.", ["ˈeɪdʒəd", "ˈeɪdʒd"]),
    ("She does see two does in the forest.", ["ˈdəz", "ˈdoʊz", "ˈfɔɹəst"]),
    ("The farmer will sow seeds for the sow.", ["ˈsoʊ", "ˈsaʊ"]),
    ("A sewer fell into the sewer.", ["ˈsuɝ", "ˈfɛɫ"]),
    ("I'm, you're, we've, they'll, don't, won't, can't, isn't, shouldn't, it's, Python's", ["aɪm", "jʊɹ", "wiv", "ðeɪɫ", "doʊnt", "woʊnt", "kænt", "ˈɪzənt", "ˈʃʊdənt", "ɪts", "ˈpaɪθɑnz"]),
    ("1990s, 3D, MP3, H2O, 2nd, 3rd, G2P, C++, C#, .NET", ["naɪnˈtin ˈnaɪntiz", "ˈθɹi di", "ɛm ˈpi ˈθɹi", "eɪtʃ ˈtu oʊ", "ˈsɛkənd", "ˈθɝd", "dʒi ˈtu pi", "si ˈpɫəs ˈpɫəs", "si ˈʃɑɹp", "dɑt ˈnɛt"]),
    ("would, could, should, please, stopped, fell, dollars, class, error", ["ˈwʊd", "ˈkʊd", "ˈʃʊd", "ˈpɫiz", "ˈstɑpt", "ˈfɛɫ", "ˈdɑɫɝz", "ˈkɫæs", "ˈɛɹɝ"]),
]


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "runner.c"
        exe = Path(td) / "runner"
        src.write_text(RUNNER_C, encoding="utf-8")
        subprocess.run(
            ["cc", "-O2", "-std=c99", "-Wall", "-Wextra", f"-I{ROOT / 'include'}", str(src), "-lm", "-o", str(exe)],
            check=True,
        )

        def run_suite(args, cases, label):
            inp = "\n".join(s for s, _ in cases) + "\n"
            out = subprocess.run([str(exe)] + args, cwd=ROOT, input=inp, text=True, capture_output=True, check=True).stdout
            lines = [l[5:] for l in out.splitlines() if l.startswith("OUT: ")]
            passed = 0
            for (text, expects), got in zip(cases, lines):
                missing = [e for e in expects if e not in got]
                if not missing:
                    passed += 1
                else:
                    print(f"FAIL [{label}]: {text}\n  missing: {missing}\n  got    : {got}")
            print(f"{label}: {passed}/{len(cases)} PASSED")
            return passed == len(cases)

        ok1 = run_suite([], FA_CASES, "PERSIAN+MIXED")
        ok2 = run_suite(["--en"], EN_CASES, "ENGLISH+HOMOGRAPHS")
        if not (ok1 and ok2):
            raise SystemExit(1)
        print("ALL REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
