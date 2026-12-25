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
    size_t d_sz, h_sz, r_sz, pos_sz, ez_sz, ed_sz, eh_sz, er_sz;
    unsigned char *d   = load_bin("dbmo/dic_fa.bin", &d_sz);
    unsigned char *h   = load_bin("dbmo/homograph.bin", &h_sz);
    unsigned char *r   = load_bin("dbmo/fa_rules.bin", &r_sz);
    unsigned char *pos = load_bin("dbmo/pos_model.bin", &pos_sz);
    unsigned char *ez  = load_bin("dbmo/ezafe_model.bin", &ez_sz);
    unsigned char *ed  = load_bin("dbmo/en_dic.bin", &ed_sz);
    unsigned char *eh  = load_bin("dbmo/en_homograph.bin", &eh_sz);
    unsigned char *er  = load_bin("dbmo/en_rules.bin", &er_sz);

    FaG2P g2p;
    if (fa_g2p_init(&g2p, d, d_sz, NULL, 0, h, h_sz, r, r_sz) != 0) return 1;
    if (fa_g2p_init_pos(&g2p, pos, pos_sz) != 0) return 1;
    if (fa_g2p_init_ezafe(&g2p, ez, ez_sz) != 0) return 1;
    if (fa_g2p_init_en(&g2p, ed, ed_sz, eh, eh_sz, er, er_sz) != 0) return 1;

    int mode_en  = (argc > 1 && strcmp(argv[1], "--en") == 0);
    int mode_pos = (argc > 1 && strcmp(argv[1], "--pos") == 0);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        if (mode_en) {
            char *res = en_g2p_text_to_ipa(&g2p.en_g2p, line);
            printf("OUT: %s\n", res ? res : "");
            free(res);
        } else if (mode_pos) {
            const char *toks[128];
            char bufs[128][64];
            size_t nt = 0;
            const char *q = line;
            while (*q && nt < 128) {
                while (*q == ' ') q++;
                if (!*q) break;
                const char *st = q;
                while (*q && *q != ' ') q++;
                size_t tl = (size_t)(q - st);
                if (tl >= sizeof(bufs[0])) tl = sizeof(bufs[0]) - 1;
                memcpy(bufs[nt], st, tl);
                bufs[nt][tl] = '\0';
                toks[nt] = bufs[nt];
                nt++;
            }
            uint8_t tags[128];
            fa_pos_tag_clause(&g2p.pos, &g2p.fa_dict, toks, nt, tags);
            printf("OUT:");
            for (size_t k = 0; k < nt; k++) printf(" %s/%s", bufs[k], fa_pos_tag_name(tags[k]));
            printf("\n");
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
    # --- New Ezafe (FEZF v1 + DFAB v3 POS) positive & negative precision tests ---
    ("در خانه دوست و با کمک دوستان و از طرف شرکت", ["xɑnˈeːje", "kˈomake", "tarˈafe"]),
    ("کتاب من و دوست تو و پدر او روی میز است.", ["kˈetɑbe mˈan", "dˈuːste tˈo", "pˈedare ˈuː"]),
    ("رنگ آسمان آبی است و درب خانه باز شد.", ["rˈanɡe ˈɑsemˌɑn", "dˈarbe xɑnˈeː"]),
    ("کتاب بزرگ قدیمی من روی میز است.", ["kˈetɑbe bozˈorɡe qadiːmˈiːje mˈan"]),
    ("این کتاب بزرگ است و هوا سرد شد.", ["kˈetɑb bozˈorɡ ˈast", "hˈavɑ sˈard ʃˈod"]),
    ("علی کتاب را خواند و کتاب علی را خواندم.", ["ˈali kˈetɑb rˈɑ", "kˈetɑbe ˈali rˈɑ"]),
    ("مردی بزرگ آمد و کتابم جدید است.", ["mˈardiː bozˈorɡ", "kˈetɑbam dʒˈadid"]),
    # --- New FHOM v3 directional prev/next/strong cue tests ---
    ("قبل از جلسه و در قبال این کار", ["qˈabl ˈaz", "dˈar qebˈɑle"]),
    ("صرف وقت و یک بحث علمی صرف", ["sˈarfe vˈaqt", "sˈerf"]),
    ("خلط مبحث نکن و خلط گلو دارد.", ["xˈalte mabhˈas", "xˈelte ɡˈalu"]),
    ("پره پنکه شکست و باغ پره از گل است.", ["parrˈeːje pˈankeː ʃˈekast", "pˈore ˈaz"]),
    ("عالم هستی و یک عالم دینی", ["ʔɑlˈame hastˈiː", "ʔɑlˈeme diːnˈiː"]),
    ("کله پاچه خوردیم و کله ایران خبر دارد.", ["kallˈeː pɑtʃˈeː", "kˈolle ˈiːrɑn"]),
    # --- Natural Persian (Jalali) & Gregorian Date reading tests (Day -> Month -> Year) ---
    ("تاریخ 1404/05/12 و 12/05/1404 است.", ["davɑzdˈahome mˈordɑde hˈezɑr o tʃɑhˈɑrsad o tʃˈɑhɑr"]),
    ("امروز ۱۴۰۴/۰۱/۰۱ و فردا ۱۴۰۴/۰۸/۳۰ است.", ["ˈavvale farvˈardine", "ˈɑbɑne"]),
    ("تاریخ 2026-12-25 و 25/12/2026 است.", ["bˈist o pˈandʒome dˈesɑmbre dˈo hˈezɑr o bˈist o ʃˈeʃ"]),
    # --- Contextual POS + Ezafe disambiguation (NOUN vs VERB) ---
    ("شکست تیم ما تلخ بود و پره پنکه شکست.", ["ʃˈekaste tˈime mˈɑ", "parrˈeːje pˈankeː ʃˈekast"]),
    ("ساخت این بنا طول کشید و او خانه را ساخت.", ["sˈɑxt ˈiːn", "rˈɑ sˈɑxt"]),
    # --- Real-world Persian news anti-false-positive ezafe tests ---
    ("دونالد ترامپ اظهار داشت و ترامپ راهبرد جدیدی اعلام کرد.", ["dˈonɑld tˈerɑmp ˈezhɑr dˈɑʃt", "tˈerɑmp rˈɑhborde dʒˈadidiː ʔeʔlˈɑm kˈard"]),
    ("مردم آسیب ببینند و از مردم خواسته شد که صبر کنند.", ["mˈardom ˈɑsib bˈebiːnand", "ˈaz mˈardom xˈɑsteː ʃˈod"]),
    ("از مردم خواسته که همکاری کنند.", ["ˈaz mˈardom xˈɑsteː kˈeː"]),
    ("در بحران انرژی محرومیت افزایش یافت.", ["dˈar bˈohrɑne enˈerʒi mahruːmijjˈat afzˈɑjeʃ jˈɑft"]),
    ("رئیس جمهور آمریکا اظهار داشت و دولت برنامه جدیدی ارائه داد.", ["ɑmrˈikɑ ˈezhɑr dˈɑʃt", "dˈolat barnˈɑmeːje dʒˈadidiː erˈɑeː dˈɑd"]),
    # --- Subjunctive / conjugated verbs & colloquial Persian ---
    ("نباید آسیب ببینند و باید در خانه بمانند و از خطر بگریزند.", ["bˈebiːnand", "bˈemɑnand", "bˈeɡoriːzand"]),
    ("آنها به خانه می‌رسند و در را می‌زنند و نمی‌بینند.", ["mˈiːresand", "mˈiːzanand", "nˈemiːbiːnand"]),
    ("من نمی‌دونم چرا یهو بارون شدیدی شروع شد و می‌خوام برم خونه.", ["nˈemiːduːnam", "jˈehoː", "mˈiːxɑm", "xˈuːneː"]),
    ("اگه هوا خوب باشه باهم می‌ریم پارک و بذار ببینم چی می‌گه.", ["ˈaɡeː", "bˈɑʃeː", "mˈiːriːm", "bezˈɑr", "bˈebiːnam", "mˈiːɡeː"]),
    ("بانک مرکزی نرخ بهره را اعلام کرد و وزیر خارجه ایران سخنرانی کرد.", ["bˈɑnke markazˈiː", "vˈazire xˈɑredʒeː"]),
    ("محمد رضایی مدیر شرکت شد و ایلان ماسک از فناوری جدید رونمایی کرد.", ["mohˈammad rˈezɑjiː mˈodire ʃerkˈat", "mˈɑsk"]),
    ("کارشناسان اقتصادی هشدار دادند و شرکت ملی نفت قرارداد جدیدی امضا کرد.", ["kɑrʃenɑsˈɑne ʔeqtesɑdˈiː hˈoʃdɑr"]),
    ("مهندسان ایرانی مدل جدیدی طراحی کردند و سرعت اینترنت بهتر شد.", ["mˈodele dʒˈadidiː"]),
    ("بسیاری از دانشجویان در کلاس حاضر بودند و همه خوشحال شدند.", ["hˈɑzer bˈuːdand"]),
    ("شاعران بزرگ ایران آثار ماندگاری خلق کرده‌اند.", ["ʃɑʔerˈɑne bozˈorɡe ˈiːrɑn"]),
]

POS_CASES = [
    ("پره پنکه شکست", ["پره/NOUN", "پنکه/NOUN", "شکست/VERB"]),
    ("شکست تیم ما بسیار تلخ بود", ["شکست/NOUN", "تیم/NOUN", "ما/PRON", "بسیار/ADV", "تلخ/ADJ", "بود/VERB"]),
    ("در خانه دوست نشستیم", ["در/PREP", "خانه/NOUN", "دوست/NOUN", "نشستیم/VERB"]),
    ("در را آرام بست", ["در/NOUN", "را/CONJ", "آرام/ADV", "بست/VERB"]),
    ("عالم هستی بسیار بزرگ است", ["عالم/NOUN", "هستی/NOUN", "بسیار/ADV", "بزرگ/ADJ", "است/VERB"]),
    ("تو دانشجوی خوبی هستی", ["تو/PRON", "دانشجوی/NOUN", "خوبی/ADJ", "هستی/VERB"]),
    ("یک عالم دینی سخنرانی کرد", ["یک/DET", "عالم/NOUN", "دینی/ADJ", "سخنرانی/NOUN", "کرد/VERB"]),
    ("مردی بزرگ از راه رسید", ["مردی/NOUN", "بزرگ/ADJ", "از/PREP", "راه/NOUN", "رسید/VERB"]),
    ("او خیلی سریع دوید", ["او/PRON", "خیلی/ADV", "سریع/ADV", "دوید/VERB"]),
    ("این ماشین سریع است", ["این/DET", "ماشین/NOUN", "سریع/ADJ", "است/VERB"]),
    ("همه دانشجویان در کلاس حاضر بودند", ["همه/DET", "دانشجویان/NOUN", "حاضر/ADJ", "بودند/VERB"]),
    ("همه از این خبر خوشحال شدند", ["همه/PRON", "از/PREP", "این/DET", "خبر/NOUN", "خوشحال/ADJ", "شدند/VERB"]),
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
        ok2 = run_suite(["--pos"], POS_CASES, "PERSIAN-POS-VITERBI")
        ok3 = run_suite(["--en"], EN_CASES, "ENGLISH+HOMOGRAPHS")
        if not (ok1 and ok2 and ok3):
            raise SystemExit(1)
        print("ALL REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
