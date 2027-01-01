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
    ("تاریخ 1404/05/12 و 12/05/1404 است.", ["davɑzdˈahome mˈordɑde hˈezɑro tʃɑhˈɑrsado tʃahˈɑr"]),
    ("امروز ۱۴۰۴/۰۱/۰۱ و فردا ۱۴۰۴/۰۸/۳۰ است.", ["ˈavvale farvˈardine", "ˈɑbɑne"]),
    ("تاریخ 2026-12-25 و 25/12/2026 است.", ["bˈisto pˈandʒome dˈesɑmbre dˈo hˈezɑro bˈisto ʃˈeʃ"]),
    # --- Contextual POS + Ezafe disambiguation (NOUN vs VERB) ---
    ("شکست تیم ما تلخ بود و پره پنکه شکست.", ["ʃˈekaste tˈime mˈɑ", "parrˈeːje pˈankeː ʃˈekast"]),
    ("ساخت این بنا طول کشید و او خانه را ساخت.", ["sˈɑxte ˈiːn", "rˈɑ sˈɑxt"]),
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
    # --- Expanded Persian homograph & directional FHOM v3 tests ---
    ("وزیر دفاع اعلام کرد که نیروهای پیشمرگه کرد در اربیل پیشروی کرد.", ["ʔeʔlˈɑm kˈard", "piːʃmarɡˈeːje kˈord", "piːʃravˈiː kˈard"]),
    ("شکر خدا را به جا آورد و چای و شکر خریدم.", ["ʃˈokre xodˈɑ", "ʃˈekar"]),
    ("مردم ترک در ترکیه هستند و ترک اعتیاد کرد و دیوار ترک خورد.", ["tˈork", "tˈark", "tarˈak"]),
    ("علم فیزیک پیشرفت کرد و علم عزاداری محرم را بلند کردند.", ["ʔˈelme", "ʔalˈame"]),
    ("سم مار کشنده است و سم اسب آسیب دید.", ["sˈam", "sˈome"]),
    ("معدن مس سرچشمه و مس میت در احکام فقهی.", ["maʔdˈane mˈes", "mˈasse"]),
    ("دیر به جلسه رسیدیم و دیر راهبان در کوهستان است.", ["dˈiːr", "dˈejre"]),
    ("سیر و پیاز تازه و سیر تحول تاریخ ایران.", ["sˈiːr", "sˈejre"]),
    ("به طور کلی کوه طور سینا معروف است.", ["tˈore", "tˈuːr"]),
    ("جرم سنگین در دادگاه و جرم جسم و سیاره زمین.", ["dʒˈorm", "dʒˈerm"]),
    ("ده نفر در ده کوچک زندگی می‌کنند و حکم دادگاه و حکم مسابقه فوتبال.", ["dˈah", "dˈeh", "hˈokm", "hakˈam"]),
    ("کرم ضدآفتاب و کرم ابریشم و اهل جود و کرم.", ["kerˈem", "kˈerm", "karˈam"]),
    ("ملک شخصی و فرشته و ملک آسمانی و ملک شاه سلجوقی.", ["mˈelk", "malˈak", "malˈek"]),
    ("امیر قطر در دوحه و قطر دایره ده سانتیمتر و کشتی باری و مسابقه کشتی آزاد.", ["qatˈar", "qˈotr", "keʃtˈiː", "koʃtˈiː"]),
    ("سحر و جادو و سحر ماه رمضان و ادای دین و دین اسلام.", ["sˈehr", "sahˈare", "dˈejn", "dˈiːn"]),
    ("کره جنوبی و کره محلی و کره اسب و شب قدر و قضا و قدر.", ["korˈeː", "karˈeː", "korrˈeː", "qˈadr", "qadˈar"]),
    ("اداره پست و آدم پست و لیوان پر از آب و پر پرنده و بچه روی یخ سر خورد.", ["pˈost", "pˈast", "pˈor", "pˈar", "sˈor"]),
    # --- HomoRich CC0-1.0 + inflected-form Persian homograph tests ---
    ("این طرح هیچ اشکال فنی ندارد و اشکال هندسی رسم شد.", ["ʔeʃkˈɑl", "ʔaʃkˈɑle"]),
    ("اشغال نظامی خاک و سطل اشغال را خالی کن.", ["ʔeʃqˈɑle", "ʔaʃqˈɑl"]),
    ("اشراف کامل بر موضوع و طبقه اشراف در کاخ.", ["ʔeʃrˈɑfe", "ʔaʃrˈɑf"]),
    ("بازار مسکن گران شد و قرص مسکن خوردم.", ["maskˈan", "mosakkˈen"]),
    ("دمای هوا صفر درجه است و ماه صفر فرا رسید.", ["sˈefr", "safˈar"]),
    ("ساز عود نواخت و عود بیماری او را نگران کرد.", ["ʔˈuːd", "ʔˈoːde"]),
    ("شوید پلو پختم و شما باید وارد شوید.", ["ʃevˈiːd", "ʃavˈiːd"]),
    ("مردم ایران مهربانند و من از خنده مردم.", ["mˈardom", "mˈordam"]),
    ("رب گوجه فرنگی و یا رب العالمین.", ["rˈobe", "rˈabb"]),
    ("درخت سرو در باغ و سرو غذا در رستوران.", ["sˈarv", "sˈerve"]),
    ("گوشت حلال و حلال شیمیایی رنگ.", ["halˈɑl", "hallˈɑle"]),
    ("عرق نعنا خوردم و عرق ملی ایرانیان.", ["ʔarˈaqe", "ʔˈerqe"]),
    ("چک بانکی برگشت خورد و چک و لگد زد.", ["tʃˈeke", "tʃˈak"]),
    ("مبدل برق خراب شد و با لباس مبدل آمد.", ["mobaddˈele", "mobaddˈal"]),
    ("مراجع قضایی تصمیم گرفتند و مراجع به مطب آمد.", ["marɑdʒˈeʔe", "morɑdʒˈeʔ"]),
    ("پژوهش میدانی انجام شد و تو میدانی چرا.", ["mejdɑnˈiː", "mˈiːdɑniː"]),
    ("دوره آموزشی شروع شد اما راهش خیلی دوره.", ["doːrˈeːje", "dˈuːre"]),
    ("من به تو گفتم کتاب تو کیف منه و غذا بخور و دستگاه بخور سرد روشن کن.", ["tˈo", "tˈuː", "bˈexor", "boxˈuːr"]),
    ("هلیم گندم برای صبحانه و گاز هلیم برای بادکنک و اتاق وسطی و قرون وسطی.", ["halˈiːme", "heljˈom", "vasatˈiː", "vostˈɑ"]),
    ("کمی صبر کن و تحلیل کمی و کیفی و گل یاس و یاس و ناامیدی.", ["kˈamiː", "kammˈiː", "jˈɑs", "jˈaʔs"]),
    ("گل سمبل عید و سمبل ملی و کار را سمبل کرد و قطعه خودرو و اینترنت قطعه.", ["sombˈol", "sambˈole", "sambˈal", "qetʔˈeːje", "qˈatʔe"]),
    ("کار را تمام کردم و من خودم کردم و اهل سنندجم و او ترکم کرد اما من ترکم و اهل تبریزم.", ["kˈardam", "kˈordam", "tˈarkam", "tˈorkam"]),
    ("دستم را با صابون شستم و انگشت شستم شکست و فلز کرم و فرودگاه کندی و گرده نان.", ["ʃˈostam", "ʃˈastam", "korˈom", "kenedˈiː", "ɡerdˈeːje"]),
    ("او هیچ سودی نبرد و نبرد سختی درگرفت و عرض و آبرو و برج حمل و صور فلکی و در و گوهر و دو ماراتن.", ["nabˈord", "nabˈard", "ʔˈerz", "hamˈal", "sovˈare", "dˈorr", "dˈoːje"]),
    ("او در خانه ماند و شاید تا فردا ماند. او غذا را خورد و ممکن است دیرتر خورد.", ["mˈɑnd", "mɑnˈad", "xˈord", "xorˈad"]),
    # --- Arabic الله (-ollˈɑh), Arabic الـ (sun/moon assimilation), and تن (tˈan vs tˈon) ---
    ("بازداشت بیش از ده تن از اعضا و فرماندهان «کتائب حزب‌الله» عراق در بغداد.", ["dˈah tˈan", "katɑʔˈebe hezbollˈɑh"]),
    ("کتائب الحزب الله و حزب الله لبنان و حزب‌اللهی و انصار الله و آیت الله.", ["katɑʔˈebe ʔalhezbollˈɑh", "hezbollˈɑh", "hezbollɑhˈiː", "ʔansɑrollˈɑh", "ʔɑjatollˈɑh"]),
    ("روح‌الله و نصرالله و غضنفرالله و مسیح‌الله و بسم الله و ان شاء الله و ما شاء الله.", ["ruːhollˈɑh", "nasrollˈɑh", "qazanfarollˈɑh", "masihollˈɑh", "besmellˈɑh", "enʃɑʔˈallɑh", "mɑʃɑʔallˈɑh"]),
    ("الحشد الشعبی و الشرق الاوسط و النصر و الشباب و السیستانی و السودانی و الکاظمی و الاهلی.", ["ʔalhˈaʃd oʃʃaʔbˈiː", "ʔaʃʃˈarq olʔoːsˈat", "ʔannˈasr", "ʔaʃʃabˈɑb", "ʔassiːstɑnˈiː", "ʔassuːdɑnˈiː", "ʔalkɑzemˈiː", "ʔalʔahlˈiː"]),
    ("دارالفنون و امیرالمومنین و عبدالرحمن و عبدالرضا و ذوالحجه و فوق العاده و تحت اللفظی.", ["dɑrolfonˈuːn", "ʔamiːrolmoʔmenˈiːn", "ʔabdorrahmˈɑn", "ʔabdorrezˈɑ", "zolhadʒdʒˈeː", "foːqolʔɑdˈeː", "tahtollafzˈiː"]),
    ("ده تن از سربازان و پنج تن کشته شدند و یک تن برنج و ده تن گندم و الگوها و ال‌جی.", ["dˈah tˈan", "pˈandʒ tˈan", "jˈek tˈon", "dˈah tˈon", "ʔeldʒˈiː"]),
    # --- Preverb guard for می‌کند/کند (avoid distant خاک/زمین overriding تقویت/حفظ می‌کند) + modern lexicon ---
    ("این طرح مسیر موجود تجارت چین و اروپا را که از خاک ایران نمی‌گذرد تقویت می‌کند.", ["taqvˈijat mˈiːkonad"]),
    ("خاک ایران را حفظ می‌کند و درخت را آبیاری می‌کند و او خاک را می‌کند.", ["hˈefz mˈiːkonad", "mˈiːkonad", "xˈɑk rˈɑ mˈiːkanad"]),
    ("آیلتس، تافل و دولینگو و خطر «خفگی ژئوپلیتیک».", ["ʔɑjlˈets", "tɑfˈel", "duːoliːnɡˈoː", "xafeɡˈiː", "ʒeʔopoliːtˈiːk"]),
    # --- Systemic -وی / -ای ezafe & anti-false-split on 2-letter pronouns/particles (بازوی/چاقوی/زانوی/OOV) ---
    ("بازوی راست و بازوی او و چاقوی تیز و زانوی چپ و بانوی ایرانی و ترازوی دقیق.", ["bɑzˈuːje", "tʃɑqˈuːje", "zɑnˈuːje", "bɑnˈuːje", "tarɑzˈuːje"]),
    ("موی سر و بوی گل و کازوی راست و پیتزای داغ.", ["mˈuːje sˈar", "bˈuːje ɡˈol", "kɑzˈuːje", "piːtzˈɑje"]),
    # --- 10k-audit systemic fixes (می‌+causative present, سرش/دلش 2-letter+poss, برایم/برایش/بالایی -je+clitic, چشم/شنود/کنف/رویه) ---
    ("آتش چوب را می‌سوزاند و خبر را می‌رساند و او سریع می‌دود.", ["mˈiːsuːzɑnad", "mˈiːresɑnad", "mˈiːdavad"]),
    ("برایم و برایش و برایت و طبقه بالایی و سرش و دلش.", ["barˈɑjam", "barˈɑjaʃ", "barˈɑjat", "bɑlˈɑjiː", "sˈaraʃ", "dˈelaʃ"]),
    ("چشم راست او دچار التهاب شده است و تماس‌ها را شنود می‌کردند و بعد از کنف شدن.", ["tʃˈeʃme", "ʃenˈuːd", "kenˈef"]),
    # --- Multi-source (Wikipedia + HomoRich 21k sents) systemic & dictionary cleanup tests ---
    ("رفتارهای اجتماعی و جستارهای وابسته و گفتارهای علمی و جغرافیای ایران و سازمان‌های جهانی.", ["raftɑrhˈɑje", "dʒostɑrhˈɑje", "ɡoftɑrhˈɑje", "dʒoqrɑfijˈɑje", "sɑzmɑnhˈɑje"]),
    ("شنا و بسته پستی و خانواده و جامعه و مطالعه و اداره و جریان آب و اوگتای.", ["ʃenˈɑ", "bastˈeː", "xɑnevɑdˈeː", "dʒɑmeʔˈeː", "motɑleʔˈeː", "ʔedɑrˈeː", "dʒarjˈɑn"]),
    ("او نخ را می‌تند و گرگ او را می‌درد و کشاورز گندم می‌کارد.", ["mˈiːtanad", "mˈiːdarad", "mˈiːkɑrad"]),
    ("لباس‌هایش را در ماشین لباس‌شویی می‌شوید و شما وارد سالن می‌شوید.", ["mˈiːʃuːjad", "mˈiːʃaviːd"]),
    ("ای ایران و آیا اطلاع داری که اجرای طرح با عشق و مهربانی انجام شد؟", ["ˈej", "ʔɑjˈɑ", "ʔettelˈɑʔ", "ʔedʒrˈɑje", "ˈeʃq"]),
    ("با لبخند گفتم چشم و روی رویه کوه برف بود و تمرینات به صورت مقطع انجام شد و صرف اینکه آمد.", ["tʃˈaʃm", "ruːjˈeːje", "moqatˈaʔ", "sˈerf"]),
    ("به با ادبا جایزه دادند و عرفا رفتار محترمانه خوب است و زدمش شل و پلش کردم و جشنواره فیلم کن و آواز دل‌ها را می‌ترکاند.", ["ʔodabˈɑ", "ʔorfˈan", "ʃˈal", "kˈan", "mˈiːterekɑnad"]),
    ("شکل دایره‌ای و کازه‌ای و او غذا میخورد و کتاب میآورد و مهارت نوشتاری.", ["dɑjerˈeːiː", "mˈiːxorad", "mˈiːʔɑvarad", "neveʃtˈɑriː"]),
    # --- Hard philosophical/literary/Arabic-template/alef-maqsura & dic corruption fixes ---
    ("ریاضتی سخت و غرابت افکاری عمیق و صلابتی مثال‌زدنی.", ["rijɑzˈatiː", "qarɑbˈate", "ʔafkˈɑriː", "salɑbˈatiː"]),
    ("فلسفه اولی و ماده اولی و علت اولی و به طریق اولی و نفر اولی.", ["falsafˈeːje ʔuːlˈɑ", "mɑddˈeːje ʔuːlˈɑ", "ʔellˈate ʔuːlˈɑ", "be tarˈiːqe ʔoːlˈɑ", "ʔavvalˈiː"]),
    ("طاق کسری در مدائن و کسری بودجه دولت و خیر دنیا و عقبی و صندلی عقبی ماشین.", ["kasrˈɑ", "kasrˈiː", "ʔoqbˈɑ", "ʔaqabˈiː"]),
    ("ابوعلی سینا در ری و مجدالدوله و شمس‌الدوله و تأویل و تبیین و سالگی و نویسندگان.", ["ʔabuːʔalˈiː", "madʒdoddoːlˈeː", "ʃamsoddoːlˈeː", "taʔvˈiːl", "tabjˈiːn", "sɑleɡˈiː", "neviːsandeɡˈɑn"]),
    ("پلنگی و بددلی و بزدلی و بندبازی و پختنی و مرتبه علیا و حیات اخری.", ["palanɡˈiː", "baddelˈiː", "bozdelˈiː", "bandbɑzˈiː", "poxtanˈiː", "ʔoljˈɑ", "ʔoxrˈɑ"]),
    # --- 11-domain (14,732 hard sentences) stress-test systemic fixes ---
    ("جلال‌الدین و فریدالدین و کمال‌الدین و صدرالدین و شهاب‌الدین و نجم‌الدین و بین‌النهرین و الشیرازی.", ["dʒalɑloddˈiːn", "faridoddˈiːn", "kamɑloddˈiːn", "sadroddˈiːn", "ʃahɑboddˈiːn", "nadʒmoddˈiːn", "bejnonnahrˈejn", "ʔaʃʃiːrɑzˈiː"]),
    ("فرورانش صفحه‌ای و گرانش زمین و سرایش شعر و آمیزش فرهنگی و سبک‌شناسی و بازمی‌گردد.", ["foruːrɑnˈeʃ", "ɡerɑnˈeʃ", "sorɑjˈeʃe", "ʔɑmiːzˈeʃe", "sabkʃenɑsˈiː", "bɑzmiːɡˈardad"]),
    ("تأسیس مؤسسه و متأثر از تفأل و رأس مثلث و حوضه آبریز و ماندگار و برکنار و خسارت مادی و زبان مادی هگمتانه.", ["taʔsˈiːs", "moʔassesˈeː", "motaʔassˈer", "tafaʔʔˈol", "rˈaʔse", "hoːzˈeː", "mɑndeɡˈɑr", "barkenˈɑr", "mɑddˈiː", "mɑdˈiː"]),
    # --- Critical 'به' anti-hijack, Latin hyphen-digit codes (اف-۳۵), shadda (علّی), & 36k serious corpus fixes ---
    ("به بیرون رفت و به ماشین نگاه کرد و به بهترین شکل و به چه دلیل و به ایده جالب و به یکی از دوستان و مربای به و به به.", ["bˈeː bˈiruːn", "bˈeː mˈɑʃin", "nˈeɡɑh kˈard", "bˈeː behtarˈiːn ʃˈekl", "bˈeː tʃˈeː", "bˈeː ʔiːdˈeː", "bˈeː jˈeki", "morabbˈɑje bˈeh", "bˈah bˈah"]),
    ("جنگنده اف-۳۵ و اف-۱۶ و سامانه اس-۴۰۰ و تفنگ ام-۱۶ و موتور وی-۸ و ویتامین دی-۳ و ماسک ان-۹۵ و بی-۵۲ و زد-۱۰.", ["ʔˈef sˈijo pˈandʒ", "ʔˈef ʃˈɑnzdah", "ʔˈes tʃɑhˈɑrsad", "ʔˈem ʃˈɑnzdah", "vˈiː hˈaʃt", "dˈiː sˈeː", "ʔˈen nˈavado pˈandʒ", "bˈiː pandʒˈɑho dˈo", "zˈed dˈah"]),
    ("فرصت استدلال علّی و رابطه علی و معلولی و تبیین علی و علی به مدرسه رفت.", ["fˈorsate ʔestedlˈɑle ʔellˈiː", "rɑbetˈeːje ʔellˈiː", "tabjˈiːne ʔellˈiː", "ˈali bˈeː"]),
    ("تولید ناخالص داخلی و اقشار جامعه و هموطنان و ناوگان و داستایفسکی و کینز و انگلس و هرودوت و تهماسب و کوروش و امیرکبیر.", ["nɑxɑlˈes", "ʔaqʃˈɑr", "hamvatanˈɑn", "nɑvɡˈɑn", "dɑstɑjevskˈiː", "kˈejnz", "ʔenɡˈels", "herodˈot", "tahmˈɑsb", "kuːrˈoʃ", "ʔamiːrkabˈiːr"]),
    # --- 8 encyclopedic categories: Greek philosophy, universities, press (لوموند/دی‌ولت), figures, myths, events, places, tech ---
    ("روزنامه لوموند و لوموند دیپلماتیک و دی‌ولت و دی تسایت و دویچه‌وله و وال‌استریت و الشرق‌الاوسط و سی‌ان‌ان و بی‌بی‌سی.", ["lomˈond", "lomˈonde diːplomɑtˈiːk", "diːvˈelt", "diː tesˈɑjt", "dojtʃeːvelˈeː", "vɑlʔesterˈiːt", "ʔaʃʃˈarq olʔoːsˈat", "siːʔenʔˈen", "biːbiːsˈiː"]),
    ("لوگوس و اپیستمه و تخنه و هیولی و پولیس و پارادایم و رئالیسم و فیثاغورس و پارمنیدس و پرینستون و ییل و ام‌آی‌تی.", ["loɡˈos", "ʔepiːstemˈeː", "texnˈeː", "hajuːlˈɑ", "polˈiːs", "pɑrɑdˈɑjm", "reʔɑlˈiːsm", "fiːsɑquːrˈes", "pɑrmeniːdˈes", "periːnstˈon", "jˈejl", "ʔemʔɑjtˈiː"]),
    ("زاکربرگ و اوپنهایمر و شرودینگر و شوپنهاور و نظام‌الملک و پرومته و کرونوس و مینوتور و آشیل و واترگیت و برگزیت و چرنوبیل و برتون‌وودز.", ["zɑkerbˈerɡ", "ʔopenhɑjmˈer", "ʃroːdiːnɡˈer", "ʃopenhɑvˈer", "nezɑmolmˈolk", "perometˈeː", "kronˈos", "miːnotˈoːr", "ʔɑʃˈiːl", "vɑterɡˈejt", "bereɡzˈiːt", "tʃernobˈiːl", "beretonvˈuːdz"]),
    ("تخت‌جمشید و سی‌وسه‌پل و باب‌المندب و جبل‌الطارق و دیپ‌مایند و فیدیبو و روبیکا و مایکت و کابل برق و پایتخت افغانستان کابل و مجله کلک و کلک زد.", ["taxtedʒamʃˈiːd", "siːjoseːpˈol", "bɑbolmandˈab", "dʒabalottɑrˈeq", "diːpmˈɑjnd", "fiːdiːbˈoː", "ruːbiːkˈɑ", "mɑjkˈet", "kˈɑbl", "kɑbˈol", "kˈelk", "kalˈak"]),
    # --- 'دی' homograph (month vs Latin D / German Die), restored 2-char Persian words, philosophers & -یسم ---
    ("ماه دی و پانزدهم دی و ویتامین دی و دی ولت و سی دی و دی وی دی و دی ان ای و ال سی دی و آی دی.", ["mˈɑh", "dˈej", "pɑnzdˈahome dˈej", "viːtɑmˈiːne dˈiː", "dˈiː vˈelt", "sˈiː dˈiː", "dˈiː vˈiː dˈiː", "dˈiː ʔˈen ʔˈej", "ʔˈel sˈiː dˈiː", "ʔˈɑj dˈiː"]),
    ("دیوار گچ و ماشین ون و غش کرد و لت و پار و هق هق و شط و نص صریح و کژ و مژ و گه گاه.", ["ɡˈatʃ", "vˈan", "qˈaʃ", "lˈat", "hˈeq", "ʃˈat", "nˈas", "kˈaʒ", "ɡˈah"]),
    ("تالس و آکویناس و بیکن و بارکلی و دیدرو و جان استوارت میل و هوسرل و لویناس و گادامر و ریکور و فرگه و کواین و آدورنو و آلتوسر و گرامشی و بدیو و هایک و فریدمن و شومپیتر و هنری کیسینجر و ابن خلدون و دازاین و پوپولیسم و پست‌مدرنیسم.", ["tɑlˈes", "ʔɑkviːnˈɑs", "bejkˈen", "bɑrklˈiː", "diːderˈoː", "mˈiːl", "hosˈerl", "leviːnˈɑs", "ɡɑdɑmˈer", "riːkˈoːr", "fereɡˈeː", "kvˈɑjn", "ʔɑdornˈoː", "ʔɑltuːsˈer", "ɡerɑmʃˈiː", "badijˈuː", "hɑjˈek", "friːdmˈan", "ʃoːmpetˈer", "henrˈiː kiːsiːndʒˈer", "ʔˈebne xaldˈuːn", "dɑzˈɑjn", "puːpolˈiːsm", "postmodernˈiːsm"]),
    # --- Silent-heh + ZWNJ/space + ای/ی (هسته‌ای / هسته ای / حرفه‌ای / خانه ی من) ---
    ("برنامه هسته‌ای ایران و انرژی هسته ای و کار حرفه ای و فضای رسانه ای و خانه ی من و صفحه ی اول و ای ایران.", ["barnˈɑmeːje hasteʔˈiːje ˈiːrɑn", "ʔenerʒˈiːje hasteʔˈiː", "herfeʔˈiː", "rasɑneʔˈiː", "xɑnˈeːje mˈan", "safhˈeːje ˈavval", "ˈej ˈiːrɑn"]),
    # --- Famous scientific terms (climate, physics, biology, medicine, chemistry, math/CS) ---
    ("پدیده ال‌نینیو و لانینیا و استراتوسفر و پانگه‌آ و بوزون هیگز و گراویتون و آندرومدا و کوازار و اثر دوپلر و پارادوکس فرمی.", ["ʔelniːnijˈoː", "lɑniːnijˈɑ", "ʔesterɑtosfˈer", "pɑnɡeʔˈɑ", "bozˈone hˈiːɡz", "ɡerɑviːtˈon", "ʔɑndromedˈɑ", "kuːɑzˈɑr", "ʔasˈare doplˈer", "pɑrɑdˈokse fermˈiː"]),
    ("یوکاریوت و آدرنالین و سروتونین و اسمز و امیکرون و مرفین و کدئین و بنزن و اتانول و فرمالدهید و تبدیل فوریه و رگرسیون و مارکوف و کوبرنتیس و کیوبیت.", ["juːkɑrijˈot", "ʔɑdrenɑlˈiːn", "serotonˈiːn", "ʔosmˈoz", "ʔomiːkrˈon", "morfˈiːn", "kodeʔˈiːn", "benzˈen", "ʔetɑnˈol", "formɑldehˈiːd", "tabdˈiːle fuːrijˈeː", "reɡresijˈon", "mɑrkˈof", "kuːbernetˈiːs", "kijuːbˈiːt"]),
    # --- 'ضد' & all |ez compound prefixes (ZWNJ, joined, spaced, 4-letter compounds) ---
    ("ضد آب و ضدآب و ضد‌آب و ضد‌یخ و ضدحمله و ضد‌حمله و ضدویروس و ضد‌ویروس و ضدگلوله و ضدهسته‌ای و ضدونقیض و برضد او.", ["zˈedde ˈɑb", "zeddeˈɑb", "zeddejˈax", "zeddehamlˈeː", "zeddevˈiruːs", "zeddeɡolˈuleː", "zeddehasteʔˈiː", "zeddonˈaqiːz", "barzˈedde ˈuː"]),
    ("غیرقانونی و غیر‌قانونی و غیردولتی و شبه‌نظامی و فوق‌تخصص و فوق‌العاده و تحت‌فشار و بیغم و کمسن.", ["qejreqɑnuːnˈiː", "qejredoːlatˈiː", "ʃebhenezɑmˈiː", "foːqetaxˈassos", "foːqolʔɑdˈeː", "tahtefˈeʃɑr", "biqˈam", "kamsˈen"]),
    # --- رای/راي (rˈaʔj), spaced compounds (راه اندازی/بهره برداری/شکل گیری/رای گیری), & spaced plurals (کتاب ها/نیرو های مسلح) ---
    ("رای مردم و راي گيري و رأی داد و برای راه اندازی این سیستم و بهره برداری از پروژه و شکل گیری دولت.", ["rˈaʔj", "raʔjɡiːrˈiː", "rɑhʔandɑzˈiː", "bahreːbardɑrˈiː", "ʃeklɡiːrˈiː"]),
    ("نیرو های مسلح و کتاب ها و کتاب های خوب و کتاب هایی و سازمان های جهانی و سلاح های هسته ای و خانه های قدیمی.", ["niruːhˈɑje mosˈallah", "ketɑbhˈɑ", "ketɑbhˈɑje xˈuːb", "ketɑbhɑjˈiː", "sɑzmɑnhˈɑje dʒahˈɑni", "selɑhhˈɑje hasteʔˈiː", "xɑneːhˈɑje qadiːmˈiː"]),
    # --- FEZF v2 (512 KB, 30 feats) multiword-homograph & contextual ezafe tests ---
    ("کرم خاکی و مد روز و جزر و مد دریا و نان تست و طبق اخلاص و دو بعد زمان و مکان و اعمال خود.", ["kˈerme xɑkˈiː", "mˈode rˈuːz", "mˈade darjˈɑ", "nˈɑne tˈost", "tabˈaqe", "bˈoʔde zamˈɑn", "ʔaʔmˈɑle xˈod"]),
    ("این ماشین سریع است. راه طولانی نیست. سه عدد سیب خریدم. دو جلد کتاب خریدم. از در کاخ داخل شدند. قبل از نوشیدن فوت کن. در حال حرکت است. روش زندگی کردن.", ["mˈɑʃin sˈariʔ ˈast", "rˈɑh tuːlɑnˈiː nˈist", "sˈeː ˈadad sˈib", "dˈo dʒˈeld ketˈɑb", "kˈɑx dˈɑxel ʃˈodand", "nuʃˈidan fˈuːt kˈon", "hˈɑle harˈekat ˈast", "rˈaveʃe zˈendeɡˌi kˈardan"]),
    ("بیانیه شدیدالحن و شدیداللحن و تند در قالب تشکلی مستقل و تشکلی جدید تشکیل شد.", ["ʃadiːdollˈahn", "tˈond", "taʃakkˈoliː mostˈaqel", "taʃakkˈoliː dʒˈadid"]),
    ("در زمان جنگ صورت گرفت و بعدها و بعد‌ها و بعد ها عملیات وعده و ده‌ها روستا و مدل Llama و Llama.cpp و Meta و Ubuntu و LoRA و Next.js و json و api و gpu و لاما و الاما و کوئن و جما و جمینای و ترمکس.", ["baʔdhˈɑ", "dˈahhɑ ruːstˈɑ", "ˈɫɑmə", "si pi ˈpi", "ˈmɛtə", "uˈbuntu", "ˈɫɔɹə", "ˈnɛkst", "ˈdʒeɪsən", "eɪ pi ˈaɪ", "dʒi pi ˈju", "lɑmˈɑ", "olɑmˈɑ", "kuːʔˈen", "dʒemˈɑ", "dʒemiːnˈɑj", "termˈoks"]),
    ("سابقه انکار و انکارناپذیر و فرانکشتاین و فرانکنشتاین. این واژه را وارد ادبیات کرد.", ["sɑbeqˈeːje ʔenkˈɑr", "ʔenkɑrnɑpazˈiːr", "ferɑnkeʃtˈɑjn", "ferɑnkenʃtˈɑjn", "vˈɑrede ˌadabˈijɑt kˈard"]),
    ("عوام و عوامفریب و عوام‌فریب و عوامفریبی و عوامزده و عوام‌زده و عوامزدگان و عوام‌زدگان و عوامگرا و عوامپسند و دلفریب.", ["ʔavˈɑm", "ʔavɑmfarˈiːb", "ʔavɑmfarˈiːbiː", "ʔavɑmzadˈeː", "ʔavɑmzadeɡˈɑn", "ʔavɑmɡerˈɑ", "ʔavɑmpasˈand", "delfarˈiːb"]),
    ("نیل به دمکراسی و نیل به آزادی و رود نیل در مصر و نیل آرمسترانگ و تحت سیطره و هیمنه.", ["nˈejl bˈeː dˌemokrˈɑsi", "nˈejl bˈeː ɑzˈɑdiː", "rˈuːde nˈiːl", "nˈiːl ʔɑrmesterˈɑnɡ", "sejtarˈeː", "hejmanˈeː"]),
    ("از آمادگی ۶۵۰ گردان برای مقابله. گردان زرهی و گردان‌های القسام و فرمانده گردان و رستوران گردان و صندلی گردان و در گردان و تشنج و تشتت و تنش.", ["ʃˈeʃsado pandʒˈɑh ɡordˈɑn", "ɡordˈɑn zˈerehiː", "ɡordɑnhˈɑje", "farmɑndˈehe ɡordˈɑn", "restˈurɑne ɡardˈɑn", "sandalˈiː ɡardˈɑn", "dˈar ɡardˈɑn", "taʃannˈodʒ", "taʃattˈot", "tanˈeʃ"]),
    ("ناامن و ناامنی و ناامید و ناامیدی و ناامیدکننده و ناآرام و ناآرامی و ناآگاه و نااهل و ناایمن و بداندیش و بداخلاق و بیافتد.", ["nɑʔˈamn", "nɑʔamnˈiː", "nɑʔomˈiːd", "nɑʔomiːdˈiː", "nɑʔomiːdkonandˈeː", "nɑʔɑrˈɑm", "nɑʔɑrɑmˈiː", "nɑʔɑɡˈɑh", "nɑʔˈahl", "nɑʔiːmˈen", "badʔandˈiːʃ", "badʔaxlˈɑq", "bejˈoftad"]),
    # --- Persian 'و' (attached -o after consonant vs va after vowel/verb/punct/English/long-NP) ---
    ("من و تو و این و آن و ما و شما و کتاب و دفتر و سیاه و سفید.", ["mˈano tˈo", "ˈiːno ˈɑn", "mˈɑ va ʃomˈɑ", "kˈetɑbo dˈaftar", "siˈɑho sˈefid"]),
    ("رفت و آمد و گفت و گو و بگو و بخند و آمد و شد و زد و خورد و پخت و پز.", ["rˈafto ʔɑmˈad", "ɡˈofto ɡˈuː", "beɡˈuː va bexˈand", "ʔɑmˈado ʃˈod", "zˈado xˈord", "pˈoxto pˈaz"]),
    ("کار کرد و نتیجه گرفت. او به خانه رفت و سپس خوابید. باران بارید و هوا سرد شد. و اما در پایان و همچنین در ادامه.", ["kˈard va nˈatidʒˌeː", "rˈaft va sˈepas", "bˈɑrid va hˈavɑ", "va ˈammˌɑ", "va hamtʃenˈiːn"]),
    ("علی و من رفتیم و ترامپ و او دیدار کردند و ایران و این کشورها و دور و بر و عقب و جلو و پشت و پیش و زیر و رو و کم و بیش.", ["ˈali va mˈan rˈaftiːm va tˈerɑmpo ˈuː", "ˈiːrɑno ˈiːn", "dˈoro bˈar", "ʔaqˈabo dʒelˈoː", "pˈoʃto pˈiːʃ", "zˈiːro rˈuː", "kˈamo bˈiːʃ"]),
    ("رادیو و تلویزیون و خانه و خانواده و آزادی و عدالت و آمریکا و اروپا و دانشجو و استاد و سی و پنج و اسکات بسنت و جی دی ونس و مارکو روبیو.", ["rɑdˈijo va tˌelvizˈijon", "xɑnˈeː va xɑnevɑdˈeː", "ɑzˈɑdiː va edˈɑlat", "ɑmrˈikɑ va orˈupɑ", "dˈɑneʃdʒˌu va ˈostɑd", "sˈijo pˈandʒ", "ʔeskˈɑt besˈent va dʒˈiː dˈiː vˈens va mˈɑrko"]),
    ("کار تمام شد, و او رفت. و بر این اساس، رئیس جمهور آمریکا و وزیر خارجه آلمان و قانون اساسی کشور و آیین نامه اجرایی آن.", ["ʃˈod] [P:,] [FA:va ˈuː", "va bˈar ˈiːn", "ɑmrˈikɑ va vˈazire", "kˈeʃvar va ʔɑjiːnnɑmˈeːje"]),
    ("سفیر را فراخواند و او پذیرفت. سفیر را فراخواندند و او آمد. برخاست و گفت. درگذشت و مردم گریستند. فروپاشید و برگزید و اعلام کرد.", ["farˈɑxɑnd va ˈuː", "farˈɑxɑndand va ˈuː ˈɑmad", "bˈarxɑst va ɡˈoft", "darɡˈozaʃt va mˈardom", "fˌorupˈɑʃid va barɡˈozid va ʔeʔlˈɑm"]),
    # --- Written colloquial Persian verbs, clitics & pronouns (zero collision with formal) ---
    ("می‌رم خونه‌مون و می‌خوام آروم بشینم. نمی‌دونم چرا نیومد و بهم نگفت. بذار برات بگم چی شده و باهاش صحبت کن. چطوری چیکار می‌کنی هیچکی اونو ندید.", ["mˈiːram xuːnˈemuːn", "mˈiːxɑm ɑrˈuːm bˈeʃiːnam", "nˈemiːduːnam", "najˈumad va bˈeham nˈaɡoft", "bezˈɑr barˈɑt bˈeɡam", "bɑhˈɑʃ", "tʃetˈoriː tʃiːkˈɑr mˈiːkoniː hˈiːtʃkiː ʔˈuːno nˈadiːd"]),
    # --- Contemporary world & US/EU/Middle-East political, diplomatic & economic figures ---
    ("اسکات بسنت و جی دی ونس و مارکو روبیو و پیت هگست و تولسی گابارد و کش پتل و استیو ویتکاف و کارولین لویت و جنت یلن و کوین هاست.", ["ʔeskˈɑt besˈent", "dʒˈiː dˈiː vˈens", "mˈɑrko ruːbijˈoː", "pˈiːt heɡsˈet", "tolsˈiː ɡɑbˈɑrd", "kˈaʃ", "patˈel", "ˈestiv vitkˈɑf", "levˈiːt", "dʒanˈet jelˈen", "kevˈiːn hasˈet"]),
    ("اولاف شولتس و فریدریش مرتس و اورزولا فون در لاین و کایا کالاس و جوزپ بورل و ینس استولتنبرگ و مارک کارنی و جاستین ترودو و کریستی نوم.", ["ʃˈolts", "friːdriːʃ mˈerts", "ʔorzolˈɑ fˈon dˈer lˈɑjn", "kɑjˈɑ kɑlˈɑs", "ʒozˈep borˈel", "ʔestoltenbˈerɡ", "kɑrnˈiː", "dʒɑstˈiːn torodˈoː", "keriːstˈiː", "nˈom"]),
    ("شی جین‌پینگ و وارن بافت و خاویر میلی و جوزف عون و سرگئی لاوروف و دیمیتری پسکوف و رافائل گروسی و کریستالینا جورجیوا و مجلس سنا و پ‌ک‌ک و گازپروم.", ["ʃˈiː dʒiːnpˈiːnɡ", "vɑrˈen bɑfˈet", "miːlˈej", "dʒozˈef ʔˈoːn", "lɑvrˈof", "diːmiːtrˈiː peskˈof", "ɡrosˈiː", "keriːstɑliːnˈɑ dʒordʒiːvˈɑ", "senˈɑ", "peːkɑkˈɑ", "ɡɑzprˈom"]),
    # --- برین (barˈiːn transcendental/supreme vs berˈiːn colloquial) & قسم (qˈesm kind/division vs qasˈam oath) ---
    ("تحلیل برین یا متعالی و در سه قسم تحلیل فلسفی و یا یکی از دو قسم منطق برین یا متعالی.", ["tˈahlile barˈiːn", "sˈeː qˈesme", "dˈo qˈesm", "mˈanteqe barˈiːn"]),
    ("فردوس برین و عالم برین و شما زود برین خونه و او به خدا قسم خورد و قسم دروغ و دو مورد مهم و سه جور مختلف.", ["fˈerdoːs barˈiːn", "ʔɑlˈame barˈiːn", "berˈiːn xˈuːneː", "qasˈam xˈord", "qasˈame dˈoruːq", "dˈo moːrˈede", "sˈeː dʒˈuːre"]),
    # --- پهلوی homograph (pahlˈavi dynasty/language/name vs pahlˈuːje beside/flank of) ---
    ("شاهزاده رضا پهلوی و محمد رضا پهلوی و سلسله پهلوی و دوران پهلوی اول و زبان پهلوی ساسانی و او پهلوی من نشست و درد پهلوی راست و پهلوی دیوار ایستاد.", ["ʃɑhzˈɑdeː rˈezɑ pahlˈavi", "mohˈammad rˈezɑ pahlˈavi", "selsˈeleːje pahlˈavi", "doːrˈɑne pahlˈavije ˈavval", "zabˈɑne pahlˈavi", "pahlˈuːje mˈan", "dˈarde pahlˈuːje rˈɑst", "pahlˈuːje dˈivɑr"]),
    # --- Guard 'به' (bˈeː) against cue_id=0 ('ابر') hijack: آسمان/زیر/پشت/هوا/خورشید/نشانه ---
    ("سیاهی از محل به آسمان بلند شد و به زیر میز و به پشت خانه و به هوا رفت و به نشانه اعتراض و به خورشید نگاه کرد و مربای به خورد.", ["bˈeː ˈɑsemˌɑn", "bˈeː zˈire", "bˈeː pˈoʃte", "bˈeː hˈavɑ", "bˈeː neʃɑnˈeːje", "bˈeː xˈorʃid", "morabbˈɑje bˈeh"]),
    # --- Stopword-cleanup audit regressions: مصر/مردی/سرور/شکر/پهلوی هم/متهم ---
    ("او در مصر است و سفر به مصر بود و او بر نظرش مصر است و مردی از راه رسید و من به سرور وصل شدم و سرور ما قطع شد و شکر را در چای ریخت و شاهزاده رضا پهلوی هم گفت.", ["dˈar mˈesr", "bˈeː mˈesr", "mosˈer", "mˈardiː ˈaz rˈɑh", "bˈeː servˈer", "servˈere mˈɑ", "ʃˈekar rˈɑ", "rˈezɑ pahlˈavi hˈam"]),
    # --- Spaced compound nouns (no false ezafe before bound tails) + بن بست / سازوکار / چپ compounds ---
    ("دچار آسیب دیدگی شده‌اند و تولید کننده داخلی و ارائه دهنده خدمات و پاسخ گویی و قانون گذاری و سیاست گذاری و آتش سوزی و جنگ طلبی و کوه نوردی و آفتاب سوختگی و بن بست و بن‌بست و بنبست و ساز و کار و سازوکار و ساز‌وکار و چپ‌روی و چپ‌گرا و خطر سوختگی و درصد آلودگی.", ["dˈotʃɑre ʔɑsiːbdiːdeɡˈiː", "tolˈid konˈandeːje", "erˈɑeː dˈahandeːje", "pɑsoxɡuːjˈiː", "qˈɑnuːn ɡozˈɑri", "sijˈɑsat ɡozˈɑri", "ʔɑtaʃsuːzˈiː", "dʒˈanɡ talabˈiː", "kˈuːh nˈavardiː", "ʔɑftɑbsuːxteɡˈiː", "bonbˈast", "sɑzokˈɑr", "tʃapravˈiː", "tʃapɡerˈɑ", "xˈatare suxtˈeɡi", "darsˈade ˈɑluːdˌeɡi"]),
    # --- Paired X‌وY and joined XوY compounds (چپ‌وراست/پشت‌ورو/آب‌ورنگ/رفتوآمد/جستوجو/شستوشو/حملونقل/بالاوپایین) ---
    ("چپ‌وراست و چپوراست و پشت‌ورو و پشتورو و آب‌ورنگ و حال‌وروز و رفتوآمد و جستوجو و شستوشو و حملونقل و بالاوپایین.", ["tʃaporˈɑst", "pˈoʃto rˈuː", "poʃtorˈu", "ˈɑbo rˈanɡ", "hˈɑlo rˈuːz", "raftoʔɑmˈad", "dʒostˈodʒuː", "ʃostoʃˈuː", "hamlonˈaql", "bɑlɑjopɑjˈiːn"]),
    # --- Pure finite verb ezafe block + 'در' (dˈar vs dˈorr) sea-cue cleanup + 'عمان' (ʔomˈɑn) + spaced 'می/نمی' verb join ---
    ("او افزود ایران امنیت، ثبات و پیشرفت اقتصادی در غرب آسیا، به‌ویژه در منطقه خلیج فارس و دریای عمان را به یکدیگر مرتبط می‌داند. در سواحل دریای خزر. در و گوهر. بین ایران و عراق. مشکلات رو حل کن. مرتبط می داند و نمی داند و می ناب.", ["ˈuː ˈafzuːd ˈiːrɑn ʔamnijjˈat", "beviːʒˈeː dˈar mantˈaqeːje xalˈiːdʒe fˈɑrso darjˈɑje ʔomˈɑn", "mortˈabet mˈiːdɑnad", "dˈar savˈɑhele darjˈɑje xazˈar", "dˈorro ɡoːhˈar", "bˈejne ˈiːrɑno ʔerˈɑq", "moʃkelˈɑt rˈuː hˈal kˈon", "nˈemiːdɑnad", "mˈeje nˈɑb"]),
    # --- 'جنگ' (dʒˈanɡ vs dʒˈonɡ) cue cleanup + 'روی بیاورد' (rˈuːj) + past participle + aux ezafe/subjunctive guard + 'قابل‌دوام' ---
    ("من طی چند ماه گذشته بارها گفته‌ام که سیاست محاصره، سیاستی پایدار و قابل‌دوام نیست. این سیاست در نهایت یا باید به یک آتش‌بس توافقی منجر شود یا به جنگ ختم خواهد شد. اگر او بار دیگر به جنگ روی بیاورد، در واقع اذعان خواهد کرد که یکی دیگر از راهبردهای جنگی‌اش شکست خورده است. جنگ شادی شبانه. اگر او پیراهن را شسته است و کتاب را خوانده است و قابل قبول است و قابل نیست.", ["qɑbeledavˈɑm nˈist", "bˈeː dʒˈanɡ xˈatm xɑhˈad ʃˈod", "bˈeː dʒˈanɡ rˈuːj bijˈɑvarad", "ʃˈekast xordˈeː ˈast", "dʒˈonɡe ʃɑdˈiːje ʃabˈɑneː", "ʃostˈeː ˈast", "xɑndˈeː ˈast", "qˈɑbele qˈabul ˈast", "qˈɑbel nˈist"]),
    # --- Phonetic 'می/نمی' POS guard (میادین/میکروفون/میانگین/میانه/میگرن -> NOUN, not VERB) + 'برگزاری' verbal noun ezafe ---
    ("از برگزاری رزمایش امنیتی در میادین تهران و در میادین پایتخت و میکروفون خبرنگار و میانگین نمرات و میانه میدان و میگرن شدید دارد.", ["barɡozɑrˈiːje razmˈɑjeʃe ʔamnijjatˈiː", "dˈar majɑdˈiːne tˈehrɑn", "dˈar majɑdˈiːne pˈɑjtaxt", "mikrˈofone xabarneɡˈɑr", "mijɑnɡˈiːne nomˈarɑt", "mijɑnˈeːje mˈejdɑn", "mˈiɡrene ʃadˈiːd"]),
    # --- Preserve 'و' token across FA_VA_MARK in homograph clause parser + 'رود' (ravˈad vs rˈuːd) ---
    ("از موضوع توقیف مواد منفجره فراتر رود و به پیگرد قضایی خود این تشکیلات بینجامد. کنار رود کارون و رود نیل و رود ارس.", ["farˈɑtar ravˈad va bˈeː", "kenˈɑre rˈuːde kˈɑruːn", "rˈuːde nˈiːl", "rˈuːde ˈaras"]),
    # --- No bogus ezafe inside compound titles: نخست وزیر / رئیس جمهور / رییس جمهور ---
    ("نخست وزیر سابق رژیم صهیونیستی و رئیس اپوزیسیون رژیم اشغالگر و رئیس جمهور ایران و رییس جمهور آمریکا و دفتر نخست وزیری.", ["noxostvazˈiːre sˈɑbeqe", "rˈaiːse ˌopozisˈijone", "raʔiːsdʒomhˈuːre ˈiːrɑn", "raʔiːsdʒomhˈuːre ɑmrˈikɑ", "noxostvaziːrˈiː"]),
    # --- 42k-sentence multi-domain audit fixes: tanvin ezafe block, homograph precision, POS & OOV fixes ---
    ("شام معمولاً سبک‌تر است و این میز کاملاً گرد است و اتریش را متهم کرد و هدف ما دولت است و نه مردم ایران. حکومت مردم، برای مردم. در دوره پیامبر و دو سند اصلی و طبق معاهده و اطلاعات بسیار کمی و بستر اینترنت و واتس اپ و بوئنوس آیرس و بازار سرپوشیده و امپراتوری پارت و نهضت آزادی ایران و یوزف گوبلز و آیزنهاور و بیسمارک.", ["ʃˈɑm maʔmˈulan", "mˈiz kɑmˈelan", "mottahˈam kˈard", "nˈa mˈardome ˈiːrɑn", "mˈardom", "barˈɑje mˈardom", "doːrˈeːje", "sanˈade ʔaslˈiː", "tˈebqe", "besˈijɑr kˈamiː", "bˈastare ˈinternˌet", "vɑtsˈap", "boʔenos ʔɑjrˈes", "bˈɑzɑre sarpuːʃiːdˈeː", "ʔemperɑtuːrˈiːje pˈɑrt", "nˈehzate ɑzˈɑdiːje ˈiːrɑn", "juːzˈef ɡobˈelz", "ʔɑjzenhɑvˈer", "biːsmˈɑrk"]),
    # --- Comma decimal separator (۸,۴ / ۳,۱۴ / ۸،۴) vs thousands (۱۲,۵۰۰) vs spaced comma (۱۴۰۰، ۴) vs list (۱,۲,۳) ---
    ("رشد ۸,۴ درصدی و رشد ۸،۴ درصدی و عدد ۳,۱۴ و قیمت ۱۲,۵۰۰ تومان و در سال ۱۴۰۰، ۴ پروژه و فهرست ۱,۲,۳.", ["hˈaʃt momajjˈeze tʃahˈɑr dahˈom", "sˈeː momajjˈeze tʃˈɑhɑrdˌah sˈadom", "dˈavɑzdˌah hˈezɑro pˈɑnsad", "hˈezɑro tʃɑhˈɑrsad] [P:,] [FA:tʃahˈɑr", "jˈek] [P:,] [FA:dˈo] [P:,] [FA:sˈeː"]),
    # --- Date & clock-time ezafe after numbers (digits & words) + guards for duration/bullets/LCD ---
    ("از ۱۶ تا ۱۹ دی و ۲۲ بهمن و ۹ دی و ۲۹ بهمن و ۱۰ اکتبر و ۱۰ محرم و ساعت ۸ صبح و ۷ عصر و ۵ غروب و ۱۲ ظهر و ۳ بامداد و ساعت ۱۰ شب و ساعت ۱ صبح و از ۹ تا ۱۱ شب. سه روز در تهران و سه شب در هتل و یک صبح بهاری و سه تیر شلیک شد و ال سی دی.", ["tˈɑ nˈuːzdahe dˈej", "bˈisto dˈoje bˈahman", "nˈohe dˈej", "bˈisto nˈohe bˈahman", "dˈahe ˈoktobr", "dˈahe moharrˈam", "sˈɑʔate hˈaʃte sˈobh", "hˈafte ˈasr", "pˈandʒe qˈoruːb", "dˈavɑzdˌahe zˈohr", "sˈeːje bˈɑmdɑd", "sˈɑʔate dˈahe ʃˈab", "sˈɑʔate jˈeke sˈobh", "tˈɑ jˈɑzdahe ʃˈab", "sˈeː rˈuːz dˈar tˈehrɑn", "sˈeː ʃˈab dˈar hˈotel", "jˈek sˈobhe bahˈɑri", "sˈeː tˈir ʃˈellik ʃˈod", "ʔˈel sˈiː dˈiː"]),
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
    ("The act of using a key at the eco spa was an apt anecdote.", ["ˈækt", "ˈki", "ˈikoʊ", "ˈspɑ", "ˈæpt", "ˈænəkˌdoʊt"]),
    ("An ape and an owl opt for an icy axe in awe.", ["ˈeɪp", "ˈaʊɫ", "ˈɑpt", "ˈaɪsi", "ˈæks", "ˈɔ"]),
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
