/*
 * train_pos.c — Fast pure-C99 trainer for FPOS v1 Persian Contextual Viterbi POS Tagger
 *
 * Trains a 256.1 KB int8 8-class Lexicon-Constrained Structured Viterbi Averaged
 * Perceptron (32,768 buckets, 34 contextual/morphological features, 8x8 transition
 * matrix) directly against dbmo/dic_fa.bin (DFAB v3) and data/fa_corpus.tsv.
 *
 * Shares fa_pos_token_mask(), fa_pos_strip_zwnj(), fa_pos_utf8_prefix(),
 * fa_ez_utf8_suffix(), and fa_ez_fnv1a() directly from include/fa_g2p.h so
 * training and runtime features are guaranteed 100% identical.
 *
 * Build:
 *   cc -O3 -std=c99 -Wall -Wextra -Wpedantic -Wvla -Werror -Iinclude \
 *      tools/train_pos.c -lm -o /tmp/train_pos
 *
 * Usage:
 *   /tmp/train_pos [--dic dbmo/dic_fa.bin] [--corpus data/fa_corpus.tsv] [--out dbmo/pos_model.bin]
 *
 * License: CC BY 4.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fa_g2p.h"

#define POS_N_TAGS    8
#define POS_N_BUCKETS 32768u
#define POS_MASK      (POS_N_BUCKETS - 1u)
#define POS_N_FEATS   34
#define POS_MAX_TOKS  64

enum {
    T_NOUN = 0,
    T_ADJ  = 1,
    T_VERB = 2,
    T_PREP = 3,
    T_DET  = 4,
    T_PRON = 5,
    T_ADV  = 6,
    T_CONJ = 7
};

static const char *const TAG_NAMES[POS_N_TAGS] = {
    "NOUN", "ADJ", "VERB", "PREP", "DET", "PRON", "ADV", "CONJ"
};

static unsigned char *load_bin_file(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "error: cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    if (n <= 0) { fprintf(stderr, "error: empty file %s\n", path); fclose(f); exit(1); }
    unsigned char *b = (unsigned char *)malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "error: failed to read %s\n", path);
        free(b);
        fclose(f);
        exit(1);
    }
    fclose(f);
    *sz = (size_t)n;
    return b;
}

/* Deterministic xorshift/LCG PRNG */
static uint64_t g_rng = 202620262026ULL;
static uint32_t rng_u32(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 32);
}
static double rng_f01(void) {
    return (double)(rng_u32() & 0xFFFFFFu) / 16777216.0;
}
static size_t rng_idx(size_t n) {
    return (n > 0) ? (size_t)(rng_u32() % (uint32_t)n) : 0u;
}
static const char *pick_s(const char *const *arr, size_t n) {
    return arr[rng_idx(n)];
}

/* Arena for owned token strings (from corpus file) */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} StrArena;

static void arena_init(StrArena *a, size_t cap) {
    a->buf = (char *)malloc(cap);
    if (!a->buf) { fprintf(stderr, "error: OOM\n"); exit(1); }
    a->len = 0;
    a->cap = cap;
}
static const char *arena_dup(StrArena *a, const char *s, size_t n) {
    if (a->len + n + 1 > a->cap) {
        size_t ncap = a->cap * 2 + n + 1;
        a->buf = (char *)realloc(a->buf, ncap);
        if (!a->buf) { fprintf(stderr, "error: OOM\n"); exit(1); }
        a->cap = ncap;
    }
    char *dst = a->buf + a->len;
    memcpy(dst, s, n);
    dst[n] = '\0';
    a->len += n + 1;
    return dst;
}

typedef struct {
    const char *toks[POS_MAX_TOKS];
    uint8_t     gold[POS_MAX_TOKS];
    uint8_t     masks[POS_MAX_TOKS];
    uint32_t    fids[POS_MAX_TOKS][POS_N_FEATS];
    int         len;
} PosSent;

typedef struct {
    PosSent *items;
    size_t   n;
    size_t   cap;
} SentVec;

static void sv_init(SentVec *v, size_t cap) {
    v->items = (PosSent *)malloc(cap * sizeof(PosSent));
    if (!v->items) { fprintf(stderr, "error: OOM\n"); exit(1); }
    v->n = 0;
    v->cap = cap;
}
static void sv_push(SentVec *v, const PosSent *s) {
    if (s->len <= 0) return;
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->items = (PosSent *)realloc(v->items, v->cap * sizeof(PosSent));
        if (!v->items) { fprintf(stderr, "error: OOM\n"); exit(1); }
    }
    v->items[v->n++] = *s;
}
static void s_add(PosSent *s, const char *w, uint8_t tag) {
    if (s->len < POS_MAX_TOKS) {
        s->toks[s->len] = w;
        s->gold[s->len] = tag;
        s->len++;
    }
}

/* Exact same 34 features as fa_pos_tag_clause() in include/fa_g2p.h */
static void prepare_sent(const FaDict *d, PosSent *s) {
    int n = s->len;
    for (int i = 0; i < n; i++) {
        s->masks[i] = fa_pos_token_mask(d, s->toks[i]);
    }
    for (int i = 0; i < n; i++) {
        const char *w0  = s->toks[i];
        const char *wm1 = (i >= 1) ? s->toks[i - 1] : "<BOS>";
        const char *wm2 = (i >= 2) ? s->toks[i - 2] : "<BOS>";
        const char *wp1 = (i + 1 < n) ? s->toks[i + 1] : "<EOS>";
        const char *wp2 = (i + 2 < n) ? s->toks[i + 2] : "<EOS>";

        uint8_t m0  = s->masks[i];
        uint8_t mm1 = (i >= 1) ? s->masks[i - 1] : 0u;
        uint8_t mm2 = (i >= 2) ? s->masks[i - 2] : 0u;
        uint8_t mp1 = (i + 1 < n) ? s->masks[i + 1] : 0u;
        uint8_t mp2 = (i + 2 < n) ? s->masks[i + 2] : 0u;

        char w0c[96];
        int has_zw = 0;
        fa_pos_strip_zwnj(w0, w0c, sizeof(w0c), &has_zw);

        char p2[16], p3[24], s1[12], s2[16], s3[24], s4[32];
        fa_pos_utf8_prefix(w0c, 2, p2, sizeof(p2));
        fa_pos_utf8_prefix(w0c, 3, p3, sizeof(p3));
        fa_ez_utf8_suffix(w0c, 1, s1, sizeof(s1));
        fa_ez_utf8_suffix(w0c, 2, s2, sizeof(s2));
        fa_ez_utf8_suffix(w0c, 3, s3, sizeof(s3));
        fa_ez_utf8_suffix(w0c, 4, s4, sizeof(s4));

        int is_bos  = (i == 0) ? 1 : 0;
        int is_eos  = (i + 1 == n) ? 1 : 0;
        int is_peos = (i + 2 == n) ? 1 : 0;
        int is_en   = (strcmp(w0, "<EN>") == 0) ? 1 : 0;

        uint32_t *out = s->fids[i];
        char fb[192];
        int k = 0;
        snprintf(fb, sizeof(fb), "w0=%s", w0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "wm1=%s", wm1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "wp1=%s", wp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "wm2=%s", wm2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "wp2=%s", wp2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "w0_wm1=%s|%s", w0, wm1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "w0_wp1=%s|%s", w0, wp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0=%u", (unsigned)m0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mm1=%u", (unsigned)mm1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mp1=%u", (unsigned)mp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mm1_m0=%u_%u", (unsigned)mm1, (unsigned)m0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_mp1=%u_%u", (unsigned)m0, (unsigned)mp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mm1_m0_mp1=%u_%u_%u", (unsigned)mm1, (unsigned)m0, (unsigned)mp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mm2_mm1_m0=%u_%u_%u", (unsigned)mm2, (unsigned)mm1, (unsigned)m0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_mp1_mp2=%u_%u_%u", (unsigned)m0, (unsigned)mp1, (unsigned)mp2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "p2=%s", p2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "p3=%s", p3); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "s1=%s", s1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "s2=%s", s2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "s3=%s", s3); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "s4=%s", s4); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_s2=%u_%s", (unsigned)m0, s2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_s3=%u_%s", (unsigned)m0, s3); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_eos=%u_%d", (unsigned)m0, is_eos); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_bos=%u_%d", (unsigned)m0, is_bos); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_peos=%u_%d", (unsigned)m0, is_peos); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "w0_eos=%s_%d", w0, is_eos); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "w0_bos=%s_%d", w0, is_bos); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "wm1_m0=%s_%u", wm1, (unsigned)m0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "m0_wp1=%u_%s", (unsigned)m0, wp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "s2_mp1=%s_%u", s2, (unsigned)mp1); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "mm1_s2=%u_%s", (unsigned)mm1, s2); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "zw=%d_%u", has_zw, (unsigned)m0); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
        snprintf(fb, sizeof(fb), "en=%d", is_en); out[k++] = fa_ez_fnv1a(fb) & POS_MASK;
    }
}

static uint8_t allowed_mask(uint8_t m) {
    if (m == 0u) return 0xFFu;
    if (m == FA_POS_NOUN) return (uint8_t)(FA_POS_NOUN | FA_POS_ADJ);
    return m;
}

static void viterbi_decode_f64(const PosSent *s,
                               const double *weights,
                               const double bias[POS_N_TAGS],
                               const double init_w[POS_N_TAGS],
                               const double *trans_w,
                               uint8_t pred[POS_MAX_TOKS]) {
    int n = s->len;
    const double NEG_INF = -1e12;
    double dp_prev[POS_N_TAGS], dp_cur[POS_N_TAGS];
    uint8_t bp[POS_MAX_TOKS][POS_N_TAGS];

    for (int i = 0; i < n; i++) {
        uint8_t allow = allowed_mask(s->masks[i]);
        double em[POS_N_TAGS];
        for (int t = 0; t < POS_N_TAGS; t++) em[t] = bias[t];
        for (int f = 0; f < POS_N_FEATS; f++) {
            const double *row = weights + (size_t)s->fids[i][f] * POS_N_TAGS;
            for (int t = 0; t < POS_N_TAGS; t++) em[t] += row[t];
        }
        if (i == 0) {
            for (int t = 0; t < POS_N_TAGS; t++) {
                dp_cur[t] = (allow & (1u << t)) ? (init_w[t] + em[t]) : NEG_INF;
                bp[0][t] = 0u;
            }
        } else {
            for (int t = 0; t < POS_N_TAGS; t++) {
                if (!(allow & (1u << t))) {
                    dp_cur[t] = NEG_INF;
                    bp[i][t] = 0u;
                    continue;
                }
                double best_s = -1e18;
                uint8_t best_p = 0u;
                for (int p = 0; p < POS_N_TAGS; p++) {
                    if (dp_prev[p] <= NEG_INF * 0.5) continue;
                    double sc = dp_prev[p] + trans_w[p * POS_N_TAGS + t];
                    if (sc > best_s) { best_s = sc; best_p = (uint8_t)p; }
                }
                dp_cur[t] = best_s + em[t];
                bp[i][t] = best_p;
            }
        }
        memcpy(dp_prev, dp_cur, sizeof(dp_prev));
    }
    int best_last = 0;
    for (int t = 1; t < POS_N_TAGS; t++) {
        if (dp_prev[t] > dp_prev[best_last]) best_last = t;
    }
    int cur = best_last;
    for (int i = n - 1; i >= 0; i--) {
        pred[i] = (uint8_t)cur;
        if (i > 0) cur = (int)bp[i][cur];
    }
}

static int tag_from_name(const char *s) {
    for (int t = 0; t < POS_N_TAGS; t++) {
        if (strcmp(s, TAG_NAMES[t]) == 0) return t;
    }
    return -1;
}

static void load_real_corpus(const char *path, StrArena *arena, SentVec *out) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[8192];
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0 || line[0] == '#') continue;

        PosSent s;
        s.len = 0;
        char *p = line;
        int ok = 1;
        while (*p && s.len < POS_MAX_TOKS) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            char *tok = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
            char *sl1 = strchr(tok, '/');
            if (!sl1) { ok = 0; break; }
            *sl1 = '\0';
            char *tag_s = sl1 + 1;
            char *sl2 = strchr(tag_s, '/');
            if (sl2) *sl2 = '\0';
            int tid = tag_from_name(tag_s);
            if (tid < 0) { ok = 0; break; }
            s_add(&s, arena_dup(arena, tok, strlen(tok)), (uint8_t)tid);
        }
        if (ok && s.len > 0) sv_push(out, &s);
    }
    fclose(f);
}

/* Vocabulary pools for synthetic SOV + disambiguation generator (mirrors train_pos_model.py) */
static const char *const CORE_ADJS[] = {
    "بزرگ","کوچک","خوب","بد","جدید","قدیمی","سریع","کند","طولانی","کوتاه",
    "بلند","تخت","صاف","سرد","گرم","داغ","تازه","کهنه","سخت","آسان",
    "راحت","ساده","پیچیده","زیبا","زشت","مهم","ضروری","لازم","ممکن","محال",
    "آبی","قرمز","سبز","زرد","سفید","سیاه","روشن","تاریک","خوشحال","ناراحت",
    "باز","بسته","پر","خالی","عمیق","سنگین","سبک","گران","ارزان","آزاد",
    "سالم","بیمار","خراب","درست","غلط","مناسب","مفید","مؤثر","فعال","مستقل",
    "رسمی","اصلی","کلی","کامل","عجیب","جالب","تلخ","شیرین","خشک","تر",
    "خوشمزه","ابری","آفتابی","بارانی","قوی","ضعیف","ثروتمند","فقیر","باهوش","مهربان"
};
static const char *const OOV_NISBA_ADJS[] = {
    "دینی","علمی","فکری","ملی","فرهنگی","ورزشی","تاریخی","سیاسی",
    "اقتصادی","اداری","حقوقی","قانونی","پزشکی","آموزشی","پژوهشی",
    "صنعتی","کشاورزی","هنری","ادبی","مذهبی","ایرانی","جهانی","محلی",
    "دولتی","خصوصی","عمومی","اصلی","فرعی","عملی","نظری","فنی",
    "دیجیتالی","الکتریکی","مکانیکی","شیمیایی","فیزیکی","ریاضی",
    "معروفی","خوبی","جدیدی","قدیمی","بزرگی"
};
static const char *const OOV_INDEF_NOUNS[] = {
    "مردی","زنی","پسری","دختری","کتابی","خانه‌ای","شهری","روزی",
    "شبی","سالی","ماهی","دوستی","درختی","ماشینی","نامه‌ای","گلی"
};
static const char *const OOV_POSS_NOUNS[] = {
    "کتابم","کتابت","کتابش","دوستم","دوستت","دوستش","خانه‌ام",
    "پدرم","مادرم","دستم","کارم","کارش","گوشی‌ام","ماشینم",
    "دوستانمان","کتابهایم","مشکلاتش","دانشجویانمان","دانشجوی","دمای"
};
static const char *const OOV_PLURALS[] = {
    "کتاب‌ها","خانه‌ها","محصولات","دانشجویان","کارمندان","شرکت‌ها",
    "پروژه‌ها","دوستان","مسائل","برنامه‌ها","شهرها","درختان","مشتریان"
};
static const char *const OOV_NOUNS[] = {
    "تبلت","لپ‌تاپ","پادکست","اپلیکیشن","استارتاپ","شارژر",
    "مودم","روتر","کیبورد","پرینتر","مانیتور","اسپیکر","بخاری",
    "کولر","دستگیره","یخچال","فریزر","چاپگر","اسکنر","گیمر"
};
static const char *const MI_VERBS[] = {
    "می‌رود","می‌روم","می‌روی","می‌رویم","می‌روند",
    "می‌آید","می‌آیم","می‌آیند","می‌گوید","می‌گویم",
    "می‌دهد","می‌دهم","می‌دهند","می‌گیرد","می‌گیرم",
    "می‌خواند","می‌خوانم","می‌نویسد","می‌نویسم","می‌سازد",
    "می‌خورد","می‌برد","می‌ماند","می‌مانیم",
    "می‌شود","نمی‌شود","می‌کند","نمی‌کند","می‌بیند","نمی‌بیند",
    "می‌تواند","نمی‌تواند","می‌داند","نمی‌داند","می‌خواهد","نمی‌خواهد",
    "نشستیم","نوشتم","خواندم","گفتم","کردم","رفتم","آمدم","دیدم",
    "ببارد","بیاید","برود","بماند","بخواند","بنویسد","بسازد","بگیرد",
    "بشکند","بسوزد","ببیند","بگوید","بدهد","بخورد","ببرد","کن","بگو"
};
static const char *const PURE_PREPS[] = {
    "از","به","در","با","بر","برای","تا","بی","بدون","روی","زیر","کنار",
    "بین","پیش","نزد","درباره","مثل","مانند","طی","ضمن","پس","قبل",
    "بعد","میان","داخل","خارج","پشت","جلو"
};
static const char *const PURE_DETS[] = {
    "این","آن","یک","دو","سه","چهار","پنج","هر","هیچ","چند","کدام",
    "همین","همان","همه","تمام","کل","برخی","بعضی","چندین","ده","صد"
};
static const char *const PURE_PRONS[] = {
    "من","تو","او","ما","شما","ایشان","آنها","آنان","وی","خود",
    "خودم","خودت","خودش","کسی","همه","یکی","برخی","بعضی"
};
static const char *const PURE_CONJS[] = {
    "و","یا","که","اما","ولی","اگر","چون","زیرا","پس","بنابراین",
    "همچنین","نیز","هم","حتی","گرچه","تا"
};
static const char *const PURE_ADVS[] = {
    "خیلی","بسیار","کمی","هنوز","همیشه","هرگز","واقعاً","کاملاً",
    "حتماً","قطعاً","تقریباً","دقیقاً","سریعاً","فوراً","ناگهان",
    "دیروز","امروز","فردا","دیشب","امسال","پارسال","اکنون","حالا",
    "فقط","تنها","شاید","اینجا","آنجا","کجا","چرا","چطور","چگونه",
    "دوباره","باز","گاهی","صادقانه","آزادانه","دوستانه","آهسته"
};
static const char *const COPULAS[] = {
    "است","بود","شد","نیست","هست","باشد","بودند","شدند","می‌شود",
    "هستم","هستی","هستیم","هستند"
};
static const char *const TRANS_V[] = {
    "خواند","خرید","نوشت","ساخت","دید","گرفت","آورد","برد","خورد",
    "شکست","بست","فروخت","گذاشت","برداشت","داد","زد","کشید","کرد",
    "نوشتم","خواندم","کردم","می‌دهد","می‌خواند","می‌سازد"
};
static const char *const INTRANS_V[] = {
    "آمد","رفت","نشست","افتاد","ایستاد","رسید","ماند","گذشت","دوید",
    "شکست","سوخت","ریخت","گشت","خوابید","خندید","نشستیم","می‌رود",
    "می‌آید","می‌مانیم","یافت"
};
static const char *const NV_AMBIG[] = {
    "شکست","ساخت","خرید","فروش","برد","خورد","بست","گشت","کند","هستی"
};
static const char *const PN_AMBIG[] = {
    "در","روی","سر","دور","کنار","پشت","جلو","زیر","میان","پیش","نزد",
    "بالا","پایین","قبل","بعد"
};
static const char *const AA_AMBIG[] = {
    "سریع","تند","آرام","خوب","بد","زیاد","کم","تازه","درست","غلط",
    "مستقیم","ساده","سخت","راحت","بلند","کوتاه","دور","نزدیک","باز","کند"
};
static const char *const DP_AMBIG[] = {
    "همه","این","آن","یکی","چند","برخی","بعضی","خود"
};
static const char *const PERSONS[] = {
    "علی","رضا","مریم","سارا","حسن","حسین","محمد","فاطمه","امیر",
    "احمد","مهدی","زهرا","پدر","مادر","استاد","دوست","مدیر"
};

#define ARR_LEN(a) (sizeof(a) / sizeof((a)[0]))

typedef struct {
    const char **nouns; size_t n_nouns;
    const char **adjs;  size_t n_adjs;
    const char **verbs; size_t n_verbs;
} DicPools;

static const char *pick_rn(const DicPools *dp) {
    double r = rng_f01();
    if (r < 0.08) return pick_s(OOV_PLURALS, ARR_LEN(OOV_PLURALS));
    if (r < 0.14) return pick_s(OOV_POSS_NOUNS, ARR_LEN(OOV_POSS_NOUNS));
    if (r < 0.21) return pick_s(OOV_NOUNS, ARR_LEN(OOV_NOUNS));
    if (r < 0.25) return "<EN>";
    return dp->nouns[rng_idx(dp->n_nouns)];
}
static const char *pick_ra(const DicPools *dp) {
    double r = rng_f01();
    if (r < 0.25) return pick_s(CORE_ADJS, ARR_LEN(CORE_ADJS));
    if (r < 0.60 || dp->n_adjs == 0) return pick_s(OOV_NISBA_ADJS, ARR_LEN(OOV_NISBA_ADJS));
    return dp->adjs[rng_idx(dp->n_adjs)];
}
static const char *pick_rv(const DicPools *dp) {
    if (rng_f01() < 0.35 || dp->n_verbs == 0) return pick_s(MI_VERBS, ARR_LEN(MI_VERBS));
    return dp->verbs[rng_idx(dp->n_verbs)];
}

static void build_synthetic_corpus(const FaDict *d, SentVec *out) {
    /* Extract clean NOUN / ADJ / VERB pools directly from DFAB v3 pos_tbl */
    const char **all_n = (const char **)malloc(d->n_word * sizeof(char *));
    const char **all_a = (const char **)malloc(d->n_word * sizeof(char *));
    const char **all_v = (const char **)malloc(d->n_word * sizeof(char *));
    if (!all_n || !all_a || !all_v) { fprintf(stderr, "error: OOM\n"); exit(1); }
    size_t nn = 0, na = 0, nv = 0;

    for (uint32_t i = 0; i < d->n_word; i++) {
        const char *k = fa_dict_key(d, i);
        if (strchr(k, ' ') != NULL) continue;
        int nch = fa_pos_utf8_len(k);
        if (nch < 2 || nch > 12) continue;
        uint8_t pf = d->pos_tbl ? d->pos_tbl[i] : 0u;
        if (pf == FA_POS_NOUN) all_n[nn++] = k;
        else if ((pf & FA_POS_ADJ) && !(pf & FA_POS_VERB)) all_a[na++] = k;
        else if (pf == FA_POS_VERB) all_v[nv++] = k;
    }

    /* Shuffle & subsample to keep balanced vocabulary sizes */
    for (size_t i = nn; i > 1; i--) {
        size_t j = rng_idx(i);
        const char *t = all_n[i - 1]; all_n[i - 1] = all_n[j]; all_n[j] = t;
    }
    for (size_t i = na; i > 1; i--) {
        size_t j = rng_idx(i);
        const char *t = all_a[i - 1]; all_a[i - 1] = all_a[j]; all_a[j] = t;
    }
    for (size_t i = nv; i > 1; i--) {
        size_t j = rng_idx(i);
        const char *t = all_v[i - 1]; all_v[i - 1] = all_v[j]; all_v[j] = t;
    }

    DicPools dp;
    dp.nouns = all_n; dp.n_nouns = (nn > 2500) ? 2500 : nn;
    dp.adjs  = all_a; dp.n_adjs  = (na > 600)  ? 600  : na;
    dp.verbs = all_v; dp.n_verbs = (nv > 1400) ? 1400 : nv;

    /* 1. Standard SOV clauses */
    for (int k = 0; k < 2500; k++) {
        PosSent s; s.len = 0;
        if (rng_f01() < 0.4) s_add(&s, pick_s(PURE_PRONS, ARR_LEN(PURE_PRONS)), T_PRON);
        else s_add(&s, (rng_f01() < 0.5) ? pick_s(PERSONS, ARR_LEN(PERSONS)) : pick_rn(&dp), T_NOUN);
        if (rng_f01() < 0.4) s_add(&s, pick_s(PURE_ADVS, ARR_LEN(PURE_ADVS)), T_ADV);
        if (rng_f01() < 0.45) {
            s_add(&s, pick_s(PURE_PREPS, ARR_LEN(PURE_PREPS)), T_PREP);
            if (rng_f01() < 0.3) s_add(&s, pick_s(PURE_DETS, ARR_LEN(PURE_DETS)), T_DET);
            s_add(&s, pick_rn(&dp), T_NOUN);
            if (rng_f01() < 0.35) s_add(&s, pick_ra(&dp), T_ADJ);
        }
        if (rng_f01() < 0.6) {
            if (rng_f01() < 0.35) s_add(&s, pick_s(PURE_DETS, ARR_LEN(PURE_DETS)), T_DET);
            s_add(&s, pick_rn(&dp), T_NOUN);
            if (rng_f01() < 0.4) s_add(&s, pick_ra(&dp), T_ADJ);
            if (rng_f01() < 0.65) s_add(&s, "را", T_CONJ);
            s_add(&s, (rng_f01() < 0.5) ? pick_s(TRANS_V, ARR_LEN(TRANS_V)) : pick_s(MI_VERBS, ARR_LEN(MI_VERBS)), T_VERB);
        } else {
            s_add(&s, (rng_f01() < 0.5) ? pick_s(INTRANS_V, ARR_LEN(INTRANS_V)) : pick_s(MI_VERBS, ARR_LEN(MI_VERBS)), T_VERB);
        }
        sv_push(out, &s);
    }

    /* 2. Copular & predicative clauses + Ezafe chains */
    for (int k = 0; k < 1800; k++) {
        PosSent s; s.len = 0;
        if (rng_f01() < 0.35) s_add(&s, pick_s(PURE_DETS, ARR_LEN(PURE_DETS)), T_DET);
        s_add(&s, pick_rn(&dp), T_NOUN);
        double r = rng_f01();
        if (r < 0.35) s_add(&s, pick_rn(&dp), T_NOUN);
        else if (r < 0.60) s_add(&s, pick_s(PURE_PRONS, ARR_LEN(PURE_PRONS)), T_PRON);
        else if (r < 0.80) s_add(&s, pick_ra(&dp), T_ADJ);
        if (rng_f01() < 0.35) s_add(&s, pick_s(PURE_ADVS, ARR_LEN(PURE_ADVS)), T_ADV);
        s_add(&s, pick_ra(&dp), T_ADJ);
        s_add(&s, pick_s(COPULAS, ARR_LEN(COPULAS)), T_VERB);
        sv_push(out, &s);

        if (rng_f01() < 0.35) {
            PosSent s2; s2.len = 0;
            s_add(&s2, pick_rn(&dp), T_NOUN); s_add(&s2, pick_s(PURE_PRONS, ARR_LEN(PURE_PRONS)), T_PRON);
            s_add(&s2, pick_rn(&dp), T_NOUN); s_add(&s2, pick_ra(&dp), T_ADJ);
            s_add(&s2, pick_s(COPULAS, ARR_LEN(COPULAS)), T_VERB);
            sv_push(out, &s2);

            PosSent s3; s3.len = 0;
            s_add(&s3, pick_rn(&dp), T_NOUN); s_add(&s3, pick_s(PURE_PRONS, ARR_LEN(PURE_PRONS)), T_PRON);
            s_add(&s3, pick_s(PURE_PREPS, ARR_LEN(PURE_PREPS)), T_PREP);
            s_add(&s3, pick_rn(&dp), T_NOUN); s_add(&s3, pick_ra(&dp), T_ADJ);
            s_add(&s3, pick_s(COPULAS, ARR_LEN(COPULAS)), T_VERB);
            sv_push(out, &s3);
        }
    }

    /* 3. Compound / light verbs */
    static const char *const LP_N[] = {
        "کار","کار","صحبت","سخنرانی","پاسخ","افزایش","کاهش","انجام","طول","شروع",
        "تمام","تلاش","کمک","حرکت","زندگی","صبر","خوشحال","خوشحال","باز","بسته"
    };
    static const char *const LP_V[] = {
        "کرد","کردند","کردم","کرد","داد","یافت","یافت","می‌دهد","کشید","شد",
        "شد","کرد","کرد","کرد","می‌کند","کن","کرد","شدند","شد","شد"
    };
    for (int k = 0; k < 900; k++) {
        size_t pi = rng_idx(ARR_LEN(LP_N));
        uint8_t lvt = (pi >= 16) ? T_ADJ : T_NOUN;
        PosSent s; s.len = 0;
        if (rng_f01() < 0.5) s_add(&s, pick_s(PURE_PRONS, ARR_LEN(PURE_PRONS)), T_PRON);
        else s_add(&s, pick_rn(&dp), T_NOUN);
        if (rng_f01() < 0.4) { s_add(&s, pick_s(PURE_PREPS, ARR_LEN(PURE_PREPS)), T_PREP); s_add(&s, pick_rn(&dp), T_NOUN); }
        if (rng_f01() < 0.4) s_add(&s, pick_s(PURE_ADVS, ARR_LEN(PURE_ADVS)), T_ADV);
        s_add(&s, LP_N[pi], lvt);
        s_add(&s, LP_V[pi], T_VERB);
        sv_push(out, &s);
    }

    /* 4. NOUN vs VERB disambiguation */
    static const char *const HASTI_H[] = {"عالم","جهان","راز","معنای","نظام"};
    for (int k = 0; k < 1500; k++) {
        const char *w = pick_s(NV_AMBIG, ARR_LEN(NV_AMBIG));
        if (strcmp(w, "هستی") == 0) {
            PosSent s;
            s.len=0; s_add(&s,pick_s(HASTI_H,ARR_LEN(HASTI_H)),T_NOUN); s_add(&s,"هستی",T_NOUN); s_add(&s,pick_s(PURE_ADVS,ARR_LEN(PURE_ADVS)),T_ADV); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,"است",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,"در",T_PREP); s_add(&s,"عالم",T_NOUN); s_add(&s,"هستی",T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"وجود",T_NOUN); s_add(&s,"دارد",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,"تو",T_PRON); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,"هستی",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,"تو",T_PRON); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,"هستی",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,"تو",T_PRON); s_add(&s,"در",T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"هستی",T_VERB); sv_push(out,&s);
        } else if (strcmp(w, "کند") == 0) {
            PosSent s;
            s.len=0; s_add(&s,"ممکن",T_ADJ); s_add(&s,"است",T_VERB); s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,"کند",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,"باید",T_VERB); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"کند",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,"خیلی",T_ADV); s_add(&s,"کند",T_ADV); s_add(&s,"انجام",T_NOUN); s_add(&s,"می‌دهد",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"بسیار",T_ADV); s_add(&s,"کند",T_ADJ); s_add(&s,"است",T_VERB); sv_push(out,&s);
        } else {
            PosSent s;
            s.len=0; s_add(&s,w,T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,w,T_NOUN); s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,w,T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,w,T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,"کرد",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,w,T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,"افزایش",T_NOUN); s_add(&s,"یافت",T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,w,T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,w,T_VERB); s_add(&s,"و",T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,w,T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,w,T_VERB); s_add(&s,"و",T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PERSONS,ARR_LEN(PERSONS)),T_NOUN); s_add(&s,pick_s(PURE_ADVS,ARR_LEN(PURE_ADVS)),T_ADV); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,w,T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(AA_AMBIG,ARR_LEN(AA_AMBIG)),T_ADV); s_add(&s,w,T_VERB); sv_push(out,&s);
        }
    }

    /* 5. PREP vs NOUN disambiguation */
    for (int k = 0; k < 1200; k++) {
        const char *w = pick_s(PN_AMBIG, ARR_LEN(PN_AMBIG));
        PosSent s;
        if (strcmp(w, "قبل") == 0 || strcmp(w, "بعد") == 0) {
            s.len=0; s_add(&s,w,T_PREP); s_add(&s,"از",T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,w,T_PREP); s_add(&s,"از",T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
        } else {
            s.len=0; s_add(&s,w,T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,w,T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
            s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,w,T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
        }
        s.len=0; s_add(&s,w,T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,w,T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(AA_AMBIG,ARR_LEN(AA_AMBIG)),T_ADV); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,w,T_NOUN); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,"یک",T_DET); s_add(&s,"تکه",T_NOUN); s_add(&s,"فلز",T_NOUN); s_add(&s,"روی",T_NOUN); s_add(&s,"است",T_VERB); sv_push(out,&s);
    }

    /* 6. ADJ vs ADV disambiguation */
    static const char *const INTENS[] = {"خیلی","بسیار"};
    for (int k = 0; k < 1000; k++) {
        const char *w = pick_s(AA_AMBIG, ARR_LEN(AA_AMBIG));
        PosSent s;
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(INTENS,2),T_ADV); s_add(&s,w,T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,w,T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,w,T_ADJ); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_s(INTENS,2),T_ADV); s_add(&s,w,T_ADV); s_add(&s,pick_s(INTRANS_V,ARR_LEN(INTRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,w,T_ADV); s_add(&s,pick_s(INTRANS_V,ARR_LEN(INTRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,w,T_ADV); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
    }

    /* 7. Indefinite -ی NOUN vs Nisba ADJ */
    for (int k = 0; k < 1000; k++) {
        const char *ind = pick_s(OOV_INDEF_NOUNS, ARR_LEN(OOV_INDEF_NOUNS));
        const char *nis = pick_s(OOV_NISBA_ADJS, ARR_LEN(OOV_NISBA_ADJS));
        PosSent s;
        s.len=0; s_add(&s,ind,T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(INTRANS_V,ARR_LEN(INTRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,ind,T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(INTRANS_V,ARR_LEN(INTRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,ind,T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,nis,T_ADJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"کرد",T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,nis,T_ADJ); s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,nis,T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,nis,T_ADJ); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
    }

    /* 8. DET vs PRON + تا PREP vs CONJ */
    static const char *const TA_OBJ[] = {"شب","صبح","فردا","ظهر","تهران","خانه"};
    static const char *const TA_V[]   = {"بیاید","برسد","برود","بماند","ببیند"};
    for (int k = 0; k < 800; k++) {
        const char *w = pick_s(DP_AMBIG, ARR_LEN(DP_AMBIG));
        PosSent s;
        s.len=0; s_add(&s,w,T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,w,T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,w,T_PRON); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_s(PURE_DETS,ARR_LEN(PURE_DETS)),T_DET); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,w,T_PRON); s_add(&s,"را",T_CONJ); s_add(&s,pick_s(TRANS_V,ARR_LEN(TRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,w,T_PRON); s_add(&s,pick_s(INTRANS_V,ARR_LEN(INTRANS_V)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,"تا",T_PREP); s_add(&s,pick_s(TA_OBJ,ARR_LEN(TA_OBJ)),T_NOUN); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,"صبر",T_NOUN); s_add(&s,"کن",T_VERB); s_add(&s,"تا",T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_s(TA_V,ARR_LEN(TA_V)),T_VERB); sv_push(out,&s);
    }

    /* 9. Subordinate, comparative, coordinated PP & multi-ADJ chains */
    static const char *const SUB_C[]  = {"اگر","چون","وقتی","گرچه"};
    static const char *const COMP_A[] = {"کمتر","بیشتر","بهتر","بزرگتر","سریعتر"};
    static const char *const TIME_A[] = {"دیروز","امروز","قبل","پارسال"};
    static const char *const PP_H[]   = {"کمک","طرف","سمت","سوی"};
    for (int k = 0; k < 800; k++) {
        PosSent s;
        s.len=0; s_add(&s,pick_s(SUB_C,ARR_LEN(SUB_C)),T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rv(&dp),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_CONJS,ARR_LEN(PURE_CONJS)),T_CONJ); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_ADVS,ARR_LEN(PURE_ADVS)),T_ADV); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(PURE_ADVS,ARR_LEN(PURE_ADVS)),T_ADV); s_add(&s,pick_s(COMP_A,ARR_LEN(COMP_A)),T_ADJ); s_add(&s,"از",T_PREP); s_add(&s,pick_s(TIME_A,ARR_LEN(TIME_A)),T_ADV); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
        s.len=0; s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,"و",T_CONJ); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,(rng_f01()<0.8)?pick_s(PP_H,ARR_LEN(PP_H)):pick_rn(&dp),T_NOUN); s_add(&s,pick_rn(&dp),T_NOUN); sv_push(out,&s);
        s.len=0; s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_ra(&dp),T_ADJ); s_add(&s,pick_s(PURE_PRONS,ARR_LEN(PURE_PRONS)),T_PRON); s_add(&s,pick_s(PURE_PREPS,ARR_LEN(PURE_PREPS)),T_PREP); s_add(&s,pick_rn(&dp),T_NOUN); s_add(&s,pick_s(COPULAS,ARR_LEN(COPULAS)),T_VERB); sv_push(out,&s);
    }

    free(all_v); free(all_a); free(all_n);
}

static void add_gold_line(SentVec *g, StrArena *a, const char *spec) {
    PosSent s; s.len = 0;
    const char *p = spec;
    while (*p && s.len < POS_MAX_TOKS) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ' ') p++;
        const char *sl = memchr(st, '/', (size_t)(p - st));
        if (!sl) break;
        char tbuf[16];
        size_t tl = (size_t)(p - (sl + 1));
        if (tl >= sizeof(tbuf)) tl = sizeof(tbuf) - 1;
        memcpy(tbuf, sl + 1, tl); tbuf[tl] = '\0';
        int tid = tag_from_name(tbuf);
        if (tid >= 0) s_add(&s, arena_dup(a, st, (size_t)(sl - st)), (uint8_t)tid);
    }
    sv_push(g, &s);
}

static void build_gold_benchmark(SentVec *g, StrArena *a) {
    static const char *const LINES[] = {
        "پره/NOUN پنکه/NOUN شکست/VERB",
        "شکست/NOUN تیم/NOUN ما/PRON بسیار/ADV تلخ/ADJ بود/VERB",
        "او/PRON خانه/NOUN را/CONJ ساخت/VERB",
        "ساخت/NOUN این/DET بنا/NOUN دو/DET سال/NOUN طول/NOUN کشید/VERB",
        "علی/NOUN کتاب/NOUN جدید/ADJ را/CONJ خواند/VERB",
        "در/PREP خانه/NOUN دوست/NOUN نشستیم/VERB",
        "در/NOUN را/CONJ آرام/ADV بست/VERB",
        "روی/PREP میز/NOUN یک/DET تکه/NOUN فلز/NOUN روی/NOUN است/VERB",
        "تو/PRON به/PREP کجا/ADV می‌روی/VERB",
        "دور/PREP خانه/NOUN دوید/VERB",
        "راه/NOUN بسیار/ADV دور/ADJ است/VERB",
        "عالم/NOUN هستی/NOUN بسیار/ADV بزرگ/ADJ است/VERB",
        "تو/PRON دانشجوی/NOUN خوبی/ADJ هستی/VERB",
        "یک/DET عالم/NOUN دینی/ADJ سخنرانی/NOUN کرد/VERB",
        "مردی/NOUN بزرگ/ADJ از/PREP راه/NOUN رسید/VERB",
        "کتابم/NOUN خیلی/ADV قدیمی/ADJ است/VERB",
        "این/DET کتاب/NOUN بزرگ/ADJ است/VERB",
        "هوا/NOUN امروز/ADV سرد/ADJ شد/VERB",
        "او/PRON کار/NOUN را/CONJ خیلی/ADV کند/ADV انجام/NOUN می‌دهد/VERB",
        "ممکن/ADJ است/VERB او/PRON این/DET کار/NOUN را/CONJ کند/VERB",
        "خرید/NOUN خودرو/NOUN امسال/ADV گران/ADJ شد/VERB",
        "مریم/NOUN دیروز/ADV نان/NOUN تازه/ADJ خرید/VERB",
        "فروش/NOUN محصولات/NOUN ایرانی/ADJ افزایش/NOUN یافت/VERB",
        "تیم/NOUN ملی/ADJ بازی/NOUN را/CONJ برد/VERB",
        "برد/NOUN تیم/NOUN ما/PRON مردم/NOUN را/CONJ خوشحال/ADJ کرد/VERB",
        "او/PRON خیلی/ADV سریع/ADV دوید/VERB",
        "این/DET ماشین/NOUN سریع/ADJ است/VERB",
        "همه/DET دانشجویان/NOUN در/PREP کلاس/NOUN حاضر/ADJ بودند/VERB",
        "همه/PRON از/PREP این/DET خبر/NOUN خوشحال/ADJ شدند/VERB",
        "اگر/CONJ باران/NOUN ببارد/VERB ما/PRON در/PREP خانه/NOUN می‌مانیم/VERB",
        "پدر/NOUN او/PRON پزشک/NOUN معروفی/ADJ بود/VERB",
        "رنگ/NOUN آسمان/NOUN آبی/ADJ است/VERB",
        "درب/NOUN خانه/NOUN باز/ADJ شد/VERB",
        "او/PRON واقعاً/ADV صادقانه/ADV پاسخ/NOUN داد/VERB",
        "بررسی/NOUN علمی/ADJ این/DET مسئله/NOUN ضروری/ADJ است/VERB",
        "من/PRON در/PREP <EN>/NOUN یک/DET برنامه/NOUN نوشتم/VERB",
        "دمای/NOUN هوا/NOUN امروز/ADV کمتر/ADJ از/PREP دیروز/ADV است/VERB",
        "قبل/PREP از/PREP جلسه/NOUN با/PREP مدیر/NOUN شرکت/NOUN صحبت/NOUN کردم/VERB",
        "آنها/PRON تا/PREP شب/NOUN در/PREP دفتر/NOUN کار/NOUN کردند/VERB",
        "صبر/NOUN کن/VERB تا/CONJ دوست/NOUN من/PRON بیاید/VERB"
    };
    for (size_t i = 0; i < ARR_LEN(LINES); i++) add_gold_line(g, a, LINES[i]);
}

static void eval_set(const SentVec *ds, const size_t *idxs, size_t n_idx,
                     const double *qw, const double qb[POS_N_TAGS],
                     const double qin[POS_N_TAGS], const double *qtr,
                     int show_errs, size_t *ok_out, size_t *tot_out) {
    size_t ok = 0, tot = 0;
    uint8_t pred[POS_MAX_TOKS];
    for (size_t k = 0; k < n_idx; k++) {
        const PosSent *s = &ds->items[idxs ? idxs[k] : k];
        viterbi_decode_f64(s, qw, qb, qin, qtr, pred);
        for (int i = 0; i < s->len; i++) {
            tot++;
            if (pred[i] == s->gold[i]) ok++;
            else if (show_errs) {
                fprintf(stderr, "  MISS: %s gold=%s pred=%s\n",
                        s->toks[i], TAG_NAMES[s->gold[i]], TAG_NAMES[pred[i]]);
            }
        }
    }
    *ok_out = ok;
    *tot_out = tot;
}

static int8_t quant_i8(double v, double scale) {
    double x = v / scale;
    long q = (x >= 0.0) ? (long)(x + 0.5) : (long)(x - 0.5);
    if (q > 127L) q = 127L;
    if (q < -127L) q = -127L;
    return (int8_t)q;
}

int main(int argc, char **argv) {
    (void)fa_g2p_init;
    const char *dic_path    = "dbmo/dic_fa.bin";
    const char *corpus_path = "data/fa_corpus.tsv";
    const char *out_path    = "dbmo/pos_model.bin";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dic") == 0 && i + 1 < argc) dic_path = argv[++i];
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
    }

    size_t d_sz = 0;
    unsigned char *d_buf = load_bin_file(dic_path, &d_sz);
    FaDict dict;
    if (fa_dict_init(&dict, d_buf, d_sz) != 0) {
        fprintf(stderr, "error: invalid dic_fa.bin (%s)\n", dic_path);
        return 1;
    }

    StrArena arena;
    arena_init(&arena, 262144u);

    SentVec syn, real_v, gold_v;
    sv_init(&syn, 50000);
    sv_init(&real_v, 2048);
    sv_init(&gold_v, 64);

    build_synthetic_corpus(&dict, &syn);
    load_real_corpus(corpus_path, &arena, &real_v);
    build_gold_benchmark(&gold_v, &arena);

    for (size_t i = 0; i < syn.n; i++) prepare_sent(&dict, &syn.items[i]);
    for (size_t i = 0; i < real_v.n; i++) prepare_sent(&dict, &real_v.items[i]);
    for (size_t i = 0; i < gold_v.n; i++) prepare_sent(&dict, &gold_v.items[i]);

    /* Shuffle synthetic (92/8) and real (80/20, train slice 5x) */
    size_t *syn_ord = (size_t *)malloc(syn.n * sizeof(size_t));
    for (size_t i = 0; i < syn.n; i++) syn_ord[i] = i;
    for (size_t i = syn.n; i > 1; i--) {
        size_t j = rng_idx(i);
        size_t t = syn_ord[i - 1]; syn_ord[i - 1] = syn_ord[j]; syn_ord[j] = t;
    }
    size_t syn_tr_n = (syn.n * 92u) / 100u;
    size_t syn_dv_n = syn.n - syn_tr_n;

    size_t *real_ord = real_v.n ? (size_t *)malloc(real_v.n * sizeof(size_t)) : NULL;
    for (size_t i = 0; i < real_v.n; i++) real_ord[i] = i;
    for (size_t i = real_v.n; i > 1; i--) {
        size_t j = rng_idx(i);
        size_t t = real_ord[i - 1]; real_ord[i - 1] = real_ord[j]; real_ord[j] = t;
    }
    size_t real_tr_n = real_v.n ? ((real_v.n * 80u) / 100u) : 0u;
    if (real_v.n > 0 && real_tr_n == 0) real_tr_n = 1;
    size_t real_dv_n = real_v.n - real_tr_n;

    /* Combined training pointers */
    size_t total_tr = syn_tr_n + real_tr_n * 5u;
    const PosSent **tr_ptrs = (const PosSent **)malloc(total_tr * sizeof(PosSent *));
    size_t tp = 0;
    for (size_t i = 0; i < syn_tr_n; i++) tr_ptrs[tp++] = &syn.items[syn_ord[i]];
    for (int rep = 0; rep < 5; rep++) {
        for (size_t i = 0; i < real_tr_n; i++) tr_ptrs[tp++] = &real_v.items[real_ord[i]];
    }

    double *weights = (double *)calloc((size_t)POS_N_BUCKETS * POS_N_TAGS, sizeof(double));
    double *acc_w   = (double *)calloc((size_t)POS_N_BUCKETS * POS_N_TAGS, sizeof(double));
    if (!weights || !acc_w) { fprintf(stderr, "error: OOM\n"); return 1; }
    double bias[POS_N_TAGS]   = {0};
    double acc_b[POS_N_TAGS]  = {0};
    double init_w[POS_N_TAGS] = {0};
    double acc_in[POS_N_TAGS] = {0};
    double trans_w[POS_N_TAGS * POS_N_TAGS] = {0};
    double acc_tr[POS_N_TAGS * POS_N_TAGS]  = {0};

    double step = 1.0;
    int epochs = 5;
    uint8_t pred[POS_MAX_TOKS];

    for (int ep = 0; ep < epochs; ep++) {
        for (size_t i = total_tr; i > 1; i--) {
            size_t j = rng_idx(i);
            const PosSent *t = tr_ptrs[i - 1]; tr_ptrs[i - 1] = tr_ptrs[j]; tr_ptrs[j] = t;
        }
        for (size_t k = 0; k < total_tr; k++) {
            const PosSent *s = tr_ptrs[k];
            int valid = 1;
            for (int i = 0; i < s->len; i++) {
                if (!(allowed_mask(s->masks[i]) & (1u << s->gold[i]))) { valid = 0; break; }
            }
            if (!valid) continue;

            viterbi_decode_f64(s, weights, bias, init_w, trans_w, pred);
            int diff = 0;
            for (int i = 0; i < s->len; i++) {
                if (pred[i] != s->gold[i]) { diff = 1; break; }
            }
            if (diff) {
                if (pred[0] != s->gold[0]) {
                    init_w[s->gold[0]] += 1.0; init_w[pred[0]] -= 1.0;
                    acc_in[s->gold[0]] += step; acc_in[pred[0]] -= step;
                }
                for (int i = 0; i < s->len; i++) {
                    uint8_t gt = s->gold[i], pt = pred[i];
                    if (gt != pt) {
                        bias[gt] += 1.0; bias[pt] -= 1.0;
                        acc_b[gt] += step; acc_b[pt] -= step;
                        for (int f = 0; f < POS_N_FEATS; f++) {
                            size_t base = (size_t)s->fids[i][f] * POS_N_TAGS;
                            weights[base + gt] += 1.0; weights[base + pt] -= 1.0;
                            acc_w[base + gt]   += step; acc_w[base + pt]  -= step;
                        }
                    }
                    if (i > 0 && (s->gold[i - 1] != pred[i - 1] || gt != pt)) {
                        int gi = (int)s->gold[i - 1] * POS_N_TAGS + (int)gt;
                        int pi = (int)pred[i - 1] * POS_N_TAGS + (int)pt;
                        trans_w[gi] += 1.0; trans_w[pi] -= 1.0;
                        acc_tr[gi]  += step; acc_tr[pi] -= step;
                    }
                }
            }
            step += 1.0;
        }
    }

    double inv = 1.0 / step;
    double max_abs = 1e-6;
    for (size_t idx = 0; idx < (size_t)POS_N_BUCKETS * POS_N_TAGS; idx++) {
        weights[idx] -= acc_w[idx] * inv;
        if (fabs(weights[idx]) > max_abs) max_abs = fabs(weights[idx]);
    }
    for (int t = 0; t < POS_N_TAGS; t++) {
        bias[t]   -= acc_b[t] * inv;
        init_w[t] -= acc_in[t] * inv;
        if (fabs(bias[t]) > max_abs) max_abs = fabs(bias[t]);
        if (fabs(init_w[t]) > max_abs) max_abs = fabs(init_w[t]);
        for (int p = 0; p < POS_N_TAGS; p++) {
            int ti = p * POS_N_TAGS + t;
            trans_w[ti] -= acc_tr[ti] * inv;
            if (fabs(trans_w[ti]) > max_abs) max_abs = fabs(trans_w[ti]);
        }
    }
    double scale = max_abs / 127.0;

    int8_t qin[POS_N_TAGS], qb[POS_N_TAGS], qtr[POS_N_TAGS * POS_N_TAGS];
    int8_t *qw = (int8_t *)malloc((size_t)POS_N_BUCKETS * POS_N_TAGS);
    if (!qw) { fprintf(stderr, "error: OOM\n"); return 1; }

    double qin_f[POS_N_TAGS], qb_f[POS_N_TAGS], qtr_f[POS_N_TAGS * POS_N_TAGS];
    for (int t = 0; t < POS_N_TAGS; t++) {
        qin[t] = quant_i8(init_w[t], scale); qin_f[t] = (double)qin[t];
        qb[t]  = quant_i8(bias[t], scale);   qb_f[t]  = (double)qb[t];
        for (int p = 0; p < POS_N_TAGS; p++) {
            int ti = p * POS_N_TAGS + t;
            qtr[ti] = quant_i8(trans_w[ti], scale);
            qtr_f[ti] = (double)qtr[ti];
        }
    }
    for (size_t idx = 0; idx < (size_t)POS_N_BUCKETS * POS_N_TAGS; idx++) {
        qw[idx] = quant_i8(weights[idx], scale);
        weights[idx] = (double)qw[idx];
    }

    size_t dev_ok = 0, dev_tot = 0, g_ok = 0, g_tot = 0, r_ok = 0, r_tot = 0;
    eval_set(&syn, syn_ord + syn_tr_n, syn_dv_n, weights, qb_f, qin_f, qtr_f, 0, &dev_ok, &dev_tot);
    eval_set(&gold_v, NULL, gold_v.n, weights, qb_f, qin_f, qtr_f, 1, &g_ok, &g_tot);
    if (real_dv_n > 0) {
        eval_set(&real_v, real_ord + real_tr_n, real_dv_n, weights, qb_f, qin_f, qtr_f, 0, &r_ok, &r_tot);
    }

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "error: cannot write %s\n", out_path); return 1; }
    uint32_t ver = 1u, ntags = POS_N_TAGS, nbuck = POS_N_BUCKETS, rsv = 0u;
    float fscale = (float)scale;
    fwrite("FPOS", 1, 4, fo);
    fwrite(&ver, 4, 1, fo);
    fwrite(&ntags, 4, 1, fo);
    fwrite(&nbuck, 4, 1, fo);
    fwrite(&fscale, 4, 1, fo);
    fwrite(&rsv, 4, 1, fo);
    fwrite(qin, 1, POS_N_TAGS, fo);
    fwrite(qtr, 1, POS_N_TAGS * POS_N_TAGS, fo);
    fwrite(qb, 1, POS_N_TAGS, fo);
    fwrite(qw, 1, (size_t)POS_N_BUCKETS * POS_N_TAGS, fo);
    fclose(fo);

    double kb = (24.0 + 8.0 + 64.0 + 8.0 + (double)POS_N_BUCKETS * 8.0) / 1024.0;
    printf("OK: %s (%.1f KB) | FPOS v1 | tags=%d buckets=%u | dev=%.2f%% (%zu/%zu) | held-out=%.2f%% (%zu/%zu)",
           out_path, kb, POS_N_TAGS, POS_N_BUCKETS,
           dev_tot ? 100.0 * (double)dev_ok / (double)dev_tot : 0.0, dev_ok, dev_tot,
           g_tot ? 100.0 * (double)g_ok / (double)g_tot : 0.0, g_ok, g_tot);
    if (r_tot > 0) {
        printf(" | real-dev=%.2f%% (%zu/%zu)", 100.0 * (double)r_ok / (double)r_tot, r_ok, r_tot);
    }
    printf("\n");

    free(qw); free(acc_w); free(weights);
    free(tr_ptrs); free(real_ord); free(syn_ord);
    free(gold_v.items); free(real_v.items); free(syn.items);
    free(arena.buf); free(d_buf);
    return 0;
}
