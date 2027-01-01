/* fa_g2p.h -- Standalone Zero-Dependency Persian Normalizer & IPA G2P (Pure C99)
 * Runtime data tables (all loaded externally):
 *   dic_fa.bin     (DFAB v2: flat Persian dictionary + merged homograph bigrams)
 *   latin_dic.bin  (LDIC v1: exact & lowercase Latin-to-Persian dictionary)
 *   homograph.bin  (FHOM v2: homograph entries, cues, lexicon, Bloom filter)
 *   fa_rules.bin   (FG2P v2: all numbers, currencies, honorifics, symbols, Latin rules,
 *                   prefixes, clitics, and post-IPA replacements)
 */
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "en_g2p.h"

/* ============================================================
 * بخش ۰: موتور رفع ابهام هم‌نگارهٔ فارسی (ادغام‌شده از fa_homograph.h)
 * ============================================================ */
/* fa_homograph.h -- Pure C99 FHOM v2 Persian Homograph Disambiguator
 * Layer 2 (Syntactic/SOV Rules) + Layer 3 (Sentence Cue Voting)
 * Zero hardcoded cues, homograph tables, Bloom tables, or Persian lexical word lists.
 * All data is loaded at runtime from homograph.bin (FHOM v2).
 */


/* 1-byte Persian POS bitmask (DFAB v3 + FHOM v3 + FEZF v1) */
#define FA_POS_NOUN  0x01u
#define FA_POS_ADJ   0x02u
#define FA_POS_VERB  0x04u
#define FA_POS_PREP  0x08u
#define FA_POS_DET   0x10u
#define FA_POS_PRON  0x20u
#define FA_POS_ADV   0x40u
#define FA_POS_CONJ  0x80u

typedef struct FaDict FaDict;
typedef struct FaPosModel FaPosModel;
static inline uint8_t fa_dict_pos(const FaDict *d, const char *key);
static void fa_pos_tag_clause(const FaPosModel *pm, const FaDict *d,
                              const char *const *toks, size_t n, uint8_t *out_pos);

#define FA_HOMO_NONE   255u
#define FA_HOMO_NO_CUE 0xFFFFu
enum { FA_HOMO_MAX_CW = 256 };

typedef struct {
    const char     *pool;
    uint32_t        pool_size;
    uint32_t        version;     /* 2 or 3 */
    uint32_t        ent_stride;  /* 36 for v2, 60 for v3 */
    uint32_t        n_cues;
    uint32_t        n_entries;
    uint32_t        n_lex;
    const uint32_t *cue_offs;
    const uint8_t  *entries_raw;
    const uint8_t  *lex_raw;
    const uint8_t  *bloom;
    int             loaded;
} FaHomograph;

static inline uint32_t fa_fh_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint16_t fa_fh_rd16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline const char *fa_fh_pool_str(const FaHomograph *hb, uint32_t off) {
    if (!hb || !hb->loaded || off == 0xFFFFFFFFu || off >= hb->pool_size) return NULL;
    return hb->pool + off;
}

static int fa_homograph_init(FaHomograph *hb, const uint8_t *buf, size_t sz) {
    memset(hb, 0, sizeof(*hb));
    if (!buf || sz < 40u) return -1;
    if (memcmp(buf, "FHOM", 4) != 0) return -2;
    uint32_t ver = fa_fh_rd32(buf + 4u);
    if (ver != 2u && ver != 3u) return -3;
    uint32_t stride = (ver == 3u) ? 60u : 36u;

    uint32_t n_cues      = fa_fh_rd32(buf + 8u);
    uint32_t n_entries   = fa_fh_rd32(buf + 12u);
    uint32_t n_lex       = fa_fh_rd32(buf + 16u);
    uint32_t cues_off    = fa_fh_rd32(buf + 20u);
    uint32_t entries_off = fa_fh_rd32(buf + 24u);
    uint32_t lex_off     = fa_fh_rd32(buf + 28u);
    uint32_t bloom_off   = fa_fh_rd32(buf + 32u);
    uint32_t pool_off    = fa_fh_rd32(buf + 36u);

    if ((size_t)cues_off + (size_t)n_cues * 4u > sz) return -4;
    if ((size_t)entries_off + (size_t)n_entries * (size_t)stride > sz) return -5;
    if ((size_t)lex_off + (size_t)n_lex * 12u > sz) return -6;
    if ((size_t)bloom_off + 512u > sz) return -7;
    if ((size_t)pool_off > sz) return -8;

    hb->version     = ver;
    hb->ent_stride  = stride;
    hb->n_cues      = n_cues;
    hb->n_entries   = n_entries;
    hb->n_lex       = n_lex;
    hb->cue_offs    = (const uint32_t *)(const void *)(buf + cues_off);
    hb->entries_raw = buf + entries_off;
    hb->lex_raw     = buf + lex_off;
    hb->bloom       = buf + bloom_off;
    hb->pool        = (const char *)(buf + pool_off);
    hb->pool_size   = (uint32_t)(sz - (size_t)pool_off);
    hb->loaded      = 1;
    return 0;
}

static const char *fa_fh_lex_find(const FaHomograph *hb, const char *name) {
    if (!hb || !hb->loaded || !name || hb->n_lex == 0) return NULL;
    uint32_t lo = 0, hi = hb->n_lex;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *rec = hb->lex_raw + (size_t)mid * 12u;
        const char *k = fa_fh_pool_str(hb, fa_fh_rd32(rec));
        if (!k) break;
        int cmp = strcmp(k, name);
        if (cmp == 0) return fa_fh_pool_str(hb, fa_fh_rd32(rec + 4u));
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static uint32_t fa_fh_lex_u32(const FaHomograph *hb, const char *name, uint32_t fallback) {
    const char *v = fa_fh_lex_find(hb, name);
    return (v && *v) ? (uint32_t)strtoul(v, NULL, 10) : fallback;
}

static inline const char *fa_fh_cue_str(const FaHomograph *hb, uint32_t cue_id) {
    if (!hb || !hb->loaded || cue_id >= hb->n_cues) return "";
    const char *s = fa_fh_pool_str(hb, hb->cue_offs[cue_id]);
    return s ? s : "";
}

static inline int fa_hm_is_diac(const unsigned char *s) {
    return (s[0] == 0xD9 && s[1] >= 0x8B && s[1] <= 0x92);
}

static inline int fa_hm_is_zwnj(const unsigned char *s) {
    return (s[0] == 0xE2 && s[1] == 0x80 && s[2] == 0x8C);
}

static size_t fa_hm_clean_token(const char *src, size_t len, char *dst, size_t cap) {
    size_t w = 0, i = 0;
    while (i < len) {
        const unsigned char *u = (const unsigned char *)(src + i);
        if (i + 2 <= len && fa_hm_is_diac(u)) { i += 2; continue; }
        if (i + 3 <= len && fa_hm_is_zwnj(u)) { i += 3; continue; }
        /* U+E003 (تنوین اً) -> الف تا سرنخ‌هایی مثل «قبلا/واقعا/حتما/کاملا» تطبیق بخورند */
        if (i + 3 <= len && u[0] == 0xEE && u[1] == 0x80 && u[2] == 0x83) {
            if (w + 2 < cap) { dst[w++] = '\xD8'; dst[w++] = '\xA7'; }
            i += 3;
            continue;
        }
        /* U+E004 (کسرهٔ اضافه)، U+E005 (لاتین قدیمی)، U+E009 (لاتین استریم) */
        if (i + 3 <= len && u[0] == 0xEE && u[1] == 0x80 &&
            (u[2] == 0x84 || u[2] == 0x85 || u[2] == 0x89)) { i += 3; continue; }
        /* همسان‌سازی همزه و تاء مربوطه با سرنخ‌ها (أ/إ->ا، ؤ->و، ة->ه، ء->حذف) */
        if (i + 2 <= len && u[0] == 0xD8) {
            if (u[1] == 0xA1) { i += 2; continue; } /* ء */
            if (u[1] == 0xA3 || u[1] == 0xA5) { /* أ إ -> ا */
                if (w + 2 < cap) { dst[w++] = '\xD8'; dst[w++] = '\xA7'; }
                i += 2; continue;
            }
            if (u[1] == 0xA4) { /* ؤ -> و */
                if (w + 2 < cap) { dst[w++] = '\xD9'; dst[w++] = '\x88'; }
                i += 2; continue;
            }
            if (u[1] == 0xA9) { /* ة -> ه */
                if (w + 2 < cap) { dst[w++] = '\xD9'; dst[w++] = '\x87'; }
                i += 2; continue;
            }
        }
        if (w + 1 < cap) dst[w++] = src[i];
        i++;
    }
    while (w > 0 && dst[w - 1] == ' ') w--;
    dst[w] = '\0';
    return w;
}

static inline int fa_hm_bloom_may_contain(const FaHomograph *hb, const char *key, size_t klen) {
    if (!hb || !hb->loaded || !hb->bloom) return 0;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < klen; i++) {
        h ^= (uint8_t)key[i];
        h *= 16777619u;
    }
    uint32_t b1 = h & 4095u;
    uint32_t b2 = ((h >> 12) ^ (h >> 24)) & 4095u;
    return ((hb->bloom[b1 >> 3] & (1u << (b1 & 7u))) != 0) &&
           ((hb->bloom[b2 >> 3] & (1u << (b2 & 7u))) != 0);
}

static const uint8_t *fa_hm_bsearch_entry(const FaHomograph *hb, const char *key) {
    if (!hb || !hb->loaded || !key || !*key || hb->n_entries == 0) return NULL;
    uint32_t lo = 0, hi = hb->n_entries;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *rec = hb->entries_raw + (size_t)mid * (size_t)hb->ent_stride;
        const char *mk = fa_fh_pool_str(hb, fa_fh_rd32(rec));
        if (!mk) break;
        int cmp = strcmp(mk, key);
        if (cmp == 0) return rec;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static int fa_hm_word_in_space_list(const char *word, size_t wlen, const char *list_str) {
    if (!word || wlen == 0 || !list_str || !*list_str) return 0;
    const char *p = list_str;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ' ') p++;
        size_t clen = (size_t)(p - start);
        if (wlen == clen && memcmp(word, start, clen) == 0) return 1;
    }
    return 0;
}

static int fa_hm_starts_with_any_space_item(const char *str, const char *list_str) {
    if (!str || !*str || !list_str || !*list_str) return 0;
    const char *p = list_str;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ' ') p++;
        size_t clen = (size_t)(p - start);
        if (clen > 0 && strncmp(str, start, clen) == 0) return 1;
    }
    return 0;
}

static int fa_hm_word_in_list(const FaHomograph *hb, const char *word, size_t wlen, const char *list_str) {
    if (!word || wlen == 0 || !list_str || !*list_str) return 0;
    const char *suf_list = fa_fh_lex_find(hb, "stem_suffixes");
    const char *p = list_str;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ' ') p++;
        size_t clen = (size_t)(p - start);
        if (wlen == clen && memcmp(word, start, clen) == 0) return 1;

        if (clen >= 6 && wlen > clen && memcmp(word, start, clen) == 0 && suf_list) {
            const char *suf_tok = word + clen;
            size_t slen = wlen - clen;
            if (fa_hm_word_in_space_list(suf_tok, slen, suf_list)) return 1;
        }
    }
    return 0;
}

static inline int fa_hm_eq(const char *a, const char *b) {
    return (a && b && strcmp(a, b) == 0);
}

typedef struct {
    char     wbuf[FA_HOMO_MAX_CW][48];
    uint8_t  wlen[FA_HOMO_MAX_CW];
    uint16_t tok_start[FA_HOMO_MAX_CW];
    uint16_t tok_end[FA_HOMO_MAX_CW];
    uint8_t  pos_tags[FA_HOMO_MAX_CW];
    int      nw;
} FaHomoClauseData;

typedef struct {
    const FaHomograph *homo;
    const FaDict      *dict;
    const FaPosModel  *pos;
    const char        *clause;
    FaHomoClauseData  *data;
} FaHomoClauseCtx;

static inline void fa_homo_clause_init_pos(FaHomoClauseCtx *ctx, const FaHomograph *homo,
                                           const FaDict *dict, const FaPosModel *pos, const char *clause) {
    ctx->homo   = homo;
    ctx->dict   = dict;
    ctx->pos    = pos;
    ctx->clause = clause;
    ctx->data   = NULL;
}

static inline void fa_homo_clause_init_ex(FaHomoClauseCtx *ctx, const FaHomograph *homo,
                                          const FaDict *dict, const char *clause) {
    fa_homo_clause_init_pos(ctx, homo, dict, NULL, clause);
}

static inline void fa_homo_clause_init(FaHomoClauseCtx *ctx, const FaHomograph *homo, const char *clause) {
    fa_homo_clause_init_ex(ctx, homo, NULL, clause);
}

static inline void fa_homo_clause_free(FaHomoClauseCtx *ctx) {
    if (ctx && ctx->data) {
        free(ctx->data);
        ctx->data = NULL;
    }
}

static int fa_homo_clause_ensure_init(FaHomoClauseCtx *ctx) {
    if (ctx->data) return 1;
    if (!ctx->clause) return 0;

    FaHomoClauseData *d = (FaHomoClauseData *)malloc(sizeof(FaHomoClauseData));
    if (!d) return 0;
    d->nw = 0;

    const char *s = ctx->clause;
    while (*s && d->nw < FA_HOMO_MAX_CW) {
        while (*s == ' ') s++;
        if (!*s) break;
        const char *ws = s;
        while (*s && *s != ' ') s++;
        size_t start_off = (size_t)(ws - ctx->clause);
        size_t end_off   = (size_t)(s - ctx->clause);
        if (end_off > 65535u) break;
        size_t tok_len = end_off - start_off;
        size_t clen = 0;
        if (tok_len == 3u && (unsigned char)ws[0] == 0xEE && (unsigned char)ws[1] == 0x80 &&
            ((unsigned char)ws[2] == 0x81 || (unsigned char)ws[2] == 0x82)) {
            /* حفظ نشانگر «و» (U+E001 / U+E002) به‌صورت توکن «و» تا POS و هموگراف مرز بند را گم نکنند */
            d->wbuf[d->nw][0] = '\xD9';
            d->wbuf[d->nw][1] = '\x88';
            d->wbuf[d->nw][2] = '\0';
            clen = 2u;
        } else {
            clen = fa_hm_clean_token(ws, tok_len, d->wbuf[d->nw], sizeof(d->wbuf[0]));
        }
        if (clen > 0) {
            d->wlen[d->nw]      = (uint8_t)clen;
            d->tok_start[d->nw] = (uint16_t)start_off;
            d->tok_end[d->nw]   = (uint16_t)end_off;
            d->pos_tags[d->nw]  = 0u;
            d->nw++;
        }
    }
    if (d->nw > 0 && (ctx->pos || ctx->dict)) {
        const char *ptrs[FA_HOMO_MAX_CW];
        for (int i = 0; i < d->nw; i++) ptrs[i] = d->wbuf[i];
        fa_pos_tag_clause(ctx->pos, ctx->dict, ptrs, (size_t)d->nw, d->pos_tags);
    }
    ctx->data = d;
    return 1;
}

static int fa_homo_find_tok_span(const FaHomoClauseData *d, size_t match_off, size_t match_end_off,
                                 int *out_start, int *out_end) {
    int lo = 0, hi = d->nw;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if ((size_t)d->tok_end[mid] <= match_off) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= d->nw || (size_t)d->tok_start[lo] >= match_end_off) return 0;
    int s = lo, e = lo;
    while (e + 1 < d->nw && (size_t)d->tok_start[e + 1] < match_end_off) e++;
    *out_start = s;
    *out_end   = e;
    return 1;
}


#define FA_HM_EZAFE_MARK_0 0xEE
#define FA_HM_EZAFE_MARK_1 0x80
#define FA_HM_EZAFE_MARK_2 0x84

/* اولین مصوتِ یک قرائت IPA: a e i o u یا 'A' برای ɑ */
static char fa_hm_ipa_first_vowel(const char *ipa) {
    const unsigned char *p = (const unsigned char *)ipa;
    for (; *p; p++) {
        if (*p == 'a' || *p == 'e' || *p == 'i' || *p == 'o' || *p == 'u') return (char)*p;
        if (p[0] == 0xC9 && p[1] == 0x91) return 'A';
    }
    return 0;
}

/* تطبیق اعراب صریحِ کل واژه (نه‌فقط حرف اول؛ مثلاً می‌کَند، مُسلِم/مُسَلَّم، مُتَّهَم/مُتَّهِم) */
static const char *fa_hm_cp_cons_ipa(uint32_t cp) {
    switch (cp) {
        case 0x0627: case 0x0623: case 0x0625: case 0x0639: return "\xCA\x94";
        case 0x0628: return "b";  case 0x067E: return "p";  case 0x062A: case 0x0637: return "t";
        case 0x062B: case 0x0633: case 0x0635: return "s";
        case 0x062C: return "d\xCA\x92"; case 0x0686: return "t\xCA\x83";
        case 0x062D: case 0x0647: case 0x0629: return "h";  case 0x062E: return "x";
        case 0x062F: return "d";  case 0x0630: case 0x0632: case 0x0636: case 0x0638: return "z";
        case 0x0631: return "r";  case 0x0698: return "\xCA\x92"; case 0x0634: return "\xCA\x83";
        case 0x063A: case 0x0642: return "q"; case 0x0641: return "f";
        case 0x06A9: return "k";  case 0x06AF: return "\xC9\xA1";
        case 0x0644: return "l";  case 0x0645: return "m";  case 0x0646: return "n";
        case 0x0648: return "v";  case 0x06CC: return "j";
        default: return NULL;
    }
}

/* بررسی تطبیق همهٔ اعراب‌های صریح (حرف + حرکت) با یک قرائت IPA به ترتیب وقوع */
static int fa_hm_ipa_matches_diacs(const char *ipa, const uint32_t *d_cps, const char *d_vs, int n_d) {
    if (!ipa || n_d <= 0) return 1;
    const char *scan = ipa;
    for (int k = 0; k < n_d; k++) {
        uint32_t cp = d_cps[k];
        char v = d_vs[k];
        if (k == 0 && (cp == 0x0627 || cp == 0x0623 || cp == 0x0625 || cp == 0x0639)) {
            /* مصوت آغازین ممکن است با یا بدون ʔ ثبت شده باشد */
            if (fa_hm_ipa_first_vowel(ipa) != v) return 0;
            continue;
        }
        const char *cipa = fa_hm_cp_cons_ipa(cp);
        if (!cipa) continue;
        size_t clen = strlen(cipa);
        int matched = 0;
        const char *p = scan;
        while (*p) {
            if (strncmp(p, cipa, clen) == 0) {
                const char *q = p + clen;
                /* عبور از تکرار همخوان (تشدید مثل ll در mosallam) و علائم تکیه/کشش */
                while (*q) {
                    if (strncmp(q, cipa, clen) == 0) { q += clen; continue; }
                    if ((unsigned char)q[0] == 0xCB &&
                        ((unsigned char)q[1] == 0x88 || (unsigned char)q[1] == 0x8C || (unsigned char)q[1] == 0x90)) {
                        q += 2; continue;
                    }
                    break;
                }
                if (*q == v) {
                    scan = q + 1;
                    matched = 1;
                    break;
                }
            }
            p++;
        }
        if (!matched) return 0;
    }
    return 1;
}

static int fa_hm_ipa_has_gemination(const char *ipa) {
    if (!ipa) return 0;
    unsigned prev = 0;
    const char *p = ipa;
    while (*p) {
        unsigned cp = 0;
        const char *nx = p;
        unsigned char c0 = (unsigned char)p[0];
        if (c0 < 0x80) { cp = c0; nx = p + 1; }
        else if ((c0 >> 5) == 0x06 && p[1]) { cp = ((unsigned)(c0 & 0x1F) << 6) | (unsigned)(p[1] & 0x3F); nx = p + 2; }
        else if ((c0 >> 4) == 0x0E && p[1] && p[2]) { cp = ((unsigned)(c0 & 0x0F) << 12) | ((unsigned)(p[1] & 0x3F) << 6) | (unsigned)(p[2] & 0x3F); nx = p + 3; }
        else { nx = p + 1; }
        if (cp == 0x02C8u || cp == 0x02CCu || cp == 0x02D0u) { p = nx; continue; }
        int is_v = (cp == 'a' || cp == 'e' || cp == 'i' || cp == 'o' || cp == 'u' || cp == 0x0251u || cp == 0x0294u || cp == ' ');
        if (!is_v && cp == prev) return 1;
        prev = cp;
        p = nx;
    }
    return 0;
}

static uint8_t fa_hm_diac_allowed_mask(const char *s, size_t len, uint8_t n_read, const char *const r_ipa[4]) {
    uint32_t d_cps[8];
    char d_vs[8];
    int n_d = 0;
    int has_shadda = 0;
    const unsigned char *u = (const unsigned char *)s;
    size_t i = 0;
    uint32_t cur_letter = 0;
    while (i < len && n_d < 8) {
        if (i + 2 <= len && u[i] >= 0xD8 && u[i] <= 0xDB) {
            uint32_t cp = ((uint32_t)(u[i] & 0x1F) << 6) | (uint32_t)(u[i + 1] & 0x3F);
            if (cp == 0x064E || cp == 0x064F || cp == 0x0650) {
                if (cur_letter) {
                    d_cps[n_d] = cur_letter;
                    d_vs[n_d]  = (cp == 0x064E) ? 'a' : ((cp == 0x064F) ? 'o' : 'e');
                    n_d++;
                    cur_letter = 0;
                }
            } else if (cp == 0x0651) {
                /* تشدید: حرف جاری حفظ می‌شود تا حرکتِ بعدی روی همین حرف ثبت شود و قرائت‌های مشدّد فیلتر شوند */
                has_shadda = 1;
            } else if (cp == 0x0652) {
                cur_letter = 0;
            } else {
                cur_letter = cp;
            }
            i += 2;
        } else if (i + 3 <= len && u[i] == 0xE2 && u[i + 1] == 0x80 && u[i + 2] == 0x8C) {
            cur_letter = 0;
            i += 3;
        } else {
            cur_letter = 0;
            i++;
        }
    }
    if (n_d == 0 && !has_shadda) return 0;
    uint8_t m = (uint8_t)((1u << n_read) - 1u);
    if (n_d > 0) {
        uint8_t dm = 0;
        for (uint8_t r = 0; r < n_read; r++) {
            if (r_ipa[r] && fa_hm_ipa_matches_diacs(r_ipa[r], d_cps, d_vs, n_d)) {
                dm |= (uint8_t)(1u << r);
            }
        }
        if (dm) m &= dm;
    }
    if (has_shadda) {
        uint8_t sm = 0;
        for (uint8_t r = 0; r < n_read; r++) {
            if (((m >> r) & 1u) && r_ipa[r] && fa_hm_ipa_has_gemination(r_ipa[r])) {
                sm |= (uint8_t)(1u << r);
            }
        }
        if (sm && sm != m) m = sm;
    }
    return (m == (uint8_t)((1u << n_read) - 1u)) ? 0 : m;
}

/* پیش‌فرضِ سازگار با ماسک مجاز: اگر ماسک محدود شده باشد، همیشه یکی از قرائت‌های مجاز برمی‌گردد */
static const char *fa_hm_pick_default(uint8_t allowed, uint8_t n_read, uint8_t default_r,
                                      const char *const r_ipa[4]) {
    uint8_t all_mask = (uint8_t)((1u << n_read) - 1u);
    if (default_r < n_read && ((allowed >> default_r) & 1u)) return r_ipa[default_r];
    if (allowed != all_mask) {
        for (uint8_t r = 0; r < n_read; r++)
            if ((allowed >> r) & 1u) return r_ipa[r];
    }
    return (default_r < n_read) ? r_ipa[default_r] : NULL;
}

#define FA_HM_RET(i) do { if ((allowed >> (i)) & 1u) return r_ipa[(i)]; } while (0)
static const char *fa_homograph_resolve_ctx(FaHomoClauseCtx *ctx,
                                            const char *match_ptr,
                                            size_t match_bytes,
                                            int is_nominal_clitic) {
    const FaHomograph *hb = ctx ? ctx->homo : NULL;
    if (!ctx || !hb || !hb->loaded || !ctx->clause || !match_ptr || match_bytes == 0 || match_bytes >= 64) {
        return NULL;
    }

    char key[64];
    size_t klen = fa_hm_clean_token(match_ptr, match_bytes, key, sizeof(key));
    if (klen == 0) return NULL;
    if (!fa_hm_bloom_may_contain(hb, key, klen)) return NULL;

    const uint8_t *rec = fa_hm_bsearch_entry(hb, key);
    if (!rec) return NULL;

    uint8_t rule_id   = rec[4];
    uint8_t n_read    = rec[5];
    uint8_t default_r = rec[6];
    uint8_t verb_mask = rec[7];
    if (n_read == 0 || n_read > 4) return NULL;

    const char *r_ipa[4];
    uint16_t    r_cue[4];
    for (uint8_t i = 0; i < 4; i++) {
        r_ipa[i] = fa_fh_pool_str(hb, fa_fh_rd32(rec + 8u + (size_t)i * 4u));
        r_cue[i] = fa_fh_rd16(rec + 24u + (size_t)i * 2u);
    }

    const char *boad_w = fa_fh_lex_find(hb, "boad_word");
    if (boad_w && fa_hm_eq(key, boad_w) && match_bytes >= 4 &&
        (unsigned char)match_ptr[0] == 0xD8 && (unsigned char)match_ptr[1] == 0xA8 &&
        (unsigned char)match_ptr[2] == 0xD9) {
        if ((unsigned char)match_ptr[3] == 0x8F && n_read > 1) return r_ipa[1];
        if ((unsigned char)match_ptr[3] == 0x8E) return r_ipa[0];
    }

    /* ---- اعرابِ صریحِ کل واژه و کسرهٔ اضافهٔ پایان واژه ---- */
    const uint8_t all_mask = (uint8_t)((1u << n_read) - 1u);
    uint8_t allowed = all_mask;
    if (memchr(key, ' ', klen) == NULL) {
        uint8_t m = fa_hm_diac_allowed_mask(match_ptr, match_bytes, n_read, r_ipa);
        if (m) allowed = m;   /* اگر هیچ قرائتی با اعراب نخواند، اعراب نادیده گرفته می‌شود */
    }
    if (verb_mask != 0) {
        const unsigned char *am = (const unsigned char *)(match_ptr + match_bytes);
        if (am[0] == FA_HM_EZAFE_MARK_0 && am[1] == FA_HM_EZAFE_MARK_1 && am[2] == FA_HM_EZAFE_MARK_2) {
            uint8_t nv = (uint8_t)(allowed & ~verb_mask);   /* فعل کسرهٔ اضافه نمی‌گیرد */
            if (nv) allowed = nv;
        }
    }
    if (allowed != all_mask && (allowed & (allowed - 1u)) == 0u) {
        for (uint8_t r = 0; r < n_read; r++)
            if ((allowed >> r) & 1u) return r_ipa[r];
    }

    if (!fa_homo_clause_ensure_init(ctx)) {
        return fa_hm_pick_default(allowed, n_read, default_r, r_ipa);
    }
    const FaHomoClauseData *d = ctx->data;

    size_t match_off = (size_t)(match_ptr - ctx->clause);
    int tok_s = -1, tok_e = -1;
    if (!fa_homo_find_tok_span(d, match_off, match_off + match_bytes, &tok_s, &tok_e)) {
        return fa_hm_pick_default(allowed, n_read, default_r, r_ipa);
    }

    const char *mi_list = fa_fh_lex_find(hb, "mi_prefixes");

    int has_zwnj_mi = 0;
    if (verb_mask != 0 && match_off >= 7 &&
        (unsigned char)match_ptr[-3] == 0xE2 &&
        (unsigned char)match_ptr[-2] == 0x80 &&
        (unsigned char)match_ptr[-1] == 0x8C &&
        (unsigned char)match_ptr[-7] == 0xD9 && (unsigned char)match_ptr[-6] == 0x85 &&
        (unsigned char)match_ptr[-5] == 0xDB && (unsigned char)match_ptr[-4] == 0x8C) {
        int ok_mi = (match_off == 7 || match_ptr[-8] == ' ');
        int ok_nemi = (match_off >= 9 &&
                       (unsigned char)match_ptr[-9] == 0xD9 && (unsigned char)match_ptr[-8] == 0x86 &&
                       (match_off == 9 || match_ptr[-10] == ' '));
        if (ok_mi || ok_nemi) {
            has_zwnj_mi = 1;
            int verb_r = -1, verb_cnt = 0;
            for (uint8_t r = 0; r < n_read; r++) {
                if (verb_mask & (1u << r)) { verb_r = (int)r; verb_cnt++; }
            }
            if (verb_cnt == 1) FA_HM_RET(verb_r);
        }
    }

    char zwnj_next_buf[48];
    const char *zwnj_next = NULL;
    const char *after_m = match_ptr + match_bytes;
    if ((unsigned char)after_m[0] == 0xE2 &&
        (unsigned char)after_m[1] == 0x80 &&
        (unsigned char)after_m[2] == 0x8C) {
        const char *zs = after_m + 3;
        const char *ze = zs;
        while (*ze && *ze != ' ' &&
               !((unsigned char)ze[0] == 0xE2 && (unsigned char)ze[1] == 0x80 && (unsigned char)ze[2] == 0x8C)) {
            ze++;
        }
        if (fa_hm_clean_token(zs, (size_t)(ze - zs), zwnj_next_buf, sizeof(zwnj_next_buf)) > 0) {
            zwnj_next = zwnj_next_buf;
        }
    }

    if (tok_s == 0 && tok_e == d->nw - 1 && !zwnj_next) {
        if (has_zwnj_mi && rule_id == 8 && n_read > 2) FA_HM_RET(2);
        if (is_nominal_clitic && verb_mask != 0) {
            int non_verb_r = -1, non_verb_cnt = 0;
            for (uint8_t r = 0; r < n_read; r++) {
                if (!(verb_mask & (1u << r))) { non_verb_r = (int)r; non_verb_cnt++; }
            }
            if (non_verb_cnt == 1) FA_HM_RET(non_verb_r);
        }
        return fa_hm_pick_default(allowed, n_read, default_r, r_ipa);
    }

    const char *prev1 = (tok_s >= 1) ? d->wbuf[tok_s - 1] : NULL;
    const char *prev2 = (tok_s >= 2) ? d->wbuf[tok_s - 2] : NULL;
    const char *next1 = zwnj_next ? zwnj_next : ((tok_e + 1 < d->nw) ? d->wbuf[tok_e + 1] : NULL);

    const char *deg_list  = fa_fh_lex_find(hb, "degree_adverbs");
    const char *obj_list  = fa_fh_lex_find(hb, "object_markers");
    const char *prep_list = fa_fh_lex_find(hb, "prepositions");
    const char *det_list  = fa_fh_lex_find(hb, "determiners");
    const char *az_w      = fa_fh_lex_find(hb, "az_word");

    /* ---- قاعدهٔ جهت‌دار بَعد / بُعد (لایهٔ ۲) ---- */
    if (boad_w && fa_hm_eq(key, boad_w) && n_read > 1) {
        const char *b_baed_prev = fa_fh_lex_find(hb, "boad_baed_prev");
        const char *b_boed_prev = fa_fh_lex_find(hb, "boad_boed_prev");
        const char *b_in_w      = fa_fh_lex_find(hb, "boad_in_word");
        if (prev2 && prev1 && b_boed_prev && b_in_w &&
            fa_hm_word_in_space_list(prev2, strlen(prev2), b_boed_prev) && fa_hm_eq(prev1, b_in_w)) FA_HM_RET(1);
        if (next1 && az_w && fa_hm_eq(next1, az_w)) FA_HM_RET(0);
        if (prev1 && b_baed_prev && fa_hm_word_in_space_list(prev1, strlen(prev1), b_baed_prev)) FA_HM_RET(0);
        if (prev1 && b_boed_prev && fa_hm_word_in_space_list(prev1, strlen(prev1), b_boed_prev)) FA_HM_RET(1);
    }

    /* ---- لایهٔ ۲: قواعد نحوی پنجرهٔ ±۲ کلمه ---- */
    if (rule_id == 1) {
        if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), deg_list)) FA_HM_RET(0);
        const char *k_next = fa_fh_lex_find(hb, "kond_adj_next_words");
        if (next1 && fa_hm_word_in_space_list(next1, strlen(next1), k_next)) FA_HM_RET(0);
        uint32_t c_adj_n = fa_fh_lex_u32(hb, "cue_id_kond_adj_nouns", 594u);
        if (prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_adj_n)) && !next1) {
            FA_HM_RET(0);
        }
        if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), obj_list)) {
            const char *prev3 = (tok_s >= 3) ? d->wbuf[tok_s - 3] : NULL;
            if (n_read > 2 &&
                ((prev2 && fa_hm_word_in_list(hb, prev2, strlen(prev2), fa_fh_cue_str(hb, r_cue[2]))) ||
                 (prev3 && fa_hm_word_in_list(hb, prev3, strlen(prev3), fa_fh_cue_str(hb, r_cue[2]))))) {
                FA_HM_RET(2);
            }
            FA_HM_RET(1);
        }
        uint32_t c_az_root = fa_fh_lex_u32(hb, "cue_id_az_root", 694u);
        if (prev1 && prev2 && az_w && fa_hm_eq(prev2, az_w) &&
            n_read > 2 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_az_root))) {
            FA_HM_RET(2);
        }
        if (prev1 && n_read > 2 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, r_cue[2]))) {
            FA_HM_RET(2);
        }
        if (prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, r_cue[1]))) {
            FA_HM_RET(1);
        }
        if (prev1 && ctx->dict &&
            !fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_adj_n)) &&
            !(prev2 && fa_hm_word_in_space_list(prev2, strlen(prev2), prep_list))) {
            uint8_t pp1 = fa_dict_pos(ctx->dict, prev1);
            if ((pp1 & (FA_POS_NOUN | FA_POS_ADJ)) != 0u &&
                (pp1 & (FA_POS_ADV | FA_POS_PREP | FA_POS_CONJ | FA_POS_PRON | FA_POS_DET)) == 0u) {
                FA_HM_RET(1);
            }
        }
        /* در غیر این صورت به لایهٔ ۳ (رأی‌گیری کل جمله) می‌رود و در نبود سرنخ قوی، پیش‌فرض default_r=1 (konad) برمی‌گردد */
    } else if (rule_id == 7) {
        if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), obj_list)) {
            const char *prev3 = (tok_s >= 3) ? d->wbuf[tok_s - 3] : NULL;
            if (n_read > 1 &&
                ((prev2 && fa_hm_word_in_list(hb, prev2, strlen(prev2), fa_fh_cue_str(hb, r_cue[1]))) ||
                 (prev3 && fa_hm_word_in_list(hb, prev3, strlen(prev3), fa_fh_cue_str(hb, r_cue[1]))))) {
                FA_HM_RET(1);
            }
            FA_HM_RET(0);
        }
        uint32_t c_az_root = fa_fh_lex_u32(hb, "cue_id_az_root", 694u);
        if (prev1 && prev2 && az_w && fa_hm_eq(prev2, az_w) &&
            n_read > 1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_az_root))) {
            FA_HM_RET(1);
        }
        if (prev1 && n_read > 1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, r_cue[1]))) {
            FA_HM_RET(1);
        }
        if (prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, r_cue[0]))) {
            FA_HM_RET(0);
        }
        /* هر اسم/صفتِ مستقلِ پیش از «می‌کند/بکند/نکند» که مفعول «کندن» نباشد، پیش‌فعل فعل مرکب «کردن» است
         * (مثلاً «... که از خاک ایران نمی‌گذرد تقویت می‌کند» یا «خاک ایران را حفظ می‌کند» -> mˈiːkonad) */
        if (prev1 && ctx->dict &&
            !(prev2 && fa_hm_word_in_space_list(prev2, strlen(prev2), prep_list))) {
            uint8_t pp1 = fa_dict_pos(ctx->dict, prev1);
            if ((pp1 & (FA_POS_NOUN | FA_POS_ADJ)) != 0u &&
                (pp1 & (FA_POS_ADV | FA_POS_PREP | FA_POS_CONJ | FA_POS_PRON | FA_POS_DET)) == 0u) {
                FA_HM_RET(0);
            }
        }
        /* در غیر این صورت به لایهٔ ۳ می‌رود و در نبود سرنخ قوی، default_r=0 برمی‌گردد */
    } else if (rule_id == 2) {
        const char *son_w = fa_fh_lex_find(hb, "sonnat_word");
        const char *son_p = fa_fh_lex_find(hb, "sonnat_indef_prev");
        if (prev1 && !(son_w && son_p && fa_hm_eq(key, son_w) && fa_hm_eq(prev1, son_p)) &&
            fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, r_cue[0]))) {
            /* اگر قرائت دوم (مثلاً «تَن» در «ده تن از اعضا / پنج تن کشته شدند») سرنخ بعدی یا قوی در پنجرهٔ محلی دارد، قفل نکن */
            int alt_override = 0;
            if (hb->version == 3u && n_read > 1) {
                uint16_t n1 = fa_fh_rd16(rec + 44u + 2u);
                uint16_t s1 = fa_fh_rd16(rec + 52u + 2u);
                if (n1 != FA_HOMO_NO_CUE) {
                    const char *ns1 = fa_fh_cue_str(hb, n1);
                    if (next1 && fa_hm_word_in_list(hb, next1, strlen(next1), ns1)) alt_override = 1;
                }
                if (!alt_override && s1 != FA_HOMO_NO_CUE) {
                    const char *ss1 = fa_fh_cue_str(hb, s1);
                    int lo2 = 0, hi2 = d->nw - 1;
                    for (int i = tok_s - 1; i >= 0; i--) {
                        if (d->wlen[i] == klen && memcmp(d->wbuf[i], key, klen) == 0) { lo2 = i + 1; break; }
                    }
                    for (int i = tok_e + 1; i < d->nw; i++) {
                        if (d->wlen[i] == klen && memcmp(d->wbuf[i], key, klen) == 0) { hi2 = i - 1; break; }
                    }
                    for (int i = lo2; i <= hi2; i++) {
                        if (i >= tok_s && i <= tok_e) continue;
                        if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], ss1)) { alt_override = 1; break; }
                    }
                }
            }
            if (!alt_override) FA_HM_RET(0);
        }
    } else if (rule_id == 3) {
        if (prev1 && n_read > 1 && fa_hm_word_in_space_list(prev1, strlen(prev1), obj_list)) {
            FA_HM_RET(1);
        }
    } else if (rule_id == 4) {
        if (next1 && fa_hm_word_in_list(hb, next1, strlen(next1), fa_fh_cue_str(hb, r_cue[0]))) {
            FA_HM_RET(0);
        }
    } else if (rule_id == 5) {
        /* قفل مصدر مرخم و مستقبل (خواهد خواند / نخواهد ماند / خواهد رساند -> ماضی r[0]، بدون قفل روی «باید») */
        const char *fut_prev = fa_fh_lex_find(hb, "future_past_prev_words");
        if (!fut_prev) fut_prev = fa_fh_lex_find(hb, "avard_past_prev_words");
        if (prev1 && fut_prev && fa_hm_word_in_space_list(prev1, strlen(prev1), fut_prev)) {
            FA_HM_RET(0);
        }
        if (n_read > 1) {
            const char *c1_str = fa_fh_cue_str(hb, r_cue[1]);
            const char *c0_str = fa_fh_cue_str(hb, r_cue[0]);
            /* فعل مضارع با پیشوند «می‌/نمی‌» (می‌سوزاند، می‌رساند، می‌کشاند، می‌پوشاند، می‌لرزاند -> -ɑnad)
             * مگر اینکه سرنخ ماضی صریح (دیروز/پارسال/قبلاً) در جمله باشد */
            int has_mi_pre = (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), mi_list));
            if (!has_mi_pre && match_off >= 7 &&
                (unsigned char)match_ptr[-3] == 0xE2 &&
                (unsigned char)match_ptr[-2] == 0x80 &&
                (unsigned char)match_ptr[-1] == 0x8C &&
                (unsigned char)match_ptr[-7] == 0xD9 && (unsigned char)match_ptr[-6] == 0x85 &&
                (unsigned char)match_ptr[-5] == 0xDB && (unsigned char)match_ptr[-4] == 0x8C) {
                has_mi_pre = 1;
            }
            if (has_mi_pre) {
                const char *mi_past = fa_fh_lex_find(hb, "mi_past_cues");
                int has_past_cue = 0;
                for (int i = 0; i < d->nw; i++) {
                    if (i >= tok_s && i <= tok_e) continue;
                    if (mi_past ? fa_hm_word_in_space_list(d->wbuf[i], d->wlen[i], mi_past)
                                : fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], c0_str)) {
                        has_past_cue = 1;
                        break;
                    }
                }
                if (!has_past_cue) FA_HM_RET(1);
            }
            if ((prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), c1_str)) ||
                (prev2 && fa_hm_word_in_list(hb, prev2, strlen(prev2), c1_str))) {
                FA_HM_RET(1);
            }
            /* در جملات عطفی مثل «باید کتاب را بخواند و سپس برگرداند»، تا ۶ کلمه عقب‌تر را برای سرنخ التزامی ببین */
            const char *bridge_w = fa_fh_lex_find(hb, "subj_bridge_words");
            if (prev1 && bridge_w && fa_hm_word_in_space_list(prev1, strlen(prev1), bridge_w)) {
                int lo_s = (tok_s > 6) ? (tok_s - 6) : 0;
                for (int i = tok_s - 2; i >= lo_s; i--) {
                    if (fut_prev && fa_hm_word_in_space_list(d->wbuf[i], d->wlen[i], fut_prev)) break;
                    if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], c0_str)) break;
                    if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], c1_str)) FA_HM_RET(1);
                }
            }
        }
    } else if (rule_id == 6) {
        const char *q_list = fa_fh_lex_find(hb, "question_cue_words");
        if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), q_list)) {
            const char *after_tok = match_ptr + match_bytes;
            while (*after_tok == ' ') after_tok++;
            if (fa_hm_starts_with_any_space_item(after_tok, mi_list)) FA_HM_RET(0);
            if (next1 && fa_hm_word_in_space_list(next1, strlen(next1), mi_list)) FA_HM_RET(0);
        }
    } else if (rule_id == 8) {
        if (match_off >= 5 &&
            (unsigned char)match_ptr[-3] == 0xE2 &&
            (unsigned char)match_ptr[-2] == 0x80 &&
            (unsigned char)match_ptr[-1] == 0x8C &&
            (unsigned char)match_ptr[-5] == 0xD9 &&
            (unsigned char)match_ptr[-4] == 0x87 && n_read > 2) {
            FA_HM_RET(2);
        }
        uint32_t c_pish_prev = fa_fh_lex_u32(hb, "cue_id_pish_rovi_prev", 698u);
        if (prev1 && n_read > 2 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_pish_prev))) {
            FA_HM_RET(2);
        }
        const char *bir_w = fa_fh_lex_find(hb, "birun_word");
        const char *bir_n = fa_fh_lex_find(hb, "birun_rovi_next_words");
        uint32_t c_bir = fa_fh_lex_u32(hb, "cue_id_birun_rovi", 697u);
        if (bir_w && prev1 && fa_hm_eq(prev1, bir_w) && !(prev2 && az_w && fa_hm_eq(prev2, az_w)) && n_read > 2) {
            if (!next1 || fa_hm_word_in_space_list(next1, strlen(next1), bir_n)) FA_HM_RET(2);
            for (int i = 0; i < d->nw; i++) {
                if (i >= tok_s && i <= tok_e) continue;
                if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_bir))) {
                    FA_HM_RET(2);
                }
            }
        }
        const char *pish_w = fa_fh_lex_find(hb, "pish_word");
        const char *pish_n = fa_fh_lex_find(hb, "pish_rovi_next_words");
        if (pish_w && prev1 && fa_hm_eq(prev1, pish_w) && n_read > 2) {
            if (!next1 || fa_hm_word_in_space_list(next1, strlen(next1), pish_n)) FA_HM_RET(2);
            /* جملهٔ شرطی (اگر ... پیش روی ...): فعل التزامی ravˈiː (از lexicon) */
            const char *agar_w = fa_fh_lex_find(hb, "agar_word");
            if (agar_w) {
                for (int i = 0; i < tok_s; i++) {
                    if (fa_hm_eq(d->wbuf[i], agar_w)) FA_HM_RET(2);
                }
            }
        }
        uint32_t c_go   = fa_fh_lex_u32(hb, "cue_id_roy_go", 53u);
        uint32_t c_grow = fa_fh_lex_u32(hb, "cue_id_roy_grow", 54u);
        if (has_zwnj_mi || (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), mi_list))) {
            int s_go = 0, s_grow = 0;
            for (int i = 0; i < d->nw; i++) {
                if (i >= tok_s && i <= tok_e) continue;
                int dist = (i < tok_s) ? (tok_s - i) : (i - tok_e);
                int wt = (dist <= 2) ? 3 : ((dist <= 5) ? 2 : 1);
                if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_go))) s_go += wt;
                if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_grow))) s_grow += wt;
            }
            if (s_grow > 0 && s_grow >= s_go && n_read > 3) FA_HM_RET(3);
            if (n_read > 2) FA_HM_RET(2);
        }
        uint32_t c_met = fa_fh_lex_u32(hb, "cue_id_roy_metal", 695u);
        for (int i = 0; i < d->nw; i++) {
            if (i >= tok_s && i <= tok_e) continue;
            if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_met)) && n_read > 1) {
                FA_HM_RET(1);
            }
        }
        uint32_t c_cv = fa_fh_lex_u32(hb, "cue_id_roy_compound_verb", 696u);
        if (next1 && n_read > 1 && fa_hm_word_in_list(hb, next1, strlen(next1), fa_fh_cue_str(hb, c_cv))) {
            FA_HM_RET(1);
        }
        const char *roy_preps     = fa_fh_lex_find(hb, "roy_compound_preps");
        const char *roy_prep_stop = fa_fh_lex_find(hb, "roy_prep_stop_words");
        if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), roy_preps)) {
            if (next1 && !fa_hm_word_in_space_list(next1, strlen(next1), roy_prep_stop)) FA_HM_RET(0);
            if (n_read > 1) FA_HM_RET(1);
        }
        const char *roy_end_stop = fa_fh_lex_find(hb, "roy_end_stop_words");
        if (!next1 || fa_hm_word_in_space_list(next1, strlen(next1), roy_end_stop)) {
            const char *lit_p2 = fa_fh_lex_find(hb, "roy_literary_end_prev2");
            if (!next1 && prev2 && fa_hm_word_in_space_list(prev2, strlen(prev2), lit_p2) &&
                prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_go)) && n_read > 2) {
                FA_HM_RET(2);
            }
            if (n_read > 1) FA_HM_RET(1);
        }
        FA_HM_RET(0);
    } else if (rule_id == 10) {
        /* قفلِ مصدر مرخم و مستقبل برای «آورد» (از lexicon در homograph.bin) */
        const char *avard_prev = fa_fh_lex_find(hb, "avard_past_prev_words");
        if (prev1 && avard_prev && fa_hm_word_in_space_list(prev1, strlen(prev1), avard_prev)) {
            FA_HM_RET(0);
        }
    } else if (rule_id == 9) {
        uint32_t c_go   = fa_fh_lex_u32(hb, "cue_id_roy_go", 53u);
        uint32_t c_grow = fa_fh_lex_u32(hb, "cue_id_roy_grow", 54u);
        if (prev1 && n_read > 1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), fa_fh_cue_str(hb, c_grow))) {
            FA_HM_RET(1);
        }
        int s_go = 0, s_grow = 0;
        for (int i = 0; i < d->nw; i++) {
            if (i >= tok_s && i <= tok_e) continue;
            int dist = (i < tok_s) ? (tok_s - i) : (i - tok_e);
            int wt = (dist <= 2) ? 3 : ((dist <= 5) ? 2 : 1);
            if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_go))) s_go += wt;
            if (fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, c_grow))) s_grow += wt;
        }
        if (s_grow > 0 && s_grow >= s_go && n_read > 1) FA_HM_RET(1);
        FA_HM_RET(0);
    }

    const char *dour_w = fa_fh_lex_find(hb, "dour_word");
    uint32_t c_dour = fa_fh_lex_u32(hb, "cue_id_dour_verb", 681u);
    if (dour_w && fa_hm_eq(key, dour_w) && n_read > 1) {
        /* دورِ + اسم (با کسرهٔ اضافهٔ صریح) همیشه به معنای «اطراف» است (دورِ خانه) */
        const unsigned char *am_d = (const unsigned char *)(match_ptr + match_bytes);
        if (am_d[0] == FA_HM_EZAFE_MARK_0 && am_d[1] == FA_HM_EZAFE_MARK_1 && am_d[2] == FA_HM_EZAFE_MARK_2) {
            FA_HM_RET(1);
        }
        const char *after_tok = match_ptr + match_bytes;
        if ((unsigned char)after_tok[0] == 0xE2 &&
            (unsigned char)after_tok[1] == 0x80 &&
            (unsigned char)after_tok[2] == 0x8C) after_tok += 3;
        while (*after_tok == ' ') after_tok++;
        char nxt_clean[64];
        const char *ne = after_tok;
        while (*ne && *ne != ' ' &&
               !((unsigned char)ne[0] == 0xE2 && (unsigned char)ne[1] == 0x80 && (unsigned char)ne[2] == 0x8C)) ne++;
        if (ne > after_tok && fa_hm_clean_token(after_tok, (size_t)(ne - after_tok), nxt_clean, sizeof(nxt_clean)) > 0) {
            if (fa_hm_word_in_list(hb, nxt_clean, strlen(nxt_clean), fa_fh_cue_str(hb, c_dour))) {
                FA_HM_RET(1);
            }
        }
        if (next1 && fa_hm_word_in_list(hb, next1, strlen(next1), fa_fh_cue_str(hb, c_dour))) {
            FA_HM_RET(1);
        }
        /* الگوی «دور [اسم] [فعل حرکتی/احاطه]» مثل «دور خانه دوید»، «دور میز نشستند» */
        const char *dour_around = fa_fh_lex_find(hb, "dour_around_verbs");
        const char *dour_stop   = fa_fh_lex_find(hb, "dour_stop_next");
        if (next1 && dour_around &&
            !(dour_stop && fa_hm_word_in_space_list(next1, strlen(next1), dour_stop))) {
            int hi_d = (tok_e + 3 < d->nw) ? (tok_e + 3) : (d->nw - 1);
            for (int i = tok_e + 2; i <= hi_d; i++) {
                if (fa_hm_word_in_space_list(d->wbuf[i], d->wlen[i], dour_around)) {
                    FA_HM_RET(1);
                }
            }
        }
    }

    /* ---- لایهٔ ۳: رأی‌گیری وزن‌دار (سرنخ‌های جهت‌دار FHOM v3 + قوی + معنایی + POS/SOV) ---- */
    int scores[4] = {0, 0, 0, 0};
    if (verb_mask != 0) {
        if (is_nominal_clitic) {
            for (uint8_t r = 0; r < n_read; r++) {
                if (!(verb_mask & (1u << r))) scores[r] += 4;
            }
        } else {
            if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), det_list)) {
                for (uint8_t r = 0; r < n_read; r++) {
                    if (!(verb_mask & (1u << r))) scores[r] += 3;
                }
            }
            if (prev1 && fa_hm_word_in_space_list(prev1, strlen(prev1), prep_list)) {
                for (uint8_t r = 0; r < n_read; r++) {
                    if (!(verb_mask & (1u << r))) scores[r] += 2;
                }
            }
            if (has_zwnj_mi ||
                (prev1 && (fa_hm_word_in_space_list(prev1, strlen(prev1), obj_list) ||
                           fa_hm_word_in_space_list(prev1, strlen(prev1), mi_list)))) {
                for (uint8_t r = 0; r < n_read; r++) {
                    if (verb_mask & (1u << r)) scores[r] += 3;
                }
            }
            if (next1 == NULL) {
                for (uint8_t r = 0; r < n_read; r++) {
                    if (verb_mask & (1u << r)) scores[r] += 1;
                }
            }
            /* سیگنال POS بافت‌محور FPOS v1 (یا پشتیبان DFAB v3) روی واژه و همسایه‌ها */
            if (ctx->pos || ctx->dict) {
                uint8_t p_cur  = d->pos_tags[tok_s];
                uint8_t p_prev = (tok_s > 0) ? d->pos_tags[tok_s - 1] : 0u;
                uint8_t p_next = (tok_e + 1 < d->nw) ? d->pos_tags[tok_e + 1] : 0u;
                if (ctx->pos) {
                    if (p_cur == FA_POS_VERB) {
                        for (uint8_t r = 0; r < n_read; r++)
                            if (verb_mask & (1u << r)) scores[r] += 2;
                    } else if ((p_cur & (FA_POS_NOUN | FA_POS_ADJ | FA_POS_ADV | FA_POS_PREP)) && !(p_cur & FA_POS_VERB)) {
                        for (uint8_t r = 0; r < n_read; r++)
                            if (!(verb_mask & (1u << r))) scores[r] += 2;
                    }
                }
                if ((p_prev & (FA_POS_DET | FA_POS_PREP)) && !(p_prev & FA_POS_VERB)) {
                    for (uint8_t r = 0; r < n_read; r++)
                        if (!(verb_mask & (1u << r))) scores[r] += 2;
                }
                if ((p_next & FA_POS_VERB) && !(p_next & FA_POS_NOUN)) {
                    for (uint8_t r = 0; r < n_read; r++)
                        if (!(verb_mask & (1u << r))) scores[r] += 2;
                }
                if ((p_prev & FA_POS_NOUN) && !next1) {
                    for (uint8_t r = 0; r < n_read; r++)
                        if (verb_mask & (1u << r)) scores[r] += 2;
                }
            }
        }
    }

    if (zwnj_next) {
        size_t zlen = strlen(zwnj_next);
        for (uint8_t r = 0; r < n_read; r++) {
            if (r_cue[r] != FA_HOMO_NO_CUE &&
                fa_hm_word_in_list(hb, zwnj_next, zlen, fa_fh_cue_str(hb, r_cue[r]))) {
                scores[r] += 3;
            }
        }
    }

    /* سرنخ‌های جهت‌دار و قوی FHOM v3 (بدون نیاز به هاردکد قاعده در C) */
    const char *next2 = (tok_e + 2 < d->nw) ? d->wbuf[tok_e + 2] : NULL;
    uint16_t p_cue[4] = { FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE };
    uint16_t n_cue[4] = { FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE };
    uint16_t s_cue[4] = { FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE, FA_HOMO_NO_CUE };
    if (hb->version == 3u) {
        for (uint8_t r = 0; r < n_read; r++) {
            p_cue[r] = fa_fh_rd16(rec + 36u + (size_t)r * 2u);
            n_cue[r] = fa_fh_rd16(rec + 44u + (size_t)r * 2u);
            s_cue[r] = fa_fh_rd16(rec + 52u + (size_t)r * 2u);
            if (p_cue[r] != FA_HOMO_NO_CUE) {
                const char *ps = fa_fh_cue_str(hb, p_cue[r]);
                if (prev1 && fa_hm_word_in_list(hb, prev1, strlen(prev1), ps)) scores[r] += 7;
                else if (prev2 && fa_hm_word_in_list(hb, prev2, strlen(prev2), ps)) scores[r] += 4;
            }
            if (n_cue[r] != FA_HOMO_NO_CUE) {
                const char *ns = fa_fh_cue_str(hb, n_cue[r]);
                if (next1 && fa_hm_word_in_list(hb, next1, strlen(next1), ns)) scores[r] += 7;
                else if (next2 && fa_hm_word_in_list(hb, next2, strlen(next2), ns)) scores[r] += 4;
            }
        }
    }

    /* محدودهٔ محلی: در جملات چندهم‌نبشتی، از تکرارِ دیگرِ همین هم‌نبشت عبور نکن */
    int win_lo = 0, win_hi = d->nw - 1;
    for (int i = tok_s - 1; i >= 0; i--) {
        if (d->wlen[i] == klen && memcmp(d->wbuf[i], key, klen) == 0) { win_lo = i + 1; break; }
    }
    for (int i = tok_e + 1; i < d->nw; i++) {
        if (d->wlen[i] == klen && memcmp(d->wbuf[i], key, klen) == 0) { win_hi = i - 1; break; }
    }
    for (int i = win_lo; i <= win_hi; i++) {
        if (i >= tok_s && i <= tok_e) continue;
        int dist = (i < tok_s) ? (tok_s - i) : (i - tok_e);
        int weight = (dist == 1) ? 4 : ((dist == 2) ? 3 : ((dist <= 5) ? 2 : 1));
        for (uint8_t r = 0; r < n_read; r++) {
            /* در rule_id=5 و rule_id=10 (ماضی در برابر التزامی مثل ماند/خورد/آورد)، ادات التزام فقط قبل از فعل اعتبار دارند */
            if ((rule_id == 5 || rule_id == 10) && r == 1 && i > tok_e) continue;
            if (s_cue[r] != FA_HOMO_NO_CUE &&
                fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, s_cue[r]))) {
                scores[r] += weight * 2;
            } else if (r_cue[r] != FA_HOMO_NO_CUE &&
                       fa_hm_word_in_list(hb, d->wbuf[i], d->wlen[i], fa_fh_cue_str(hb, r_cue[r]))) {
                scores[r] += weight;
            }
        }
    }

    for (uint8_t r = 0; r < n_read; r++)
        if (!((allowed >> r) & 1u)) scores[r] = -1000;

    int best_r = -1, best_score = 0, second_score = 0;
    for (uint8_t r = 0; r < n_read; r++) {
        if (scores[r] > best_score) {
            second_score = best_score;
            best_score = scores[r];
            best_r = (int)r;
        } else if (scores[r] > second_score) {
            second_score = scores[r];
        }
    }

    if (best_r >= 0 && best_score >= 2 && (best_score - second_score) >= 2) {
        FA_HM_RET(best_r);
    }
    return fa_hm_pick_default(allowed, n_read, default_r, r_ipa);
}

static inline const char *fa_homograph_resolve(const FaHomograph *hb, const char *clause,
                                                        const char *match_ptr, size_t match_bytes) {
    FaHomoClauseCtx ctx;
    fa_homo_clause_init(&ctx, hb, clause);
    const char *res = fa_homograph_resolve_ctx(&ctx, match_ptr, match_bytes, 0);
    fa_homo_clause_free(&ctx);
    return res;
}

/* ---- ابزارهای حافظه و فایل ---- */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "fatal: malloc(%zu) failed\n", n);
        exit(1);
    }
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}


/* ============================================================
 * بخش ۱: نرمال‌ساز متن فارسی، اعداد، تاریخ، علائم و لاتین
 * ============================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} FaBuf;

typedef struct {
    uint32_t *data;
    size_t    len;
    size_t    cap;
} FaU32Buf;

static void fabuf_init(FaBuf *b, size_t cap) {
    b->cap  = cap < 64 ? 64 : cap;
    b->data = (char *)xmalloc(b->cap);
    b->len  = 0;
    b->data[0] = '\0';
}

static void fabuf_grow(FaBuf *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return;
    while (b->len + add + 1 > b->cap) b->cap *= 2;
    b->data = (char *)realloc(b->data, b->cap);
    if (!b->data) {
        fprintf(stderr, "fatal: realloc failed\n");
        exit(1);
    }
}

static void fabuf_append_n(FaBuf *b, const char *s, size_t n) {
    if (!s || n == 0) return;
    fabuf_grow(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void fabuf_append(FaBuf *b, const char *s) {
    if (!s) return;
    fabuf_append_n(b, s, strlen(s));
}

static void fabuf_putc(FaBuf *b, char c) {
    fabuf_grow(b, 1);
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

static void fabuf_free(FaBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static void fau32_init(FaU32Buf *b, size_t cap) {
    b->cap  = cap < 64 ? 64 : cap;
    b->data = (uint32_t *)xmalloc(b->cap * sizeof(uint32_t));
    b->len  = 0;
}

static void fau32_push(FaU32Buf *b, uint32_t cp) {
    if (b->len + 1 > b->cap) {
        b->cap *= 2;
        b->data = (uint32_t *)realloc(b->data, b->cap * sizeof(uint32_t));
        if (!b->data) {
            fprintf(stderr, "fatal: realloc failed\n");
            exit(1);
        }
    }
    b->data[b->len++] = cp;
}

static void fau32_free(FaU32Buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static void fa_to32(const char *s, FaU32Buf *out) {
    fau32_init(out, strlen(s) + 8);
    size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            fau32_push(out, (uint32_t)c);
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) |
                          (uint32_t)((unsigned char)s[i + 1] & 0x3F);
            fau32_push(out, cp);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                          ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                          (uint32_t)((unsigned char)s[i + 2] & 0x3F);
            fau32_push(out, cp);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                          ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                          ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) |
                          (uint32_t)((unsigned char)s[i + 3] & 0x3F);
            fau32_push(out, cp);
            i += 4;
        } else {
            i += 1;
        }
    }
}

static void fa_u32_to8(const uint32_t *u, size_t n, FaBuf *out) {
    fabuf_init(out, n * 2 + 8);
    for (size_t i = 0; i < n; i++) {
        uint32_t c = u[i];
        if (c <= 0x7F) {
            fabuf_putc(out, (char)c);
        } else if (c <= 0x7FF) {
            fabuf_putc(out, (char)(0xC0 | (c >> 6)));
            fabuf_putc(out, (char)(0x80 | (c & 0x3F)));
        } else if (c <= 0xFFFF) {
            fabuf_putc(out, (char)(0xE0 | (c >> 12)));
            fabuf_putc(out, (char)(0x80 | ((c >> 6) & 0x3F)));
            fabuf_putc(out, (char)(0x80 | (c & 0x3F)));
        } else {
            fabuf_putc(out, (char)(0xF0 | (c >> 18)));
            fabuf_putc(out, (char)(0x80 | ((c >> 12) & 0x3F)));
            fabuf_putc(out, (char)(0x80 | ((c >> 6) & 0x3F)));
            fabuf_putc(out, (char)(0x80 | (c & 0x3F)));
        }
    }
}

static char *fa_str_replace_all(const char *s, const char *a, const char *b) {
    if (!a || !*a) return xstrdup(s);
    size_t alen = strlen(a), blen = strlen(b);
    size_t cnt = 0;
    const char *p = s;
    while ((p = strstr(p, a)) != NULL) {
        cnt++;
        p += alen;
    }
    if (cnt == 0) return xstrdup(s);

    size_t slen = strlen(s);
    size_t out_len = (blen >= alen)
        ? slen + (blen - alen) * cnt
        : slen - (alen - blen) * cnt;

    char *res = (char *)xmalloc(out_len + 1);
    char *dst = res;
    p = s;
    while (cnt--) {
        const char *hit = strstr(p, a);
        size_t pre = (size_t)(hit - p);
        memcpy(dst, p, pre);
        dst += pre;
        memcpy(dst, b, blen);
        dst += blen;
        p = hit + alen;
    }
    strcpy(dst, p);
    return res;
}

static void fa_replace_inplace(FaBuf *buf, const char *a, const char *b) {
    char *rep = fa_str_replace_all(buf->data, a, b);
    fabuf_free(buf);
    buf->data = rep;
    buf->len  = strlen(rep);
    buf->cap  = buf->len + 1;
}

static int fa_ascii_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static int fa_has_ascii_digit(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p >= '0' && *p <= '9') return 1;
    }
    return 0;
}

static inline char *fa_lower_dup(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)xmalloc(n + 1);
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        out[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
    }
    out[n] = '\0';
    return out;
}

static int fa_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), kl = strlen(suf);
    return sl >= kl && memcmp(s + sl - kl, suf, kl) == 0;
}

static int fa_is_emoji(uint32_t c) {
    return
        (c >= 0x1F600 && c <= 0x1F64F) ||
        (c >= 0x1F300 && c <= 0x1F5FF) ||
        (c >= 0x1F680 && c <= 0x1F6FF) ||
        (c >= 0x1F700 && c <= 0x1F77F) ||
        (c >= 0x1F780 && c <= 0x1F7FF) ||
        (c >= 0x1F800 && c <= 0x1F8FF) ||
        (c >= 0x1F900 && c <= 0x1F9FF) ||
        (c >= 0x1FA00 && c <= 0x1FAFF) ||
        (c >= 0x1F1E6 && c <= 0x1F1FF) ||
        (c >= 0x2600 && c <= 0x26FF) ||
        (c >= 0x2700 && c <= 0x27BF) ||
        (c >= 0x2B50 && c <= 0x2B55);
}


static const char *utf8_next(const char *s, unsigned *cp) {
    unsigned char c = (unsigned char)*s;
    if (c < 0x80) { *cp = c; return s + 1; }
    if ((c >> 5) == 0x06 && s[1]) {
        *cp = ((unsigned)(c & 0x1F) << 6) | (unsigned)(s[1] & 0x3F);
        return s + 2;
    }
    if ((c >> 4) == 0x0E && s[1] && s[2]) {
        *cp = ((unsigned)(c & 0x0F) << 12) | ((unsigned)(s[1] & 0x3F) << 6) | (unsigned)(s[2] & 0x3F);
        return s + 3;
    }
    if ((c >> 3) == 0x1E && s[1] && s[2] && s[3]) {
        *cp = ((unsigned)(c & 0x07) << 18) | ((unsigned)(s[1] & 0x3F) << 12) |
              ((unsigned)(s[2] & 0x3F) << 6) | (unsigned)(s[3] & 0x3F);
        return s + 4;
    }
    *cp = c;
    return s + 1;
}

static int utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

/* ---- بارگذار قواعد G2P فارسی از fa_rules.bin (FG2P v2) ---- */

typedef struct {
    const char     *pool;
    uint32_t        pool_size;
    uint32_t        n_comp_pre;
    uint32_t        n_zpre;
    uint32_t        n_zsuf;
    uint32_t        n_nom;
    uint32_t        n_rom;
    uint32_t        n_clitic;
    uint32_t        n_post;
    uint32_t        n_pre;
    uint32_t        n_curr;
    uint32_t        n_sym;
    uint32_t        n_lat_m;
    uint32_t        n_lat_s;
    uint32_t        n_lat_suf;
    uint32_t        n_kv;
    const uint32_t *comp_offs;
    const uint32_t *zpre_offs;
    const uint32_t *zsuf_offs;
    const uint32_t *nom_offs;
    const uint32_t *rom_offs;
    const uint8_t  *clitic_raw;  /* 24 bytes: 5*u32 + u8 + 3*pad */
    const uint8_t  *post_raw;    /* 8 bytes: from_off, to_off */
    const uint8_t  *pre_raw;     /* 8 bytes: from_off, to_off */
    const uint8_t  *curr_raw;    /* 8 bytes: sym_off, text_off */
    const uint8_t  *sym_raw;     /* 8 bytes: u32 cp, text_off (sorted by cp) */
    const uint8_t  *lat_m_raw;   /* 8 bytes: en_off, fa_off */
    const uint8_t  *lat_s_raw;   /* 8 bytes: u32 ascii_ch, fa_off */
    const uint8_t  *lat_suf_raw; /* 8 bytes: en_off, fa_off */
    const uint8_t  *kv_raw;      /* 8 bytes: key_off, val_off (sorted by key) */
    const uint8_t  *ye_raw;      /* 24 bytes */
    int             loaded;
} FaG2PRules;

static inline const char *fa_rules_str(const FaG2PRules *r, uint32_t off) {
    if (!r || !r->loaded || off == 0xFFFFFFFFu || off >= r->pool_size) return "";
    return r->pool + off;
}

static int fa_g2p_rules_init(FaG2PRules *r, const uint8_t *buf, size_t sz) {
    memset(r, 0, sizeof(*r));
    if (!buf || sz < 128u) return -1;
    if (memcmp(buf, "FG2P", 4) != 0) return -2;
    if (rd_u32_le(buf + 4u) != 2u) return -3;

    uint32_t n_comp    = rd_u32_le(buf + 8u);
    uint32_t n_zpre    = rd_u32_le(buf + 12u);
    uint32_t n_zsuf    = rd_u32_le(buf + 16u);
    uint32_t n_nom     = rd_u32_le(buf + 20u);
    uint32_t n_rom     = rd_u32_le(buf + 24u);
    uint32_t n_cl      = rd_u32_le(buf + 28u);
    uint32_t n_post    = rd_u32_le(buf + 32u);
    uint32_t n_pre     = rd_u32_le(buf + 36u);
    uint32_t n_curr    = rd_u32_le(buf + 40u);
    uint32_t n_sym     = rd_u32_le(buf + 44u);
    uint32_t n_lat_m   = rd_u32_le(buf + 48u);
    uint32_t n_lat_s   = rd_u32_le(buf + 52u);
    uint32_t n_lat_suf = rd_u32_le(buf + 56u);
    uint32_t n_kv      = rd_u32_le(buf + 60u);

    uint32_t comp_off    = rd_u32_le(buf + 64u);
    uint32_t zpre_off    = rd_u32_le(buf + 68u);
    uint32_t zsuf_off    = rd_u32_le(buf + 72u);
    uint32_t nom_off     = rd_u32_le(buf + 76u);
    uint32_t rom_off     = rd_u32_le(buf + 80u);
    uint32_t cl_off      = rd_u32_le(buf + 84u);
    uint32_t post_off    = rd_u32_le(buf + 88u);
    uint32_t pre_off     = rd_u32_le(buf + 92u);
    uint32_t curr_off    = rd_u32_le(buf + 96u);
    uint32_t sym_off     = rd_u32_le(buf + 100u);
    uint32_t lat_m_off   = rd_u32_le(buf + 104u);
    uint32_t lat_s_off   = rd_u32_le(buf + 108u);
    uint32_t lat_suf_off = rd_u32_le(buf + 112u);
    uint32_t kv_off      = rd_u32_le(buf + 116u);
    uint32_t ye_off      = rd_u32_le(buf + 120u);
    uint32_t pool_off    = rd_u32_le(buf + 124u);

    if ((size_t)comp_off    + (size_t)n_comp    * 4u  > sz) return -4;
    if ((size_t)zpre_off    + (size_t)n_zpre    * 4u  > sz) return -5;
    if ((size_t)zsuf_off    + (size_t)n_zsuf    * 4u  > sz) return -6;
    if ((size_t)nom_off     + (size_t)n_nom     * 4u  > sz) return -7;
    if ((size_t)rom_off     + (size_t)n_rom     * 4u  > sz) return -8;
    if ((size_t)cl_off      + (size_t)n_cl      * 24u > sz) return -9;
    if ((size_t)post_off    + (size_t)n_post    * 8u  > sz) return -10;
    if ((size_t)pre_off     + (size_t)n_pre     * 8u  > sz) return -11;
    if ((size_t)curr_off    + (size_t)n_curr    * 8u  > sz) return -12;
    if ((size_t)sym_off     + (size_t)n_sym     * 8u  > sz) return -13;
    if ((size_t)lat_m_off   + (size_t)n_lat_m   * 8u  > sz) return -14;
    if ((size_t)lat_s_off   + (size_t)n_lat_s   * 8u  > sz) return -15;
    if ((size_t)lat_suf_off + (size_t)n_lat_suf * 8u  > sz) return -16;
    if ((size_t)kv_off      + (size_t)n_kv      * 8u  > sz) return -17;
    if ((size_t)ye_off      + 24u                     > sz) return -18;
    if ((size_t)pool_off                              > sz) return -19;

    r->n_comp_pre  = n_comp;
    r->n_zpre      = n_zpre;
    r->n_zsuf      = n_zsuf;
    r->n_nom       = n_nom;
    r->n_rom       = n_rom;
    r->n_clitic    = n_cl;
    r->n_post      = n_post;
    r->n_pre       = n_pre;
    r->n_curr      = n_curr;
    r->n_sym       = n_sym;
    r->n_lat_m     = n_lat_m;
    r->n_lat_s     = n_lat_s;
    r->n_lat_suf   = n_lat_suf;
    r->n_kv        = n_kv;
    r->comp_offs   = (const uint32_t *)(const void *)(buf + comp_off);
    r->zpre_offs   = (const uint32_t *)(const void *)(buf + zpre_off);
    r->zsuf_offs   = (const uint32_t *)(const void *)(buf + zsuf_off);
    r->nom_offs    = (const uint32_t *)(const void *)(buf + nom_off);
    r->rom_offs    = (const uint32_t *)(const void *)(buf + rom_off);
    r->clitic_raw  = buf + cl_off;
    r->post_raw    = buf + post_off;
    r->pre_raw     = buf + pre_off;
    r->curr_raw    = buf + curr_off;
    r->sym_raw     = buf + sym_off;
    r->lat_m_raw   = buf + lat_m_off;
    r->lat_s_raw   = buf + lat_s_off;
    r->lat_suf_raw = buf + lat_suf_off;
    r->kv_raw      = buf + kv_off;
    r->ye_raw      = buf + ye_off;
    r->pool        = (const char *)(buf + pool_off);
    r->pool_size   = (uint32_t)(sz - (size_t)pool_off);
    r->loaded      = 1;
    return 0;
}

static const char *fa_rules_kv(const FaG2PRules *r, const char *key) {
    if (!r || !r->loaded || !key || r->n_kv == 0) return "";
    uint32_t lo = 0, hi = r->n_kv;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *rec = r->kv_raw + (size_t)mid * 8u;
        const char *k = fa_rules_str(r, rd_u32_le(rec));
        int cmp = strcmp(k, key);
        if (cmp == 0) return fa_rules_str(r, rd_u32_le(rec + 4u));
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return "";
}

static const char *fa_rules_kv_idx(const FaG2PRules *r, const char *prefix, int idx) {
    char key[48];
    snprintf(key, sizeof(key), "%s.%d", prefix, idx);
    return fa_rules_kv(r, key);
}

static const char *fa_rules_sym_find(const FaG2PRules *r, uint32_t cp) {
    if (!r || !r->loaded || r->n_sym == 0) return NULL;
    uint32_t lo = 0, hi = r->n_sym;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *rec = r->sym_raw + (size_t)mid * 8u;
        uint32_t mcp = rd_u32_le(rec);
        if (mcp == cp) return fa_rules_str(r, rd_u32_le(rec + 4u));
        if (mcp < cp) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static int fa_rules_list_has_exact(const FaG2PRules *r, const uint32_t *offs, uint32_t cnt,
                                   const char *s, size_t len) {
    if (!r || !r->loaded || !offs || cnt == 0 || !s) return 0;
    for (uint32_t i = 0; i < cnt; i++) {
        const char *it = fa_rules_str(r, offs[i]);
        if (it && strlen(it) == len && memcmp(it, s, len) == 0) return 1;
    }
    return 0;
}

static int fa_rules_list_matches_u32_prefix(const FaG2PRules *r, const uint32_t *offs, uint32_t cnt,
                                            const uint32_t *cps, size_t len) {
    if (!r || !r->loaded || !offs || cnt == 0 || !cps || len == 0) return 0;
    for (uint32_t k = 0; k < cnt; k++) {
        const char *it = fa_rules_str(r, offs[k]);
        if (!it || !*it) continue;
        const unsigned char *p = (const unsigned char *)it;
        size_t i = 0;
        int match = 1;
        while (*p && i < len) {
            unsigned cp = 0;
            p = (const unsigned char *)(const void *)utf8_next((const char *)p, &cp);
            if ((uint32_t)cp != cps[i]) { match = 0; break; }
            i++;
        }
        if (match && *p == '\0') return 1;
    }
    return 0;
}

static int fa_space_list_contains(const char *list_str, const char *word) {
    if (!list_str || !*list_str || !word || !*word) return 0;
    size_t wlen = strlen(word);
    const char *p = list_str;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ' ') p++;
        if ((size_t)(p - st) == wlen && memcmp(st, word, wlen) == 0) return 1;
    }
    return 0;
}

/* ---- تبدیل اعداد، ارز، ساعت، تاریخ و اعداد ترتیبی ---- */

static void fa_under1000(int n, const FaG2PRules *rules, FaBuf *out) {
    fabuf_init(out, 64);
    const char *parts[3];
    int nparts = 0;

    if (n >= 100) {
        parts[nparts++] = fa_rules_kv_idx(rules, "num.hundreds", n / 100);
        n %= 100;
    }
    if (n >= 20) {
        parts[nparts++] = fa_rules_kv_idx(rules, "num.tens", n / 10);
        n %= 10;
    }
    if (n >= 10) {
        parts[nparts++] = fa_rules_kv_idx(rules, "num.teens", n - 10);
        n = 0;
    }
    if (n > 0) {
        parts[nparts++] = fa_rules_kv_idx(rules, "num.ones", n);
    }

    const char *conj = fa_rules_kv(rules, "num.conj");
    for (int i = 0; i < nparts; i++) {
        if (i) fabuf_append(out, conj);
        fabuf_append(out, parts[i]);
    }
}

static void fa_number_words(long long n, const FaG2PRules *rules, FaBuf *out) {
    fabuf_init(out, 128);
    if (n == 0) {
        fabuf_append(out, fa_rules_kv(rules, "num.zero"));
        return;
    }

    static const long long scales_val[4] = {
        1000000000000LL, 1000000000LL, 1000000LL, 1000LL
    };

    FaBuf segs[5];
    int nsegs = 0;

    for (int i = 0; i < 4; i++) {
        if (n >= scales_val[i]) {
            long long cnt = n / scales_val[i];
            n %= scales_val[i];
            fabuf_init(&segs[nsegs], 96);
            if (!(cnt == 1 && scales_val[i] == 1000LL)) {
                FaBuf u;
                fa_under1000((int)cnt, rules, &u);
                fabuf_append(&segs[nsegs], u.data);
                fabuf_putc(&segs[nsegs], ' ');
                fabuf_free(&u);
            }
            fabuf_append(&segs[nsegs], fa_rules_kv_idx(rules, "num.scale", i));
            nsegs++;
        }
    }

    if (n > 0) {
        fa_under1000((int)n, rules, &segs[nsegs]);
        nsegs++;
    }

    const char *conj = fa_rules_kv(rules, "num.conj");
    for (int i = 0; i < nsegs; i++) {
        if (i) fabuf_append(out, conj);
        fabuf_append(out, segs[i].data);
        fabuf_free(&segs[i]);
    }
}

static void fa_digit_words(const char *s, const FaG2PRules *rules, FaBuf *out) {
    fabuf_init(out, strlen(s) * 12 + 8);
    const char *zero_w = fa_rules_kv(rules, "num.zero");
    for (size_t i = 0; s[i]; i++) {
        if (s[i] < '0' || s[i] > '9') continue;
        int d = s[i] - '0';
        if (out->len > 0) fabuf_putc(out, ' ');
        fabuf_append(out, d == 0 ? zero_w : fa_rules_kv_idx(rules, "num.ones", d));
    }
}

static void fa_normalize_digits_and_seps(FaBuf *buf) {
    const unsigned char *s = (const unsigned char *)buf->data;
    size_t n = buf->len;
    int needs = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        unsigned char c0 = s[i], c1 = s[i + 1];
        if ((c0 == 0xDB && c1 >= 0xB0 && c1 <= 0xB9) ||
            (c0 == 0xD9 && ((c1 >= 0xA0 && c1 <= 0xA9) || c1 == 0xAB || c1 == 0xAC))) {
            needs = 1;
            break;
        }
    }
    if (!needs) return;
    char *dst = buf->data;
    size_t w = 0;
    for (size_t i = 0; i < n;) {
        unsigned char c0 = s[i];
        if (i + 1 < n) {
            unsigned char c1 = s[i + 1];
            if (c0 == 0xDB && c1 >= 0xB0 && c1 <= 0xB9) {
                dst[w++] = (char)('0' + (c1 - 0xB0));
                i += 2;
                continue;
            }
            if (c0 == 0xD9) {
                if (c1 >= 0xA0 && c1 <= 0xA9) {
                    dst[w++] = (char)('0' + (c1 - 0xA0));
                    i += 2;
                    continue;
                }
                if (c1 == 0xAB) { dst[w++] = '.'; i += 2; continue; }
                if (c1 == 0xAC) { dst[w++] = ','; i += 2; continue; }
            }
        }
        dst[w++] = (char)c0;
        i++;
    }
    dst[w] = '\0';
    buf->len = w;
}

static int fa_is_digit(char c) { return c >= '0' && c <= '9'; }

static void fa_transform_currencies(FaBuf *buf, const FaG2PRules *rules) {
    if (!rules || !rules->loaded || rules->n_curr == 0) return;
    for (uint32_t ci = 0; ci < rules->n_curr; ci++) {
        const uint8_t *rec = rules->curr_raw + (size_t)ci * 8u;
        const char *sym  = fa_rules_str(rules, rd_u32_le(rec));
        const char *name = fa_rules_str(rules, rd_u32_le(rec + 4u));
        size_t slen = strlen(sym);
        if (slen == 0 || !strstr(buf->data, sym)) continue;

        FaBuf out;
        fabuf_init(&out, buf->len + 32);
        const char *s = buf->data;
        size_t n = strlen(s);
        for (size_t i = 0; i < n;) {
            if (i + slen <= n && memcmp(s + i, sym, slen) == 0) {
                size_t j = i + slen;
                while (j < n && (s[j] == ' ' || s[j] == '\t')) j++;
                if (j < n && fa_is_digit(s[j])) {
                    size_t k = j + 1;
                    while (k < n && (fa_is_digit(s[k]) || s[k] == ',' || s[k] == '.')) k++;
                    fabuf_append_n(&out, s + j, k - j);
                    fabuf_append(&out, name);
                    i = k;
                    continue;
                }
            }
            fabuf_putc(&out, s[i++]);
        }
        fabuf_free(buf);
        *buf = out;
    }
}

static int fa_parse_hour(const char *s, size_t n, size_t pos, size_t *end_pos, char hbuf[4]) {
    if (pos >= n || !fa_is_digit(s[pos])) return 0;
    if (s[pos] == '2' && pos + 1 < n && s[pos + 1] >= '0' && s[pos + 1] <= '3') {
        hbuf[0] = s[pos]; hbuf[1] = s[pos + 1]; hbuf[2] = '\0';
        *end_pos = pos + 2;
        return 1;
    }
    if (s[pos] == '0' || s[pos] == '1') {
        if (pos + 1 < n && fa_is_digit(s[pos + 1])) {
            hbuf[0] = s[pos]; hbuf[1] = s[pos + 1]; hbuf[2] = '\0';
            *end_pos = pos + 2;
            return 1;
        }
        hbuf[0] = s[pos]; hbuf[1] = '\0';
        *end_pos = pos + 1;
        return 1;
    }
    if (s[pos] >= '2' && s[pos] <= '9') {
        hbuf[0] = s[pos]; hbuf[1] = '\0';
        *end_pos = pos + 1;
        return 1;
    }
    return 0;
}

static int fa_parse_min_sec(const char *s, size_t n, size_t pos, size_t *end_pos, char mbuf[4]) {
    if (pos + 1 >= n) return 0;
    if (s[pos] >= '0' && s[pos] <= '5' && fa_is_digit(s[pos + 1])) {
        mbuf[0] = s[pos]; mbuf[1] = s[pos + 1]; mbuf[2] = '\0';
        *end_pos = pos + 2;
        return 1;
    }
    return 0;
}

static void fa_transform_times(FaBuf *buf, const FaG2PRules *rules) {
    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const char *s = buf->data;
    size_t n = strlen(s);
    const char *t_and = fa_rules_kv(rules, "num.time_and");
    const char *t_min = fa_rules_kv(rules, "num.time_minute");
    const char *t_ma  = fa_rules_kv(rules, "num.time_minute_and");
    const char *t_sec = fa_rules_kv(rules, "num.time_second");
    for (size_t i = 0; i < n;) {
        if (i > 0 && fa_is_digit(s[i - 1])) {
            fabuf_putc(&out, s[i++]);
            continue;
        }
        char h[4], m[4], sec[4];
        size_t p1 = 0, p2 = 0, p3 = 0;
        if (fa_parse_hour(s, n, i, &p1, h) && p1 < n && s[p1] == ':' &&
            fa_parse_min_sec(s, n, p1 + 1, &p2, m)) {
            if (p2 < n && s[p2] == ':' && fa_parse_min_sec(s, n, p2 + 1, &p3, sec) &&
                !(p3 < n && fa_is_digit(s[p3]))) {
                fabuf_append(&out, h);
                fabuf_append(&out, t_and);
                fabuf_append(&out, m);
                fabuf_append(&out, t_ma);
                fabuf_append(&out, sec);
                fabuf_append(&out, t_sec);
                i = p3;
                continue;
            }
            if (p2 + 1 < n && s[p2] == '.' && fa_is_digit(s[p2 + 1])) {
                size_t f_end = p2 + 1;
                while (f_end < n && fa_is_digit(s[f_end])) f_end++;
                if (strcmp(h, "00") != 0 && strcmp(h, "0") != 0) {
                    fabuf_append(&out, h);
                    fabuf_append(&out, t_min);
                    fabuf_append(&out, t_and);
                }
                fabuf_append(&out, m);
                fabuf_append_n(&out, s + p2, f_end - p2);
                fabuf_putc(&out, ' ');
                i = f_end;
                continue;
            }
            if (!(p2 < n && (fa_is_digit(s[p2]) || s[p2] == ':'))) {
                if (strcmp(m, "00") == 0) {
                    fabuf_append(&out, h);
                    fabuf_putc(&out, ' ');
                } else {
                    fabuf_append(&out, h);
                    fabuf_append(&out, t_and);
                    fabuf_append(&out, m);
                    fabuf_append(&out, t_min);
                }
                i = p2;
                continue;
            }
        }
        fabuf_putc(&out, s[i++]);
    }
    fabuf_free(buf);
    *buf = out;
}

static void fa_apply_ordinal_ending(FaBuf *spoken, long long val_ord, const FaG2PRules *rules);

static int fa_emit_natural_date(FaBuf *out, long year, long month, long day, const FaG2PRules *rules) {
    if (!rules || !rules->loaded) return 0;
    if (month < 1 || month > 12 || day < 1 || day > 31) return 0;
    int is_jalali = (year >= 1200 && year <= 1599);
    int is_greg   = (year >= 1700 && year <= 2199);
    if (!is_jalali && !is_greg) return 0;

    const char *m_name = fa_rules_kv_idx(rules, is_jalali ? "num.m_fa" : "num.m_en", (int)month);
    if (!m_name || !*m_name) return 0;

    FaBuf day_w;
    fa_number_words(day, rules, &day_w);
    fa_apply_ordinal_ending(&day_w, day, rules);

    char ybuf[16];
    snprintf(ybuf, sizeof(ybuf), "%ld", year);

    fabuf_putc(out, ' ');
    fabuf_append(out, day_w.data);
    fabuf_append_n(out, "\xD9\x90", 2); /* کسرهٔ اضافه پس از روز ترتیبی (مثل دوازدهمِ) */
    fabuf_putc(out, ' ');
    fabuf_append(out, m_name);
    fabuf_append_n(out, "\xD9\x90", 2); /* کسرهٔ اضافه پس از نام ماه (مثل مردادِ) */
    fabuf_putc(out, ' ');
    fabuf_append(out, ybuf);
    fabuf_putc(out, ' ');

    fabuf_free(&day_w);
    return 1;
}

static long fa_parse_small_uint(const char *s, size_t len) {
    long v = 0;
    for (size_t i = 0; i < len; i++) v = v * 10 + (s[i] - '0');
    return v;
}

static void fa_transform_dates_and_slashes(FaBuf *buf, const FaG2PRules *rules) {
    FaBuf out;
    fabuf_init(&out, buf->len + 48);
    const char *s = buf->data;
    size_t n = strlen(s);

    for (size_t i = 0; i < n;) {
        int prev_bound = (i == 0) || (!fa_is_digit(s[i - 1]) && s[i - 1] != '/' && s[i - 1] != '-' && s[i - 1] != '+');
        if (prev_bound && i + 7 < n && fa_is_digit(s[i]) && fa_is_digit(s[i+1]) &&
            fa_is_digit(s[i+2]) && fa_is_digit(s[i+3]) &&
            (s[i+4] == '/' || s[i+4] == '-')) {
            char sep = s[i+4];
            size_t a = i + 5;
            size_t a_end = a;
            while (a_end < n && a_end - a < 2 && fa_is_digit(s[a_end])) a_end++;
            if (a_end > a && a_end < n && s[a_end] == sep) {
                size_t b = a_end + 1;
                size_t b_end = b;
                while (b_end < n && b_end - b < 2 && fa_is_digit(s[b_end])) b_end++;
                int next_bound = (b_end == n) || (!fa_is_digit(s[b_end]) && s[b_end] != sep);
                if (b_end > b && next_bound) {
                    long yv = fa_parse_small_uint(s + i, 4);
                    long mv = fa_parse_small_uint(s + a, a_end - a);
                    long dv = fa_parse_small_uint(s + b, b_end - b);
                    if (!fa_emit_natural_date(&out, yv, mv, dv, rules)) {
                        fabuf_append_n(&out, s + i, 4);
                        fabuf_putc(&out, ' ');
                        fabuf_append_n(&out, s + a, a_end - a);
                        fabuf_putc(&out, ' ');
                        fabuf_append_n(&out, s + b, b_end - b);
                    }
                    i = b_end;
                    continue;
                }
            }
        }
        if (prev_bound && fa_is_digit(s[i])) {
            size_t a_end = i;
            while (a_end < n && a_end - i < 2 && fa_is_digit(s[a_end])) a_end++;
            if (a_end < n && (s[a_end] == '/' || s[a_end] == '-')) {
                char sep = s[a_end];
                size_t b = a_end + 1;
                size_t b_end = b;
                while (b_end < n && b_end - b < 2 && fa_is_digit(s[b_end])) b_end++;
                if (b_end > b && b_end < n && s[b_end] == sep) {
                    size_t y = b_end + 1;
                    size_t y_end = y;
                    while (y_end < n && y_end - y < 4 && fa_is_digit(s[y_end])) y_end++;
                    int more_digits = (y_end < n && (fa_is_digit(s[y_end]) || s[y_end] == sep));
                    if (y_end - y == 4 && !more_digits) {
                        long v1 = fa_parse_small_uint(s + i, a_end - i);
                        long v2 = fa_parse_small_uint(s + b, b_end - b);
                        long yv = fa_parse_small_uint(s + y, 4);
                        long dv = v1, mv = v2;
                        if (yv >= 1700 && yv <= 2199 && v1 >= 1 && v1 <= 12 && v2 > 12 && v2 <= 31) {
                            mv = v1; dv = v2; /* MM/DD/YYYY میلادی */
                        }
                        if (!fa_emit_natural_date(&out, yv, mv, dv, rules)) {
                            fabuf_append_n(&out, s + i, a_end - i);
                            fabuf_putc(&out, ' ');
                            fabuf_append_n(&out, s + b, b_end - b);
                            fabuf_putc(&out, ' ');
                            fabuf_append_n(&out, s + y, 4);
                        }
                        i = y_end;
                        continue;
                    }
                }
            }
        }
        int prev_ok = (i == 0) || (!fa_is_digit(s[i - 1]) && s[i - 1] != '/');
        if (prev_ok && fa_is_digit(s[i])) {
            size_t d1_end = i;
            while (d1_end < n && fa_is_digit(s[d1_end])) d1_end++;
            if (d1_end < n && s[d1_end] == '/' && d1_end + 1 < n && fa_is_digit(s[d1_end + 1])) {
                size_t d2_end = d1_end + 1;
                while (d2_end < n && fa_is_digit(s[d2_end])) d2_end++;
                int next_ok = (d2_end == n) || (!fa_is_digit(s[d2_end]) && s[d2_end] != '/');
                if (next_ok) {
                    size_t l1 = d1_end - i, l2 = d2_end - (d1_end + 1);
                    int is_frac = 0;
                    long v1 = 0, v2 = 0;
                    if (l1 == 1 && l2 == 1 && s[i] != '0' && s[d1_end + 1] != '0') {
                        v1 = s[i] - '0';
                        v2 = s[d1_end + 1] - '0';
                        if (v1 < v2 && (v2 == 2 || v2 == 3 || v2 == 4 || v2 == 8)) {
                            is_frac = 1;
                        }
                    }
                    if (is_frac && rules && rules->loaded) {
                        FaBuf num_w, den_w;
                        fa_number_words(v1, rules, &num_w);
                        fa_number_words(v2, rules, &den_w);
                        fa_apply_ordinal_ending(&den_w, v2, rules);
                        fabuf_putc(&out, ' ');
                        fabuf_append(&out, num_w.data);
                        fabuf_putc(&out, ' ');
                        fabuf_append(&out, den_w.data);
                        fabuf_putc(&out, ' ');
                        fabuf_free(&num_w);
                        fabuf_free(&den_w);
                    } else {
                        fabuf_append_n(&out, s + i, l1);
                        fabuf_putc(&out, '.');
                        fabuf_append_n(&out, s + d1_end + 1, l2);
                    }
                    i = d2_end;
                    continue;
                }
            }
        }
        fabuf_putc(&out, s[i++]);
    }

    fabuf_free(buf);
    *buf = out;
    fa_replace_inplace(buf, "/", " ");
}

static void fa_transform_thousands_and_neg(FaBuf *buf, const FaG2PRules *rules) {
    FaBuf out;
    fabuf_init(&out, buf->len + 16);
    const char *s = buf->data;
    size_t n = strlen(s);
    for (size_t i = 0; i < n; i++) {
        if (i > 0 && fa_is_digit(s[i - 1]) && s[i] == ',' && i + 3 < n &&
            fa_is_digit(s[i + 1]) && fa_is_digit(s[i + 2]) && fa_is_digit(s[i + 3]) &&
            (i + 4 == n || !fa_is_digit(s[i + 4]))) {
            continue;
        }
        fabuf_putc(&out, s[i]);
    }
    fabuf_free(buf);
    *buf = out;

    const char *minus_w = fa_rules_kv(rules, "num.minus");
    const char *plus_w  = fa_rules_kv(rules, "num.plus");

    fabuf_init(&out, buf->len + 24);
    s = buf->data;
    n = strlen(s);
    for (size_t i = 0; i < n;) {
        int pre_ok = (i == 0) || s[i - 1] == ' ' || s[i - 1] == '\t' ||
                     s[i - 1] == '\r' || s[i - 1] == '\n' ||
                     s[i - 1] == '(' || s[i - 1] == '=' || s[i - 1] == ':' || s[i - 1] == '^';
        if (pre_ok && s[i] == '-' && i + 1 < n && fa_is_digit(s[i + 1])) {
            fabuf_append(&out, minus_w);
            i += 1;
            continue;
        }
        if (pre_ok && s[i] == '+' && i + 1 < n && fa_is_digit(s[i + 1])) {
            fabuf_append(&out, plus_w);
            i += 1;
            continue;
        }
        if (pre_ok && i + 3 < n &&
            (unsigned char)s[i] == 0xE2 && (unsigned char)s[i+1] == 0x88 &&
            (unsigned char)s[i+2] == 0x92 && fa_is_digit(s[i+3])) {
            fabuf_append(&out, minus_w);
            i += 3;
            continue;
        }
        fabuf_putc(&out, s[i++]);
    }
    fabuf_free(buf);
    *buf = out;
}

static void fa_transform_ranges(FaBuf *buf, const FaG2PRules *rules) {
    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const char *s = buf->data;
    size_t n = strlen(s);
    const char *range_to = fa_rules_kv(rules, "num.range_to");
    for (size_t i = 0; i < n;) {
        if (fa_is_digit(s[i])) {
            size_t d1_end = i;
            while (d1_end < n && fa_is_digit(s[d1_end])) d1_end++;
            size_t sep = d1_end;
            while (sep < n && s[sep] == ' ') sep++;
            size_t sep_len = 0;
            if (sep < n && s[sep] == '-') sep_len = 1;
            else if (sep + 3 <= n && (unsigned char)s[sep] == 0xE2 &&
                     (unsigned char)s[sep + 1] == 0x80 &&
                     ((unsigned char)s[sep + 2] == 0x93 || (unsigned char)s[sep + 2] == 0x94)) {
                sep_len = 3;
            }
            if (sep_len > 0) {
                size_t d2 = sep + sep_len;
                while (d2 < n && s[d2] == ' ') d2++;
                if (d2 < n && fa_is_digit(s[d2])) {
                    size_t d2_end = d2;
                    while (d2_end < n && fa_is_digit(s[d2_end])) d2_end++;
                    size_t l1 = d1_end - i;
                    size_t l2 = d2_end - d2;
                    /* شماره تلفن بین‌المللی (+98-21-88776655): کد کشور + بقیه رقم‌به‌رقم */
                    if (i > 0 && s[i - 1] == '+' && l1 <= 3 && l2 >= 2 && l2 <= 4 &&
                        d2_end + 1 < n && s[d2_end] == '-' && fa_is_digit(s[d2_end + 1])) {
                        size_t d3_start = d2_end + 1;
                        size_t d3_end = d3_start;
                        while (d3_end < n && fa_is_digit(s[d3_end])) d3_end++;
                        if (d3_end - d3_start >= 6) {
                            fabuf_append_n(&out, s + i, l1);
                            fabuf_putc(&out, ' ');
                            for (size_t pcur = d2; pcur < d3_end; pcur++) {
                                if (fa_is_digit(s[pcur])) {
                                    FaBuf dw;
                                    char one[2] = { s[pcur], '\0' };
                                    fa_digit_words(one, rules, &dw);
                                    fabuf_append(&out, dw.data);
                                    fabuf_putc(&out, ' ');
                                    fabuf_free(&dw);
                                }
                            }
                            i = d3_end;
                            continue;
                        }
                    }
                    /* شماره تلفن خط‌تیره‌دار (021-88776655 یا 0912-345-6789): رقم‌به‌رقم، نه «تا» */
                    if (s[i] == '0' && l1 >= 3 && l1 <= 4 && l2 >= 3) {
                        size_t phone_end = d2_end;
                        size_t pcur = i;
                        if (phone_end + 1 < n && s[phone_end] == '-' && fa_is_digit(s[phone_end + 1])) {
                            phone_end++;
                            while (phone_end < n && fa_is_digit(s[phone_end])) phone_end++;
                        }
                        fabuf_putc(&out, ' ');
                        while (pcur < phone_end) {
                            if (fa_is_digit(s[pcur])) {
                                FaBuf dw;
                                char one[2] = { s[pcur], '\0' };
                                fa_digit_words(one, rules, &dw);
                                fabuf_append(&out, dw.data);
                                fabuf_putc(&out, ' ');
                                fabuf_free(&dw);
                            }
                            pcur++;
                        }
                        i = phone_end;
                        continue;
                    }
                    /* تفریق ریاضی فاصله‌دار فقط در بافت ریاضی (وجود =، +، *، ^، <، >، ( یا ) کنار عبارت)، نه در بازه‌های متنی مثل «بند ۱۴ - ۱۵» */
                    int has_math_ctx = 0;
                    if (sep > d1_end && d2 > sep + sep_len && !(l1 == 4 && l2 == 4)) {
                        size_t b = i;
                        while (b > 0 && s[b - 1] == ' ') b--;
                        if (b > 0) {
                            char pc = s[b - 1];
                            if (pc == '=' || pc == '+' || pc == '*' || pc == '(' || pc == '^' || pc == '<' || pc == '>')
                                has_math_ctx = 1;
                        }
                        size_t f = d2_end;
                        while (f < n && s[f] == ' ') f++;
                        if (f < n) {
                            char nc = s[f];
                            if (nc == '=' || nc == '+' || nc == '*' || nc == ')' || nc == '^' || nc == '<' || nc == '>')
                                has_math_ctx = 1;
                        }
                    }
                    if (has_math_ctx) {
                        const char *sub_w = fa_rules_kv(rules, "sym.subtract");
                        fabuf_append_n(&out, s + i, l1);
                        fabuf_append(&out, (sub_w && *sub_w) ? sub_w : " ");
                        fabuf_append_n(&out, s + d2, l2);
                        i = d2_end;
                        continue;
                    }
                    /* نتیجهٔ ورزشی (مثل 2-2، 3-1، 4-0، 1-0، 25-21، 25-23): اگر عدد اول >= دوم باشد، «بر» نه «تا» */
                    int is_score = 0;
                    if (l1 <= 3 && l2 <= 3 && !(l1 > 1 && s[i] == '0') && !(l2 > 1 && s[d2] == '0')) {
                        long v1 = strtol(s + i, NULL, 10);
                        long v2 = strtol(s + d2, NULL, 10);
                        if (v1 >= v2) is_score = 1;
                    }
                    const char *bar_w = fa_rules_kv(rules, "num.score_bar");
                    const char *sep_w = is_score
                        ? ((bar_w && *bar_w) ? bar_w : " ")
                        : ((range_to && *range_to) ? range_to : " ");
                    fabuf_append_n(&out, s + i, l1);
                    fabuf_append(&out, sep_w);
                    fabuf_append_n(&out, s + d2, l2);
                    i = d2_end;
                    continue;
                }
                /* تفریق ریاضی عدد از متغیر یا پرانتز (مثل a^2 - b^2 یا 10 - x) */
                if (sep > d1_end && d2 > sep + sep_len && d2 < n &&
                    (fa_ascii_alpha((unsigned char)s[d2]) || s[d2] == '(')) {
                    fabuf_append_n(&out, s + i, d1_end - i);
                    fabuf_append(&out, fa_rules_kv(rules, "sym.subtract"));
                    i = d2;
                    continue;
                }
            }
            fabuf_append_n(&out, s + i, d1_end - i);
            i = d1_end;
            continue;
        }
        fabuf_putc(&out, s[i++]);
    }
    fabuf_free(buf);
    *buf = out;
}

static void fa_apply_ordinal_ending(FaBuf *spoken, long long val_ord, const FaG2PRules *rules) {
    const char *ord_first   = fa_rules_kv(rules, "ord.first");
    const char *ord_ninth   = fa_rules_kv(rules, "ord.ninth");
    const char *ord_third   = fa_rules_kv(rules, "ord.third");
    const char *ord_three   = fa_rules_kv(rules, "ord.three");
    const char *ord_thirty  = fa_rules_kv(rules, "ord.thirty");
    const char *ord_zwnj_am = fa_rules_kv(rules, "ord.zwnj_am");
    const char *ord_m       = fa_rules_kv(rules, "ord.m");
    const char *nine_tok    = fa_rules_kv_idx(rules, "num.ones", 9);

    if (val_ord == 1) {
        spoken->len = 0;
        spoken->data[0] = '\0';
        fabuf_append(spoken, ord_first);
    } else if (*nine_tok && fa_ends_with(spoken->data, nine_tok)) {
        spoken->len -= strlen(nine_tok);
        spoken->data[spoken->len] = '\0';
        fabuf_append(spoken, ord_ninth);
    } else if (*ord_three && fa_ends_with(spoken->data, ord_three)) {
        spoken->len -= strlen(ord_three);
        spoken->data[spoken->len] = '\0';
        fabuf_append(spoken, ord_third);
    } else if (*ord_thirty && fa_ends_with(spoken->data, ord_thirty)) {
        fabuf_append(spoken, ord_zwnj_am);
    } else {
        fabuf_append(spoken, ord_m);
    }
}

static void fa_numbers_to_words(FaBuf *buf, const FaG2PRules *rules) {
    fa_normalize_digits_and_seps(buf);
    if (!fa_has_ascii_digit(buf->data)) return;

    fa_transform_currencies(buf, rules);
    fa_transform_times(buf, rules);
    fa_transform_dates_and_slashes(buf, rules);
    fa_transform_ranges(buf, rules);
    fa_transform_thousands_and_neg(buf, rules);

    const char *dec_pt = fa_rules_kv(rules, "num.decimal_point");
    const char *ord_am = fa_rules_kv(rules, "ord.am");
    const char *ord_om = fa_rules_kv(rules, "ord.om");
    const char *ord_m  = fa_rules_kv(rules, "ord.m");
    size_t am_len = strlen(ord_am), om_len = strlen(ord_om), m_len = strlen(ord_m);

    FaBuf out;
    fabuf_init(&out, buf->len * 3 + 64);
    const char *s = buf->data;
    size_t n = strlen(s);

    for (size_t i = 0; i < n;) {
        if (!fa_is_digit(s[i])) {
            fabuf_putc(&out, s[i++]);
            continue;
        }
        size_t w_start = i;
        while (i < n && fa_is_digit(s[i])) i++;
        size_t w_len = i - w_start;

        char *whole = (char *)xmalloc(w_len + 1);
        memcpy(whole, s + w_start, w_len);
        whole[w_len] = '\0';

        char *frac = NULL;
        size_t frac_len = 0;
        int prev_is_dot = (w_start > 0 && s[w_start - 1] == '.');
        if (!prev_is_dot && i + 1 < n && s[i] == '.' && fa_is_digit(s[i + 1])) {
            size_t f_start = i + 1;
            size_t f_end = f_start;
            while (f_end < n && fa_is_digit(s[f_end])) f_end++;
            int next_is_dot_digit = (f_end + 1 < n && s[f_end] == '.' && fa_is_digit(s[f_end + 1]));
            if (next_is_dot_digit) {
                /* شماره نسخه (v2.4.1) یا آدرس IP (192.168.1.1): بخش‌ها را با «نقطه» و فاصلهٔ امن بخوان */
                FaBuf chain;
                fabuf_init(&chain, 64);
                size_t seg_p = w_start;
                int first_seg = 1;
                while (seg_p < n && fa_is_digit(s[seg_p])) {
                    size_t seg_e = seg_p;
                    while (seg_e < n && fa_is_digit(s[seg_e])) seg_e++;
                    char seg_buf[32];
                    size_t sl = seg_e - seg_p;
                    if (sl >= sizeof(seg_buf)) sl = sizeof(seg_buf) - 1;
                    memcpy(seg_buf, s + seg_p, sl);
                    seg_buf[sl] = '\0';
                    if (!first_seg) { const char *dw = fa_rules_kv(rules, "num.dot"); fabuf_append(&chain, (dw && *dw) ? dw : " "); }
                    first_seg = 0;
                    FaBuf sw;
                    fa_number_words(strtoll(seg_buf, NULL, 10), rules, &sw);
                    fabuf_append(&chain, sw.data);
                    fabuf_free(&sw);
                    seg_p = seg_e;
                    if (seg_p + 1 < n && s[seg_p] == '.' && fa_is_digit(s[seg_p + 1])) {
                        seg_p++;
                    } else {
                        break;
                    }
                }
                fabuf_putc(&out, ' ');
                fabuf_append(&out, chain.data);
                fabuf_putc(&out, ' ');
                fabuf_free(&chain);
                free(whole);
                i = seg_p;
                continue;
            } else {
                frac_len = f_end - f_start;
                frac = (char *)xmalloc(frac_len + 1);
                memcpy(frac, s + f_start, frac_len);
                frac[frac_len] = '\0';
                i = f_end;
            }
        } else if (!prev_is_dot) {
            /* نگارش اعشار با کامای چسبیده بین دو عدد فارسی/لاتین (۸,۴ یا ۳,۱۴ یا ۸،۴):
             * فقط وقتی بدون فاصله، غیرتکراری (نه فهرست مثل ۱,۲,۳) و دارای ۱ یا ۲ رقم اعشار باشد
             * (جداکنندهٔ ۳رقمی هزارگان مثل ۱,۰۰۰ و ۱۲,۵۰۰ پیش‌تر در fa_transform_thousands_and_neg پردازش شده است) */
            int prev_is_comma = (w_start > 0 && s[w_start - 1] == ',') ||
                                (w_start >= 2 && (unsigned char)s[w_start - 2] == 0xD8 && (unsigned char)s[w_start - 1] == 0x8C);
            size_t c_sep = 0;
            if (!prev_is_comma) {
                if (i + 1 < n && s[i] == ',' && fa_is_digit(s[i + 1])) c_sep = 1;
                else if (i + 2 < n && (unsigned char)s[i] == 0xD8 && (unsigned char)s[i + 1] == 0x8C && fa_is_digit(s[i + 2])) c_sep = 2;
            }
            if (c_sep > 0) {
                size_t f_start = i + c_sep;
                size_t f_end = f_start;
                while (f_end < n && fa_is_digit(s[f_end])) f_end++;
                size_t fl = f_end - f_start;
                int next_is_comma_digit = (f_end + 1 < n && s[f_end] == ',' && fa_is_digit(s[f_end + 1])) ||
                                          (f_end + 2 < n && (unsigned char)s[f_end] == 0xD8 && (unsigned char)s[f_end + 1] == 0x8C && fa_is_digit(s[f_end + 2]));
                if ((fl == 1 || fl == 2) && !next_is_comma_digit) {
                    frac_len = fl;
                    frac = (char *)xmalloc(frac_len + 1);
                    memcpy(frac, s + f_start, frac_len);
                    frac[frac_len] = '\0';
                    i = f_end;
                }
            }
        }

        size_t nz = 0;
        while (nz < w_len && whole[nz] == '0') nz++;
        const char *w_trim = (nz == w_len) ? "0" : (whole + nz);

        FaBuf spoken;
        if (w_len > 15 || (w_len > 2 && whole[0] == '0')) {
            fa_digit_words(whole, rules, &spoken);
            if (frac && frac_len > 0) {
                FaBuf fsp;
                fa_digit_words(frac, rules, &fsp);
                fabuf_putc(&spoken, ' ');
                fabuf_append(&spoken, fsp.data);
                fabuf_free(&fsp);
            }
        } else {
            long long val = strtoll(w_trim, NULL, 10);
            fa_number_words(val, rules, &spoken);
            if (frac && frac_len > 0) {
                char *f = xstrdup(frac);
                size_t fl = strlen(f);
                while (fl > 0 && f[fl - 1] == '0') f[--fl] = '\0';
                if (fl > 0) {
                    const char *unit = "";
                    if (fl >= 1 && fl <= 3) unit = fa_rules_kv_idx(rules, "num.frac", (int)fl - 1);

                    fabuf_append(&spoken, dec_pt);
                    if (*unit) {
                        FaBuf fnw;
                        fa_number_words(strtoll(f, NULL, 10), rules, &fnw);
                        fabuf_append(&spoken, fnw.data);
                        fabuf_putc(&spoken, ' ');
                        fabuf_append(&spoken, unit);
                        fabuf_free(&fnw);
                    } else {
                        FaBuf fdw;
                        fa_digit_words(f, rules, &fdw);
                        fabuf_append(&spoken, fdw.data);
                        fabuf_free(&fdw);
                    }
                }
                free(f);
            }
        }

        if (!frac && w_len <= 15 && !(w_len > 2 && whole[0] == '0')) {
            size_t j = i;
            if (j + 3 <= n && (unsigned char)s[j] == 0xE2 &&
                (unsigned char)s[j + 1] == 0x80 && (unsigned char)s[j + 2] == 0x8C) {
                j += 3;
            }
            size_t suf_len = 0;
            if (am_len > 0 && j + am_len <= n && memcmp(s + j, ord_am, am_len) == 0) suf_len = am_len;
            else if (om_len > 0 && j + om_len <= n && memcmp(s + j, ord_om, om_len) == 0) suf_len = om_len;
            else if (m_len > 0 && j + m_len <= n && memcmp(s + j, ord_m, m_len) == 0) suf_len = m_len;

            if (suf_len > 0) {
                size_t after = j + suf_len;
                int boundary_ok = (after == n);
                if (!boundary_ok) {
                    unsigned char nc = (unsigned char)s[after];
                    if (nc == ' ' || nc == '\t' || nc == '\r' || nc == '\n' ||
                        nc == '.' || nc == ',' || nc == '!' || nc == '?' ||
                        nc == ':' || nc == ';' || nc == ')' || nc == ']' ||
                        (after + 2 <= n && nc == 0xD8 &&
                         ((unsigned char)s[after + 1] == 0x8C ||
                          (unsigned char)s[after + 1] == 0x9B ||
                          (unsigned char)s[after + 1] == 0x9F))) {
                        boundary_ok = 1;
                    }
                }
                if (boundary_ok) {
                    fa_apply_ordinal_ending(&spoken, strtoll(w_trim, NULL, 10), rules);
                    i = after;
                }
            }
        }

        fabuf_putc(&out, ' ');
        fabuf_append(&out, spoken.data);
        fabuf_putc(&out, ' ');

        fabuf_free(&spoken);
        free(whole);
        free(frac);
    }

    fabuf_free(buf);
    *buf = out;
}

static void fa_fold_arabic_and_urdu(FaBuf *buf) {
    FaU32Buf in, out;
    fa_to32(buf->data, &in);
    fau32_init(&out, in.len + 16);

    for (size_t i = 0; i < in.len; i++) {
        uint32_t c = in.data[i];
        if (c == 0xFEF5 || c == 0xFEF6) {
            fau32_push(&out, 0x0644);
            fau32_push(&out, 0x0622);
            continue;
        }
        if (c >= 0xFEF7 && c <= 0xFEFC) {
            fau32_push(&out, 0x0644);
            fau32_push(&out, 0x0627);
            continue;
        }
        if (c == 0xFE80 || c == 0x0640) continue;

        if (c == 0xFE81 || c == 0xFE82) c = 0x0622;
        else if (c == 0xFE83 || c == 0xFE84 || c == 0xFE87 || c == 0xFE88 ||
                 c == 0xFE8D || c == 0xFE8E) c = 0x0627;
        else if (c == 0xFE85 || c == 0xFE86 || c == 0xFEED || c == 0xFEEE) c = 0x0648;
        else if (c >= 0xFE89 && c <= 0xFE8C) c = 0x0626;
        else if (c >= 0xFE8F && c <= 0xFE92) c = 0x0628;
        else if (c == 0xFE93 || c == 0xFE94 || (c >= 0xFEE9 && c <= 0xFEEC)) c = 0x0647;
        else if (c >= 0xFE95 && c <= 0xFE98) c = 0x062A;
        else if (c >= 0xFE99 && c <= 0xFE9C) c = 0x062B;
        else if (c >= 0xFE9D && c <= 0xFEA0) c = 0x062C;
        else if (c >= 0xFEA1 && c <= 0xFEA4) c = 0x062D;
        else if (c >= 0xFEA5 && c <= 0xFEA8) c = 0x062E;
        else if (c == 0xFEA9 || c == 0xFEAA) c = 0x062F;
        else if (c == 0xFEAB || c == 0xFEAC) c = 0x0630;
        else if (c == 0xFEAD || c == 0xFEAE) c = 0x0631;
        else if (c == 0xFEAF || c == 0xFEB0) c = 0x0632;
        else if (c >= 0xFEB1 && c <= 0xFEB4) c = 0x0633;
        else if (c >= 0xFEB5 && c <= 0xFEB8) c = 0x0634;
        else if (c >= 0xFEB9 && c <= 0xFEBC) c = 0x0635;
        else if (c >= 0xFEBD && c <= 0xFEC0) c = 0x0636;
        else if (c >= 0xFEC1 && c <= 0xFEC4) c = 0x0637;
        else if (c >= 0xFEC5 && c <= 0xFEC8) c = 0x0638;
        else if (c >= 0xFEC9 && c <= 0xFECC) c = 0x0639;
        else if (c >= 0xFECD && c <= 0xFED0) c = 0x063A;
        else if (c >= 0xFED1 && c <= 0xFED4) c = 0x0641;
        else if (c >= 0xFED5 && c <= 0xFED8) c = 0x0642;
        else if (c >= 0xFED9 && c <= 0xFEDC) c = 0x06A9;
        else if (c >= 0xFEDD && c <= 0xFEE0) c = 0x0644;
        else if (c >= 0xFEE1 && c <= 0xFEE4) c = 0x0645;
        else if (c >= 0xFEE5 && c <= 0xFEE8) c = 0x0646;
        else if (c >= 0xFEEF && c <= 0xFEF4) c = 0x06CC;
        else if (c >= 0xFB56 && c <= 0xFB59) c = 0x067E;
        else if (c >= 0xFB7A && c <= 0xFB7D) c = 0x0686;
        else if (c == 0xFB8A || c == 0xFB8B) c = 0x0698;
        else if (c >= 0xFB8E && c <= 0xFB91) c = 0x06A9;
        else if (c >= 0xFB92 && c <= 0xFB95) c = 0x06AF;
        else if (c >= 0xFBFC && c <= 0xFBFF) c = 0x06CC;
        else if (c == 0x0679) c = 0x062A;
        else if (c == 0x0688) c = 0x062F;
        else if (c == 0x0691) c = 0x0631;
        else if (c == 0x06BA) c = 0x0646;
        else if (c == 0x06BE || c == 0x06C1 || c == 0x06C2 || c == 0x06D5 ||
                 c == 0xFBA6 || c == 0xFBA7 || c == 0xFBA8 || c == 0xFBA9) c = 0x0647;
        else if (c == 0x06C3) c = 0x062A;
        else if (c == 0x06D2 || c == 0x06D3) c = 0x06CC;
        else if (c == 0x06C6) c = 0x0648;
        else if (c == 0x0670) c = 0x0627;

        fau32_push(&out, c);
    }

    fabuf_free(buf);
    fa_u32_to8(out.data, out.len, buf);
    fau32_free(&in);
    fau32_free(&out);
}

static void fa_strip_urls(FaBuf *buf) {
    if (!strstr(buf->data, "http") && !strstr(buf->data, "www.")) return;
    FaBuf out;
    fabuf_init(&out, buf->len + 1);
    const char *s = buf->data;
    size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        int hit = 0;
        if (i + 7 <= n && memcmp(s + i, "http://", 7) == 0) hit = 1;
        else if (i + 8 <= n && memcmp(s + i, "https://", 8) == 0) hit = 1;
        else if (i + 4 <= n && memcmp(s + i, "www.", 4) == 0) hit = 1;

        if (hit) {
            while (i < n && s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n')
                i++;
        } else {
            fabuf_putc(&out, s[i++]);
        }
    }
    fabuf_free(buf);
    *buf = out;
}


static int fa_ends_with_clause_punct(const char *s, size_t len) {
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
    if (len == 0) return 1; /* ابتدای متن: نقطه درج نشود */
    unsigned char last = (unsigned char)s[len - 1];
    if (last == '.' || last == '!' || last == '?' ||
        last == ':' || last == ';' || last == ',') return 1;
    if (len >= 2 && (unsigned char)s[len - 2] == 0xD8 &&
        (last == 0x8C || last == 0x9B || last == 0x9F)) { /* ، ؛ ؟ */
        return 1;
    }
    return 0;
}

static void fa_normalize_newlines(FaBuf *buf) {
    if (!strchr(buf->data, '\n') && !strchr(buf->data, '\r')) return;
    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const char *s = buf->data;
    size_t n = strlen(s);
    size_t i = 0;

    while (i < n) {
        if (s[i] == '\r' || s[i] == '\n') {
            /* مصرف تمام خطوط خالی و فاصله‌های بین آن‌ها */
            while (i < n && (s[i] == '\r' || s[i] == '\n' || s[i] == ' ' || s[i] == '\t')) {
                i++;
            }
            /* اگر هنوز متنی بعد از شکست خط وجود دارد */
            if (i < n && out.len > 0) {
                while (out.len > 0 && (out.data[out.len - 1] == ' ' || out.data[out.len - 1] == '\t')) {
                    out.data[--out.len] = '\0';
                }
                if (out.len > 0) {
                    if (!fa_ends_with_clause_punct(out.data, out.len)) {
                        fabuf_putc(&out, '.');
                    }
                    fabuf_putc(&out, ' ');
                }
            }
            continue;
        }
        fabuf_putc(&out, s[i++]);
    }
    fabuf_free(buf);
    *buf = out;
}


static void fa_clean_pre_numbers(FaBuf *buf, const FaG2PRules *rules) {
    if (rules && rules->loaded && rules->n_pre > 0) {
        for (uint32_t i = 0; i < rules->n_pre; i++) {
            const uint8_t *rec = rules->pre_raw + (size_t)i * 8u;
            const char *frm = fa_rules_str(rules, rd_u32_le(rec));
            const char *to  = fa_rules_str(rules, rd_u32_le(rec + 4u));
            if (*frm && strstr(buf->data, frm)) {
                fa_replace_inplace(buf, frm, to);
            }
        }
    }

    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const unsigned char *s = (const unsigned char *)buf->data;
    size_t n = buf->len;

    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        /* هٔ -> هِ (کسرهٔ اضافهٔ صریح؛ از تداخل ـیهٔ -> eːiː و شکست هم‌نبشت جلوگیری می‌کند) */
        if (c == 0xD9 && i + 4 <= n && s[i+1] == 0x87 && s[i+2] == 0xD9 && s[i+3] == 0x94) {
            fabuf_append_n(&out, "\xD9\x87\xD9\x90", 4);
            i += 4;
            continue;
        }
        /* ٔ مستقل -> حذف */
        if (c == 0xD9 && i + 1 < n && s[i+1] == 0x94) {
            i += 2;
            continue;
        }
        /* اً و ً -> U+E003 */
        if (c == 0xD8 && i + 4 <= n && s[i+1] == 0xA7 && s[i+2] == 0xD9 && s[i+3] == 0x8B) {
            fabuf_append_n(&out, "\xEE\x80\x83", 3);
            i += 4;
            continue;
        }
        if (c == 0xD9 && i + 1 < n && s[i+1] == 0x8B) {
            fabuf_append_n(&out, "\xEE\x80\x83", 3);
            i += 2;
            continue;
        }
        /* ZWNJ + الله -> الله (از fa_rules.bin) */
        if (c == 0xE2 && i + 3 < n && s[i+1] == 0x80 && s[i+2] == 0x8C) {
            const char *allah_w = fa_rules_kv(rules, "sp.allah");
            size_t alen = strlen(allah_w);
            if (alen > 0 && i + 3 + alen <= n && memcmp(s + i + 3, allah_w, alen) == 0) {
                fabuf_append_n(&out, allah_w, alen);
                i += 3 + alen;
                continue;
            }
        }

        if (c < 0x80) {
            fabuf_putc(&out, (char)c);
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            fabuf_append_n(&out, (const char *)(s + i), 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                          ((uint32_t)(s[i+1] & 0x3F) << 6) |
                          (uint32_t)(s[i+2] & 0x3F);
            if (cp == 0x200C || !fa_is_emoji(cp)) {
                fabuf_append_n(&out, (const char *)(s + i), 3);
            }
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                          ((uint32_t)(s[i+1] & 0x3F) << 12) |
                          ((uint32_t)(s[i+2] & 0x3F) << 6) |
                          (uint32_t)(s[i+3] & 0x3F);
            if (!fa_is_emoji(cp)) {
                fabuf_append_n(&out, (const char *)(s + i), 4);
            }
            i += 4;
        } else {
            i += 1;
        }
    }

    fabuf_free(buf);
    *buf = out;
}

static void fa_clean_post_numbers(FaBuf *buf, const FaG2PRules *rules) {
    const char *pct = fa_rules_kv(rules, "num.percent");
    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const unsigned char *s = (const unsigned char *)buf->data;
    size_t n = buf->len;

    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        if (c < 0x80) {
            switch (c) {
                case '%': fabuf_append(&out, pct); break;
                case ',': fabuf_append_n(&out, "\xD8\x8C", 2); break;
                case '?': fabuf_append_n(&out, "\xD8\x9F", 2); break;
                case ';': fabuf_append_n(&out, "\xD8\x9B", 2); break;
                case '(':
                case ')': fabuf_append(&out, " \xD8\x8C "); break;
                case '-':
                    if (i > 0 && (s[i - 1] == '^' || s[i - 1] == '(') &&
                        i + 1 < n && (fa_ascii_alpha(s[i + 1]) || s[i + 1] == '(')) {
                        fabuf_append(&out, fa_rules_kv(rules, "num.minus"));
                    } else if (i >= 2 && i + 2 < n && s[i - 1] == ' ' && s[i + 1] == ' ' &&
                               (fa_ascii_alpha(s[i - 2]) || s[i - 2] == ')')) {
                        fabuf_append(&out, fa_rules_kv(rules, "sym.subtract"));
                    } else {
                        fabuf_putc(&out, ' ');
                    }
                    break;
                case '/':
                case '\\':
                case '"':
                case '[':
                case ']':
                case '{':
                case '}':
                case '\t': fabuf_putc(&out, ' '); break;
                default: fabuf_putc(&out, (char)c); break;
            }
            i += 1;
            continue;
        }
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[i+1] & 0x3F);
            switch (cp) {
                case 0x066A: fabuf_append(&out, pct); break;
                case 0x0640:
                case 0x064B: case 0x064C: case 0x064D:
                    break;
                case 0x064A: case 0x0649: case 0x06DD: case 0x06D0:
                    fabuf_append_n(&out, "\xDB\x8C", 2); break;
                case 0x0643: case 0x06A3:
                    fabuf_append_n(&out, "\xDA\xA9", 2); break;
                case 0x06D3: case 0x06D5:
                    fabuf_append_n(&out, "\xD9\x87", 2); break;
                case 0x06C0:
                    fabuf_append_n(&out, "\xD9\x87\xD9\x90", 4); break;
                case 0x0671: case 0x06F2: case 0x06F3:
                    fabuf_append_n(&out, "\xD8\xA7", 2); break;
                case 0x0621: case 0x0623: case 0x0624: case 0x0625: case 0x0629:
                    fabuf_append_n(&out, (const char *)(s + i), 2); break;
                case 0x06D4:
                    fabuf_putc(&out, '.'); break;
                case 0x00AB: case 0x00BB:
                    fabuf_putc(&out, ' '); break;
                default:
                    fabuf_append_n(&out, (const char *)(s + i), 2); break;
            }
            i += 2;
            continue;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                          ((uint32_t)(s[i+1] & 0x3F) << 6) |
                          (uint32_t)(s[i+2] & 0x3F);
            switch (cp) {
                case 0x200E: case 0x200F: case 0x202A: case 0x202B: case 0x202C:
                    break;
                case 0x2026: fabuf_putc(&out, '.'); break;
                case 0x2013: case 0x2014: fabuf_append(&out, " \xD8\x8C "); break;
                case 0x2212: case 0x201C: case 0x201D: case 0x2018:
                    fabuf_putc(&out, ' '); break;
                default:
                    fabuf_append_n(&out, (const char *)(s + i), 3); break;
            }
            i += 3;
            continue;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            fabuf_append_n(&out, (const char *)(s + i), 4);
            i += 4;
            continue;
        }
        i += 1;
    }

    fabuf_free(buf);
    *buf = out;
}

static int fa_is_letter_cp(uint32_t c);

/* نشانه‌گذاری نام حروف لاتین فارسی‌نویسی‌شده پیش از خط‌تیره+عدد (مثل اف-۳۵، ام-۱۶، وی-۸، دی-۳، ان-۹۵)
 * با استفاده از جدول sp.latin_code_letters در fa_rules.bin تا با واژه‌های فارسی (اف=ˈof، وی=vˈej، دی=dˈej) اشتباه نشوند */
static void fa_mark_latin_code_letters(FaBuf *buf, const FaG2PRules *rules) {
    if (!buf || !buf->data || !rules || !rules->loaded) return;
    const char *tbl = fa_rules_kv(rules, "sp.latin_code_letters");
    if (!tbl || !*tbl) return;

    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const char *s = buf->data;
    size_t n = buf->len;
    size_t i = 0;
    while (i < n) {
        int at_start = (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\n' || s[i - 1] == '\t' ||
                        s[i - 1] == '(' || s[i - 1] == '[' || s[i - 1] == '"' ||
                        (i >= 2 && (unsigned char)s[i - 2] == 0xC2 && (unsigned char)s[i - 1] == 0xAB));
        if (at_start && i + 5 <= n) {
            size_t j = i;
            size_t letters = 0;
            while (j < n && letters < 3) {
                unsigned cp = 0;
                const char *nx = utf8_next(s + j, &cp);
                if (nx <= s + j || !fa_is_letter_cp(cp)) break;
                j = (size_t)(nx - s);
                letters++;
            }
            if (letters == 2 && j < n) {
                size_t dpos = j;
                int has_dash = 0;
                if (s[dpos] == '-') { dpos += 1; has_dash = 1; }
                else if (dpos + 3 <= n && (unsigned char)s[dpos] == 0xE2 && (unsigned char)s[dpos + 1] == 0x80 &&
                         ((unsigned char)s[dpos + 2] == 0x93 || (unsigned char)s[dpos + 2] == 0x94)) {
                    dpos += 3; has_dash = 1;
                }
                if (has_dash && dpos < n) {
                    int next_digit = (s[dpos] >= '0' && s[dpos] <= '9') ||
                        (dpos + 2 <= n && (unsigned char)s[dpos] == 0xDB &&
                         (unsigned char)s[dpos + 1] >= 0xB0 && (unsigned char)s[dpos + 1] <= 0xB9) ||
                        (dpos + 2 <= n && (unsigned char)s[dpos] == 0xD9 &&
                         (unsigned char)s[dpos + 1] >= 0xA0 && (unsigned char)s[dpos + 1] <= 0xA9);
                    if (next_digit) {
                        size_t wlen = j - i;
                        int in_tbl = 0;
                        const char *cur = tbl;
                        while (*cur) {
                            while (*cur == ' ') cur++;
                            if (!*cur) break;
                            const char *ws = cur, *col = NULL;
                            while (*cur && *cur != ' ') { if (*cur == ':' && !col) col = cur; cur++; }
                            if (col && (size_t)(col - ws) == wlen && memcmp(ws, s + i, wlen) == 0) {
                                in_tbl = 1;
                                break;
                            }
                        }
                        if (in_tbl) {
                            fabuf_append_n(&out, "\xEE\x80\x85", 3);
                            fabuf_append_n(&out, s + i, wlen);
                            fabuf_putc(&out, ' ');
                            i = dpos;
                            continue;
                        }
                    }
                }
            }
        }
        fabuf_putc(&out, s[i++]);
    }
    free(buf->data);
    *buf = out;
}

static void fa_clean_persian(FaBuf *buf, const FaG2PRules *rules) {
    fa_strip_urls(buf);
    fa_fold_arabic_and_urdu(buf);
    fa_mark_latin_code_letters(buf, rules);
    fa_clean_pre_numbers(buf, rules);
    fa_numbers_to_words(buf, rules);
    fa_clean_post_numbers(buf, rules);
    fa_normalize_newlines(buf);
}

static void fa_fold_latin(FaBuf *buf) {
    static const char *const L1[64] = {
        "A","A","A","A","A","A","AE","C","E","E","E","E","I","I","I","I",
        "D","N","O","O","O","O","O",NULL,"O","U","U","U","U","Y","TH","ss",
        "a","a","a","a","a","a","ae","c","e","e","e","e","i","i","i","i",
        "d","n","o","o","o","o","o",NULL,"o","u","u","u","u","y","th","y"
    };
    if (!strstr(buf->data, "\xC3")) return;

    FaU32Buf in, out;
    fa_to32(buf->data, &in);
    fau32_init(&out, in.len * 2 + 4);
    for (size_t i = 0; i < in.len; i++) {
        uint32_t c = in.data[i];
        if (c >= 0xC0 && c <= 0xFF && L1[c - 0xC0]) {
            const char *p = L1[c - 0xC0];
            while (*p) fau32_push(&out, (uint8_t)*p++);
        } else {
            fau32_push(&out, c);
        }
    }
    fabuf_free(buf);
    fa_u32_to8(out.data, out.len, buf);
    fau32_free(&in);
    fau32_free(&out);
}

/* FaLatinDict, fa_latin_init, fa_latin_bsearch, fa_latin_find are provided by en_g2p.h */

/* Legacy Latin-to-Persian transliteration removed; English G2P is handled by en_g2p.h via fa_g2p_stream */

static void fa_normalize_symbols(FaBuf *buf, const FaG2PRules *rules) {
    const char *dot_w  = fa_rules_kv(rules, "sym.dot_between_latin");
    const char *hash_w = fa_rules_kv(rules, "sym.hashtag");

    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const unsigned char *s = (const unsigned char *)buf->data;
    size_t n = buf->len;

    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        if (c < 0x80) {
            if (c == '.') {
                if (i > 0 && i + 1 < n && fa_ascii_alpha(s[i - 1]) && fa_ascii_alpha(s[i + 1])) {
                    fabuf_append(&out, dot_w);
                } else {
                    fabuf_putc(&out, '.');
                }
                i += 1;
                continue;
            }
            if (c == '#') {
                int glued = 0;
                if (i + 1 < n) {
                    unsigned char nx = s[i + 1];
                    if (nx != ' ' && nx != '#' && nx != '\n' &&
                        nx != '*' && nx != '_' && nx != '~' && nx != '^' &&
                        nx != '|' && nx != '\\' && nx != '{' && nx != '}' && nx != '`') {
                        glued = 1;
                    }
                }
                fabuf_append(&out, glued ? hash_w : " ");
                i += 1;
                continue;
            }
            if (c == '^') {
                /* جداسازی تک‌جمله‌ای دوحرفی پیش از توان (مثل ax^2 -> a x به توان 2) */
                if (out.len >= 2 &&
                    out.data[out.len - 2] >= 'a' && out.data[out.len - 2] <= 'z' &&
                    out.data[out.len - 1] >= 'a' && out.data[out.len - 1] <= 'z' &&
                    (out.len == 2 || !fa_ascii_alpha((unsigned char)out.data[out.len - 3]))) {
                    char c2 = out.data[out.len - 1];
                    out.data[out.len - 1] = ' ';
                    fabuf_putc(&out, c2);
                }
                size_t nx_i = i + 1;
                while (nx_i < n && s[nx_i] == ' ') nx_i++;
                if (i > 0 && nx_i < n && s[nx_i] != '\n') {
                    fabuf_append(&out, fa_rules_kv(rules, "sym.power"));
                } else {
                    fabuf_putc(&out, ' ');
                }
                i += 1;
                continue;
            }
            if (c == '*') {
                /* ضرب ریاضی بین دو متغیر تک‌حرفی (مثل T*S یا A * e)، بدون تداخل با مارک‌داون **bold** و *italic* */
                int not_dbl = !(i > 0 && s[i - 1] == '*') && !(i + 1 < n && s[i + 1] == '*');
                int math_mul = 0;
                if (not_dbl && i > 0 && i + 1 < n) {
                    size_t l = i - 1;
                    while (l > 0 && s[l] == ' ') l--;
                    size_t r = i + 1;
                    while (r < n && s[r] == ' ') r++;
                    if (fa_ascii_alpha(s[l]) && r < n && fa_ascii_alpha(s[r])) {
                        int l_single = (l == 0 || !fa_ascii_alpha(s[l - 1]));
                        int r_single = (r + 1 == n || !fa_ascii_alpha(s[r + 1]));
                        if (l_single && r_single) math_mul = 1;
                    }
                }
                if (math_mul) fabuf_append(&out, fa_rules_kv(rules, "sym.multiply"));
                else fabuf_putc(&out, ' ');
                i += 1;
                continue;
            }
            if (c == '_' || c == '~' ||
                c == '|' || c == '\\' || c == '{' || c == '}' || c == '`') {
                fabuf_putc(&out, ' ');
                i += 1;
                continue;
            }
            if (i + 1 < n && s[i + 1] == '=') {
                if (c == '<') {
                    fabuf_append(&out, fa_rules_kv(rules, "sym.lte"));
                    i += 2; continue;
                }
                if (c == '>') {
                    fabuf_append(&out, fa_rules_kv(rules, "sym.gte"));
                    i += 2; continue;
                }
                if (c == '!') {
                    fabuf_append(&out, fa_rules_kv(rules, "sym.neq"));
                    i += 2; continue;
                }
            }
            if (c == '+') {
                /* جمع ریاضی فاصله‌دار (مثل 2 + 3 یا دو + سه) -> از sym.plus_spaced در fa_rules.bin */
                if (i > 0 && i + 1 < n && s[i - 1] == ' ' && s[i + 1] == ' ') {
                    const char *ps = fa_rules_kv(rules, "sym.plus_spaced");
                    if (ps && *ps) {
                        fabuf_append(&out, ps);
                        i += 1;
                        continue;
                    }
                }
            }
            const char *sym_txt = fa_rules_sym_find(rules, (uint32_t)c);
            if (sym_txt) fabuf_append(&out, sym_txt);
            else fabuf_putc(&out, (char)c);
            i += 1;
            continue;
        }
        unsigned cp = 0;
        const char *nx = utf8_next((const char *)(s + i), &cp);
        size_t clen = (size_t)(nx - (const char *)(s + i));
        if (cp == 0x00B0 && i + clen < n) {
            unsigned char unit = s[i + clen];
            int after_alpha = (i + clen + 1 < n && fa_ascii_alpha(s[i + clen + 1]));
            if (!after_alpha && (unit == 'C' || unit == 'c')) {
                fabuf_append(&out, fa_rules_kv(rules, "sym.deg_c"));
                i += clen + 1;
                continue;
            }
            if (!after_alpha && (unit == 'F' || unit == 'f')) {
                fabuf_append(&out, fa_rules_kv(rules, "sym.deg_f"));
                i += clen + 1;
                continue;
            }
        }
        const char *sym_txt = fa_rules_sym_find(rules, (uint32_t)cp);
        if (sym_txt) fabuf_append(&out, sym_txt);
        else fabuf_append_n(&out, (const char *)(s + i), clen);
        i += clen;
    }

    fabuf_free(buf);
    *buf = out;
}

static int fa_is_letter_cp(uint32_t c) {
    static const uint32_t letters[33] = {
        0x0622,0x0627,0x0628,0x067E,0x062A,0x062B,0x062C,0x0686,0x062D,
        0x062E,0x062F,0x0630,0x0631,0x0632,0x0698,0x0633,0x0634,
        0x0635,0x0636,0x0637,0x0638,0x0639,0x063A,0x0641,0x0642,
        0x06A9,0x06AF,0x0644,0x0645,0x0646,0x0648,0x0647,0x06CC
    };
    for (int i = 0; i < 33; i++) {
        if (letters[i] == c) return 1;
    }
    return (c == 0x0626 || c == 0x0621 || c == 0x0623 || c == 0x0624 || c == 0x0625 || c == 0x0629);
}

static int fa_is_diacritic_cp(uint32_t c) {
    return (c >= 0x064E && c <= 0x0652);
}

static int fa_is_punct_cp(uint32_t c) {
    return c == '.' || c == 0x060C || c == ':' ||
           c == 0x061B || c == '!' || c == 0x061F;
}

static int fa_punct_priority(uint32_t c) {
    if (c == '?' || c == 0x061F) return 6;
    if (c == '!')                return 5;
    if (c == '.')                return 4;
    if (c == ':')                return 3;
    if (c == ';' || c == 0x061B) return 2;
    if (c == ',' || c == 0x060C) return 1;
    return 0;
}

static int fa_parse_roman_1_39(const char *s, size_t len) {
    if (len == 0 || len > 7) return 0;
    size_t i = 0;
    int val = 0;
    while (i < len && s[i] == 'X') { val += 10; i++; }
    if (val > 30) return 0;
    if (i + 1 < len && s[i] == 'I' && s[i + 1] == 'X') { val += 9; i += 2; }
    else if (i + 1 < len && s[i] == 'I' && s[i + 1] == 'V') { val += 4; i += 2; }
    else {
        if (i < len && s[i] == 'V') { val += 5; i++; }
        int ones = 0;
        while (i < len && s[i] == 'I') { val += 1; ones++; i++; }
        if (ones > 3) return 0;
    }
    return (i == len) ? val : 0;
}

static int fa_has_roman_context_before(const FaG2PRules *rules, const char *s, size_t pos) {
    while (pos > 0) {
        if (s[pos - 1] == ' ') { pos--; continue; }
        /* رد کردن حرکات/کسرهٔ اضافهٔ پایانی (0x064B..0x0652 -> D9 8B..92) */
        if (pos >= 2 && (unsigned char)s[pos - 2] == 0xD9 &&
            (unsigned char)s[pos - 1] >= 0x8B && (unsigned char)s[pos - 1] <= 0x92) {
            pos -= 2;
            continue;
        }
        break;
    }
    if (!rules || !rules->loaded || !rules->rom_offs || rules->n_rom == 0) return 0;
    for (uint32_t i = 0; i < rules->n_rom; i++) {
        const char *ctx_w = fa_rules_str(rules, rules->rom_offs[i]);
        if (!ctx_w || !*ctx_w) continue;
        size_t clen = strlen(ctx_w);
        if (pos >= clen && memcmp(s + pos - clen, ctx_w, clen) == 0) {
            if (pos == clen || s[pos - clen - 1] == ' ') return 1;
        }
    }
    return 0;
}

static void fa_roman_ordinal_word(int val, const FaG2PRules *rules, FaBuf *out) {
    fa_number_words(val, rules, out);
    fa_apply_ordinal_ending(out, (long long)val, rules);
}

static void fa_transform_roman_numerals(FaBuf *buf, const FaG2PRules *rules) {
    FaBuf out;
    fabuf_init(&out, buf->len + 32);
    const char *s = buf->data;
    size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        if (fa_ascii_alpha((unsigned char)s[i])) {
            size_t start = i;
            while (i < n && (fa_ascii_alpha((unsigned char)s[i]) || fa_is_digit(s[i]))) i++;
            size_t tlen = i - start;
            int all_roman_chars = 1;
            for (size_t k = 0; k < tlen; k++) {
                char c = s[start + k];
                if (c != 'I' && c != 'V' && c != 'X') { all_roman_chars = 0; break; }
            }
            int rval = all_roman_chars ? fa_parse_roman_1_39(s + start, tlen) : 0;
            if (rval > 0) {
                int ctx = fa_has_roman_context_before(rules, out.data, out.len);
                if (ctx || tlen >= 2) {
                    FaBuf rw;
                    if (ctx) fa_roman_ordinal_word(rval, rules, &rw);
                    else     fa_number_words(rval, rules, &rw);
                    fabuf_append(&out, rw.data);
                    fabuf_free(&rw);
                    continue;
                }
            }
            fabuf_append_n(&out, s + start, tlen);
            continue;
        }
        fabuf_putc(&out, s[i++]);
    }
    fabuf_free(buf);
    *buf = out;
}

static int fa_u32_eq_utf8(const uint32_t *cps, size_t len, const char *utf8) {
    size_t i = 0;
    const unsigned char *p = (const unsigned char *)utf8;
    while (*p && i < len) {
        unsigned cp = 0;
        p = (const unsigned char *)(const void *)utf8_next((const char *)p, &cp);
        if ((uint32_t)cp != cps[i]) return 0;
        i++;
    }
    return (*p == '\0' && i == len);
}

static int fa_is_zwnj_vav_prefix(const FaG2PRules *rules, const uint32_t *data, size_t zwnj_idx) {
    size_t s = zwnj_idx;
    while (s > 0 && fa_is_letter_cp(data[s - 1])) s--;
    size_t plen = zwnj_idx - s;
    if (plen == 0 || !rules || !rules->loaded) return 0;
    for (uint32_t k = 0; k < rules->n_zpre; k++) {
        const char *pw = fa_rules_str(rules, rules->zpre_offs[k]);
        if (*pw && fa_u32_eq_utf8(data + s, plen, pw)) return 1;
    }
    return 0;
}

static int fa_is_zwnj_vav_suffix(const FaG2PRules *rules, const uint32_t *data, size_t vav_idx, size_t total_len) {
    size_t e = vav_idx;
    while (e < total_len && fa_is_letter_cp(data[e])) e++;
    size_t slen = e - vav_idx;
    if (slen < 2 || !rules || !rules->loaded) return 0;
    return fa_rules_list_matches_u32_prefix(rules, rules->zsuf_offs, rules->n_zsuf, data + vav_idx, slen);
}

#define FA_VA_MARK "\xEE\x80\x86"

static int fa_vav_is_clause_or_punct_after(const FaG2PRules *rules,
                                           const uint32_t *cps, size_t n, size_t idx) {
    (void)n;
    if (idx == 0) return 1;
    size_t p = idx;
    while (p > 0 && cps[p - 1] == ' ') p--;
    if (p == 0) return 1;

    uint32_t prev = cps[p - 1];
    const char *punct_cfg = fa_rules_kv(rules, "sp.va_after_punct");
    if (punct_cfg && *punct_cfg) {
        FaU32Buf p_cps;
        fa_to32(punct_cfg, &p_cps);
        int hit = 0;
        for (size_t k = 0; k < p_cps.len; k++) {
            if (p_cps.data[k] == prev) { hit = 1; break; }
        }
        fau32_free(&p_cps);
        return hit;
    }

    return (prev == '?' || prev == 0x061F ||
            prev == ',' || prev == 0x060C ||
            prev == ';' || prev == 0x061B ||
            prev == ':' || prev == '!' || prev == '.');
}

static inline const char *fa_dict_find(const FaDict *d, const char *key);

static int fa_vav_is_dict_idiom(const FaDict *d, const char *pw, size_t pl, const char *nw, size_t nl) {
    if (!d || !pw || !nw || pl == 0 || nl == 0 || pl + nl + 8 >= 128) return 0;
    char sp_tri[128], zw_tri[128], jn_tri[128];
    memcpy(sp_tri, pw, pl);
    sp_tri[pl] = ' ';
    sp_tri[pl + 1] = '\xD9'; sp_tri[pl + 2] = '\x88';
    sp_tri[pl + 3] = ' ';
    memcpy(sp_tri + pl + 4, nw, nl + 1);
    memcpy(zw_tri, pw, pl);
    zw_tri[pl] = '\xE2'; zw_tri[pl + 1] = '\x80'; zw_tri[pl + 2] = '\x8C';
    zw_tri[pl + 3] = '\xD9'; zw_tri[pl + 4] = '\x88';
    memcpy(zw_tri + pl + 5, nw, nl + 1);
    memcpy(jn_tri, pw, pl);
    jn_tri[pl] = '\xD9'; jn_tri[pl + 1] = '\x88';
    memcpy(jn_tri + pl + 2, nw, nl + 1);
    return (fa_dict_find(d, sp_tri) != NULL ||
            fa_dict_find(d, zw_tri) != NULL ||
            fa_dict_find(d, jn_tri) != NULL);
}

static int fa_vav_followed_by_prep_conj_pron(const FaDict *d, const FaG2PRules *rules,
                                             const uint32_t *cps, size_t n, size_t vav_idx) {
    if (!rules || !rules->loaded) return 0;
    const char *cfg_list = fa_rules_kv(rules, "sp.va_words");
    if (!cfg_list || !*cfg_list) return 0;

    size_t q = vav_idx + 1;
    while (q < n && (cps[q] == ' ' || cps[q] == 0x200C || cps[q] == 0xE005)) q++;
    if (q >= n) return 0;

    size_t wstart = q;
    while (q < n && fa_is_letter_cp(cps[q])) q++;
    size_t wlen = q - wstart;
    if (wlen == 0 || wlen >= 64) return 0;

    FaBuf tmp;
    fa_u32_to8(cps + wstart, wlen, &tmp);
    int found = fa_space_list_contains(cfg_list, tmp.data);
    if (found && d) {
        /* محافظ ترکیب‌های عطفی ثابت در دیکشنری مانند «دور و بر»، «با و بی‌»، «در و دیوار» -> o */
        size_t b = vav_idx;
        while (b > 0 && (cps[b - 1] == ' ' || cps[b - 1] == 0x200C)) b--;
        size_t bend = b;
        while (b > 0 && fa_is_letter_cp(cps[b - 1])) b--;
        if (bend > b && (bend - b) < 64) {
            FaBuf ptmp;
            fa_u32_to8(cps + b, bend - b, &ptmp);
            if (fa_vav_is_dict_idiom(d, ptmp.data, ptmp.len, tmp.data, tmp.len)) {
                found = 0;
            }
            fabuf_free(&ptmp);
        }
    }
    fabuf_free(&tmp);
    return found;
}

static int fa_u32_span_in_dict(const FaDict *d, const uint32_t *cps, size_t len) {
    if (!d || !cps || len == 0 || len > 48) return 0;
    FaBuf tmp;
    fa_u32_to8(cps, len, &tmp);
    int hit = (fa_dict_find(d, tmp.data) != NULL);
    fabuf_free(&tmp);
    return hit;
}

static char *fa_normalize_finalize_u32(const char *pre_text, const FaDict *d, const FaG2PRules *rules) {
    FaU32Buf in, out;
    fa_to32(pre_text, &in);
    fau32_init(&out, in.len + 8);

    const uint32_t ZW = 0x200C;
    for (size_t i = 0; i < in.len; i++) {
        uint32_t c = in.data[i];
        if (c == 0xE001 || c == 0xE002 || c == 0xE003 || c == 0xE005 || c == 0xE006 || c == 0xE009 || c == ZW ||
            fa_is_letter_cp(c) || fa_is_diacritic_cp(c) || fa_is_punct_cp(c) || c == ' ' ||
            (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            fau32_push(&out, c);
        } else if (c == 0x2026) {
            fau32_push(&out, '.');
        } else {
            fau32_push(&out, ' ');
        }
    }

    FaU32Buf compact;
    fau32_init(&compact, out.len + 8);
    for (size_t i = 0; i < out.len; i++) {
        uint32_t c = out.data[i];
        if (fa_is_punct_cp(c)) {
            while (compact.len > 0 && (compact.data[compact.len - 1] == ' ' || compact.data[compact.len - 1] == ZW))
                compact.len--;
            if (compact.len > 0 && fa_is_punct_cp(compact.data[compact.len - 1])) {
                if (fa_punct_priority(c) > fa_punct_priority(compact.data[compact.len - 1])) {
                    compact.data[compact.len - 1] = c;
                }
                continue;
            }
        } else if (c == ' ') {
            while (compact.len > 0 && compact.data[compact.len - 1] == ZW)
                compact.len--;
            if (compact.len == 0 || compact.data[compact.len - 1] == ' ')
                continue;
        } else if (c == ZW) {
            if (compact.len == 0 || !fa_is_letter_cp(compact.data[compact.len - 1]))
                continue;
            if (compact.data[compact.len - 1] == ZW)
                continue;
        }
        fau32_push(&compact, c);
    }

    while (compact.len > 0 && (compact.data[compact.len - 1] == ' ' || compact.data[compact.len - 1] == ZW))
        compact.len--;

    size_t start = 0;
    while (start < compact.len && (compact.data[start] == ' ' || compact.data[start] == ZW || fa_is_punct_cp(compact.data[start])))
        start++;

    FaU32Buf expanded;
    fau32_init(&expanded, compact.len + 16);
    int in_latin_tok = 0;
    for (size_t i = start; i < compact.len; i++) {
        if (compact.data[i] == 0xE005) {
            in_latin_tok = 1;
            fau32_push(&expanded, 0xE005);
            continue;
        }
        if (compact.data[i] == ' ' || fa_is_punct_cp(compact.data[i])) {
            in_latin_tok = 0;
        }
        /* ادغام فاصلهٔ غلط پیش از «ای» نکره/صفتی و «ی» اضافه پس از واژه‌های مختوم به های غیرملفوظ
         * (مثل «هسته ای» -> «هسته‌ای»، «حرفه ای» -> «حرفه‌ای»، «نوشته ای» -> «نوشته‌ای»، «خانه ی من» -> «خانه‌ی من») */
        if (!in_latin_tok && compact.data[i] == ' ' && expanded.len >= 3 &&
            expanded.data[expanded.len - 1] == 0x0647) {
            uint32_t prev2 = expanded.data[expanded.len - 2];
            if (prev2 != 0x0627 && prev2 != 0x0622 && prev2 != 0x0648 && fa_is_letter_cp(prev2)) {
                size_t wl = 0;
                while (wl < expanded.len && fa_is_letter_cp(expanded.data[expanded.len - 1 - wl])) wl++;
                if (wl >= 3) {
                    /* حالت ۱: «...ه ای» -> «...ه‌ای» */
                    if (i + 2 < compact.len && compact.data[i + 1] == 0x0627 && compact.data[i + 2] == 0x06CC &&
                        (i + 3 >= compact.len || !fa_is_letter_cp(compact.data[i + 3]))) {
                        fau32_push(&expanded, ZW);
                        continue;
                    }
                    /* حالت ۲: «...ه ی <واژه>» -> «...ه‌ی <واژه>» */
                    if (i + 3 < compact.len && compact.data[i + 1] == 0x06CC && compact.data[i + 2] == ' ' &&
                        fa_is_letter_cp(compact.data[i + 3])) {
                        fau32_push(&expanded, ZW);
                        continue;
                    }
                }
            }
        }
        /* ادغام فاصلهٔ غلط پیش از پسوند جمع «ها/های/هایی/...» (مثل «کتاب ها» -> «کتاب‌ها»، «نیرو های مسلح» -> «نیرو‌های مسلح»)
         * و نیز ترکیبات نیم‌فاصله‌دار ثبت‌شده در دیکشنری وقتی با فاصله نوشته شوند (مثل «راه اندازی» -> «راه‌اندازی») */
        if (!in_latin_tok && compact.data[i] == ' ' && expanded.len >= 2 &&
            fa_is_letter_cp(expanded.data[expanded.len - 1]) &&
            i + 2 < compact.len && fa_is_letter_cp(compact.data[i + 1])) {
            size_t l_len = 0;
            while (l_len < expanded.len && fa_is_letter_cp(expanded.data[expanded.len - 1 - l_len])) l_len++;
            size_t rs = i + 1, re = rs;
            while (re < compact.len && fa_is_letter_cp(compact.data[re])) re++;
            size_t r_len = re - rs;
            if (l_len >= 2 && l_len <= 24 && r_len >= 2 && r_len <= 24) {
                uint8_t lpos = 0;
                if (d) {
                    FaBuf lw;
                    fa_u32_to8(expanded.data + expanded.len - l_len, l_len, &lw);
                    lpos = fa_dict_pos(d, lw.data);
                    fabuf_free(&lw);
                }
                int l_is_func = ((lpos & (FA_POS_PREP | FA_POS_CONJ | FA_POS_PRON | FA_POS_DET)) != 0u);
                if (!l_is_func) {
                    /* الف) پسوند جمع با فاصله: ها / های / هایی / هایم / هایت / هایش / هایمان / هایتان / هایشان */
                    int is_pl_tok = 0;
                    if (compact.data[rs] == 0x0647 && compact.data[rs + 1] == 0x0627) {
                        if (r_len == 2) {
                            is_pl_tok = 1; /* ها */
                        } else if (r_len == 3 && compact.data[rs + 2] == 0x06CC) {
                            /* «های و هوی» را نچسبان */
                            int next_vav = (re + 2 < compact.len && compact.data[re] == ' ' &&
                                            compact.data[re + 1] == 0x0648 &&
                                            (re + 2 >= compact.len || !fa_is_letter_cp(compact.data[re + 2])));
                            if (!next_vav) is_pl_tok = 1; /* های */
                        } else if (r_len == 4 && compact.data[rs + 2] == 0x06CC &&
                                   (compact.data[rs + 3] == 0x06CC || compact.data[rs + 3] == 0x0645 ||
                                    compact.data[rs + 3] == 0x062A || compact.data[rs + 3] == 0x0634)) {
                            is_pl_tok = 1; /* هایی / هایم / هایت / هایش */
                        } else if (r_len == 6 && compact.data[rs + 2] == 0x06CC &&
                                   (compact.data[rs + 3] == 0x0645 || compact.data[rs + 3] == 0x062A ||
                                    compact.data[rs + 3] == 0x0634) &&
                                   compact.data[rs + 4] == 0x0627 && compact.data[rs + 5] == 0x0646) {
                            is_pl_tok = 1; /* هایمان / هایتان / هایشان */
                        }
                    }
                    if (is_pl_tok) {
                        fau32_push(&expanded, ZW);
                        continue;
                    }
                    /* ب) ترکیب نیم‌فاصله‌دار ثبت‌شده در دیکشنری (مثل «راه اندازی» -> «راه‌اندازی»، «رای گیری» -> «رای‌گیری») */
                    if (d && r_len >= 3 && l_len + 1 + r_len <= 48) {
                        int l_is_mi = (l_len == 2 && expanded.data[expanded.len - 2] == 0x0645 &&
                                       expanded.data[expanded.len - 1] == 0x06CC) ||
                                      (l_len == 3 && expanded.data[expanded.len - 3] == 0x0646 &&
                                       expanded.data[expanded.len - 2] == 0x0645 &&
                                       expanded.data[expanded.len - 1] == 0x06CC);
                        int r_is_cop = (r_len == 3 && compact.data[rs] == 0x0627 &&
                                        ((compact.data[rs + 1] == 0x0633 && compact.data[rs + 2] == 0x062A) ||
                                         (compact.data[rs + 1] == 0x0646 && compact.data[rs + 2] == 0x062F)));
                        if (!l_is_mi && !r_is_cop) {
                            uint32_t comb_zw[48], comb_sp[48];
                            memcpy(comb_zw, expanded.data + expanded.len - l_len, l_len * sizeof(uint32_t));
                            comb_zw[l_len] = ZW;
                            memcpy(comb_zw + l_len + 1, compact.data + rs, r_len * sizeof(uint32_t));
                            memcpy(comb_sp, comb_zw, (l_len + 1 + r_len) * sizeof(uint32_t));
                            comb_sp[l_len] = ' ';
                            if (fa_u32_span_in_dict(d, comb_zw, l_len + 1 + r_len) &&
                                !fa_u32_span_in_dict(d, comb_sp, l_len + 1 + r_len)) {
                                fau32_push(&expanded, ZW);
                                continue;
                            }
                        }
                    }
                }
            }
        }
        if (!in_latin_tok && compact.data[i] == ZW && i + 1 < compact.len && compact.data[i + 1] == 0x0648) {
            int has_zw2 = (i + 2 < compact.len && compact.data[i + 2] == ZW);
            int has_sp2 = (i + 2 < compact.len && compact.data[i + 2] == ' ');
            int has_lt2 = (i + 2 < compact.len && fa_is_letter_cp(compact.data[i + 2]));

            /* 1) اگر کل ترکیبِ «X‌وَY» (حتی در صورت وجود نیم‌فاصلهٔ دوم) در دیکشنری ثبت شده باشد، دست‌نخورده بماند */
            if (d && (has_lt2 || (has_zw2 && i + 3 < compact.len && fa_is_letter_cp(compact.data[i + 3])))) {
                size_t ls = i;
                while (ls > start && fa_is_letter_cp(compact.data[ls - 1])) ls--;
                size_t rs = has_zw2 ? (i + 3) : (i + 2);
                size_t re = rs;
                while (re < compact.len && fa_is_letter_cp(compact.data[re])) re++;
                size_t l_len = i - ls;
                size_t r_len = re - rs;
                if (l_len >= 2 && r_len >= 2 && l_len + 2 + r_len <= 48) {
                    uint32_t comb[48];
                    memcpy(comb, compact.data + ls, l_len * sizeof(uint32_t));
                    comb[l_len]     = ZW;
                    comb[l_len + 1] = 0x0648;
                    memcpy(comb + l_len + 2, compact.data + rs, r_len * sizeof(uint32_t));
                    if (fa_u32_span_in_dict(d, comb, l_len + 2 + r_len)) {
                        fau32_push(&expanded, ZW);
                        fau32_push(&expanded, 0x0648);
                        i = rs - 1;
                        continue;
                    }
                }
            }

            if (has_zw2 || has_sp2) {
                if (expanded.len > 0 && expanded.data[expanded.len - 1] != ' ')
                    fau32_push(&expanded, ' ');
                fau32_push(&expanded, 0xE001);
                fau32_push(&expanded, ' ');
                i += 2;
                continue;
            } else if (has_lt2) {
                int is_zsuf = fa_is_zwnj_vav_suffix(rules, compact.data, i + 1, compact.len);
                int is_zpre = fa_is_zwnj_vav_prefix(rules, compact.data, i);
                int expand_as_conj = (!is_zpre && !is_zsuf);
                /* بررسی با دیکشنری: اگر «وY» خودش یک واژه است (مثل ولت در دی‌ولت، وزیر در نخست‌وزیر، وعده)
                 * یا «Y» واژهٔ معتبری نیست (مثل دویچه‌وله، برتون‌وودز)، «و» را به عطف نشکن! */
                if (d) {
                    size_t re = i + 2;
                    while (re < compact.len && fa_is_letter_cp(compact.data[re])) re++;
                    size_t vav_y_len = re - (i + 1);
                    size_t y_len     = re - (i + 2);
                    int vy_in_dic = (vav_y_len >= 2) && fa_u32_span_in_dict(d, compact.data + i + 1, vav_y_len);
                    int y_in_dic  = (y_len >= 2) && fa_u32_span_in_dict(d, compact.data + i + 2, y_len);
                    /* اگر «X و Y» خود یک ترکیب عطفیِ ثبت‌شده در دیکشنری است (مثل آب و رنگ)، همیشه به عطف بشکند */
                    int sp_idiom_in_dic = 0;
                    if (y_len >= 2 && y_in_dic) {
                        size_t ls2 = i;
                        while (ls2 > start && fa_is_letter_cp(compact.data[ls2 - 1])) ls2--;
                        size_t l2 = i - ls2;
                        if (l2 >= 2 && l2 + 3 + y_len <= 48) {
                            uint32_t sp3[48];
                            memcpy(sp3, compact.data + ls2, l2 * sizeof(uint32_t));
                            sp3[l2] = ' '; sp3[l2 + 1] = 0x0648; sp3[l2 + 2] = ' ';
                            memcpy(sp3 + l2 + 3, compact.data + i + 2, y_len * sizeof(uint32_t));
                            if (fa_u32_span_in_dict(d, sp3, l2 + 3 + y_len)) sp_idiom_in_dic = 1;
                        }
                    }
                    if (sp_idiom_in_dic) {
                        expand_as_conj = 1;
                    } else if (vy_in_dic) {
                        expand_as_conj = 0;
                    } else if (y_len >= 2 && y_in_dic) {
                        /* حتی اگر «وY» با پیشوند پسوندی مثل «ور» شروع شود (مثل چپ‌وراست، پشت‌ورو، آب‌ورنگ، حال‌وروز)،
                         * وقتی «وY» خودش واژهٔ دیکشنری نیست و «Y» هست، در واقع واو عطف است */
                        if (y_len >= 3) {
                            expand_as_conj = 1;
                        } else {
                            size_t ls2 = i;
                            while (ls2 > 0 && fa_is_letter_cp(compact.data[ls2 - 1])) ls2--;
                            expand_as_conj = fa_u32_span_in_dict(d, compact.data + ls2, i - ls2);
                        }
                    } else {
                        expand_as_conj = 0;
                    }
                }
                if (expand_as_conj) {
                    if (expanded.len > 0 && expanded.data[expanded.len - 1] != ' ')
                        fau32_push(&expanded, ' ');
                    fau32_push(&expanded, 0xE001);
                    fau32_push(&expanded, ' ');
                    i += 1;
                    continue;
                }
            }
        }
        fau32_push(&expanded, compact.data[i]);
    }

    FaU32Buf vav_marked;
    fau32_init(&vav_marked, expanded.len + 16);
    for (size_t i = 0; i < expanded.len; i++) {
        uint32_t c = expanded.data[i];
        int prev_not_let = (i == 0) || !fa_is_letter_cp(expanded.data[i - 1]);
        int next_not_let = (i + 1 >= expanded.len) || !fa_is_letter_cp(expanded.data[i + 1]);
        if (c == 0x0648 && prev_not_let && next_not_let) {
            if (fa_vav_is_clause_or_punct_after(rules, expanded.data, expanded.len, i) ||
                fa_vav_followed_by_prep_conj_pron(d, rules, expanded.data, expanded.len, i)) {
                fau32_push(&vav_marked, 0xE006u);
                continue;
            }
        }
        fau32_push(&vav_marked, c);
    }

    FaBuf final_out;
    fa_u32_to8(vav_marked.data, vav_marked.len, &final_out);
    fau32_free(&vav_marked);
    fau32_free(&expanded);
    fau32_free(&in);
    fau32_free(&out);
    fau32_free(&compact);
    return final_out.data;
}

static char *fa_normalize_text_ex(const char *input, const FaDict *d, const FaLatinDict *ldic, const FaG2PRules *rules) {
    FaBuf buf;
    fabuf_init(&buf, strlen(input) * 2 + 32);
    fabuf_append(&buf, input);

    fa_clean_persian(&buf, rules);
    fa_normalize_symbols(&buf, rules);
    fa_transform_roman_numerals(&buf, rules);
    (void)ldic;

    char *res = fa_normalize_finalize_u32(buf.data, d, rules);
    fabuf_free(&buf);
    return res;
}

static inline char *fa_normalize_text(const char *input, const FaLatinDict *ldic, const FaG2PRules *rules) {
    return fa_normalize_text_ex(input, NULL, ldic, rules);
}

/* ============================================================
 * بخش ۲: دیکشنری فارسی DFAB v2 (کلید-مقدار)، واژه‌بست‌ها و هجاساز
 * ============================================================ */

struct FaDict {
    uint32_t       version;   /* 2 or 3 */
    uint32_t       n_word;
    uint32_t       pool_size;
    const uint8_t *word_tbl;
    const uint8_t *pos_tbl;   /* NULL in v2, n_word bytes in v3 */
    const char    *pool;
    uint32_t       b1_lo[256];
    uint32_t       b1_hi[256];
    uint32_t       fa_lo[256];
    uint32_t       fa_hi[256];
};

static inline const char *fa_dict_key(const FaDict *d, uint32_t idx) {
    uint32_t off = rd_u32_le(d->word_tbl + (size_t)idx * 8u);
    return (off < d->pool_size) ? (d->pool + off) : "";
}

static inline const char *fa_dict_val(const FaDict *d, uint32_t idx) {
    uint32_t off = rd_u32_le(d->word_tbl + (size_t)idx * 8u + 4u);
    return (off < d->pool_size) ? (d->pool + off) : "";
}

static int fa_dict_init(FaDict *d, const uint8_t *buf, size_t sz) {
    memset(d, 0, sizeof(*d));
    if (!buf || sz < 16u) return -1;
    if (memcmp(buf, "DFAB", 4) != 0) return -2;
    uint32_t ver = rd_u32_le(buf + 4u);
    if (ver != 2u && ver != 3u) return -3;

    d->version   = ver;
    d->n_word    = rd_u32_le(buf + 8u);
    d->pool_size = rd_u32_le(buf + 12u);

    size_t word_bytes = (size_t)d->n_word * 8u;
    size_t pos_bytes  = (ver == 3u) ? (size_t)d->n_word : 0u;
    if (16u + word_bytes + pos_bytes + (size_t)d->pool_size != sz) return -4;

    d->word_tbl = buf + 16u;
    d->pos_tbl  = (ver == 3u) ? (d->word_tbl + word_bytes) : NULL;
    d->pool     = (const char *)(d->word_tbl + word_bytes + pos_bytes);

    for (int i = 0; i < 256; i++) {
        d->b1_lo[i] = d->n_word;
        d->b1_hi[i] = 0;
        d->fa_lo[i] = d->n_word;
        d->fa_hi[i] = 0;
    }
    for (uint32_t i = 0; i < d->n_word; i++) {
        const unsigned char *k = (const unsigned char *)fa_dict_key(d, i);
        unsigned char c0 = k[0];
        if (d->b1_lo[c0] == d->n_word) d->b1_lo[c0] = i;
        d->b1_hi[c0] = i + 1;
        if (c0 >= 0xD8 && c0 <= 0xDB && ((unsigned char)k[1] & 0xC0) == 0x80) {
            unsigned fi = ((unsigned)(c0 - 0xD8) << 6) | (unsigned)(k[1] & 0x3F);
            if (d->fa_lo[fi] == d->n_word) d->fa_lo[fi] = i;
            d->fa_hi[fi] = i + 1;
        }
    }
    return 0;
}

static inline void fa_dict_initial_range(const FaDict *d, const char *p,
                                         uint32_t *lo_out, uint32_t *hi_out) {
    unsigned char c0 = (unsigned char)p[0];
    if (c0 >= 0xD8 && c0 <= 0xDB && ((unsigned char)p[1] & 0xC0) == 0x80) {
        unsigned fi = ((unsigned)(c0 - 0xD8) << 6) | (unsigned)((unsigned char)p[1] & 0x3F);
        *lo_out = d->fa_lo[fi];
        *hi_out = d->fa_hi[fi];
    } else {
        *lo_out = d->b1_lo[c0];
        *hi_out = d->b1_hi[c0];
    }
}

static inline int fa_strip_hamza_copy(const char *src, size_t src_len,
                                      char *dst, size_t dst_cap, size_t *out_len) {
    size_t i = 0, o = 0;
    int changed = 0;
    while (i < src_len) {
        unsigned char c0 = (unsigned char)src[i];
        if ((c0 & 0xE0) == 0xC0 && i + 1 < src_len) {
            unsigned char c1 = (unsigned char)src[i + 1];
            uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)(c1 & 0x3F);
            if (cp == 0x0621) {
                changed = 1;
                i += 2;
                continue;
            }
            if (cp == 0x0623 || cp == 0x0625) {
                if (o + 2 >= dst_cap) return 0;
                dst[o++] = '\xD8'; dst[o++] = '\xA7';
                changed = 1;
                i += 2;
                continue;
            }
            if (cp == 0x0624) {
                if (o + 2 >= dst_cap) return 0;
                dst[o++] = '\xD9'; dst[o++] = '\x88';
                changed = 1;
                i += 2;
                continue;
            }
            if (cp == 0x0629) {
                if (o + 2 >= dst_cap) return 0;
                dst[o++] = '\xD9'; dst[o++] = '\x87';
                changed = 1;
                i += 2;
                continue;
            }
            if (o + 2 >= dst_cap) return 0;
            dst[o++] = (char)c0; dst[o++] = (char)c1;
            i += 2;
            continue;
        }
        if (o + 1 >= dst_cap) return 0;
        dst[o++] = (char)c0;
        i++;
    }
    dst[o] = '\0';
    if (out_len) *out_len = o;
    return changed;
}

static inline const char *fa_dict_find_exact_pos(const FaDict *d, const char *key, uint8_t *pos_out) {
    if (pos_out) *pos_out = 0u;
    if (!d || !key || !*key || d->n_word == 0) return NULL;
    uint32_t lo = 0, hi = 0;
    fa_dict_initial_range(d, key, &lo, &hi);
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const char *mk = fa_dict_key(d, mid);
        int cmp = strcmp(mk, key);
        if (cmp == 0) {
            if (pos_out && d->pos_tbl) *pos_out = d->pos_tbl[mid];
            return fa_dict_val(d, mid);
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static inline const char *fa_dict_find_exact(const FaDict *d, const char *key) {
    return fa_dict_find_exact_pos(d, key, NULL);
}

static inline const char *fa_dict_find(const FaDict *d, const char *key) {
    const char *v = fa_dict_find_exact_pos(d, key, NULL);
    if (v || !key) return v;
    char fb[128];
    size_t fb_len = 0;
    if (fa_strip_hamza_copy(key, strlen(key), fb, sizeof(fb), &fb_len) && fb_len > 0) {
        return fa_dict_find_exact_pos(d, fb, NULL);
    }
    return NULL;
}

static inline uint8_t fa_dict_pos(const FaDict *d, const char *key) {
    if (!d || !d->pos_tbl || !key || !*key) return 0u;
    uint8_t pos = 0u;
    if (fa_dict_find_exact_pos(d, key, &pos)) return pos;
    char fb[128];
    size_t fb_len = 0;
    if (fa_strip_hamza_copy(key, strlen(key), fb, sizeof(fb), &fb_len) && fb_len > 0) {
        if (fa_dict_find_exact_pos(d, fb, &pos)) return pos;
    }
    return 0u;
}

static char *replace_all(const char *orig_str, const char *search_str, const char *replace_str) {
    if (!search_str || !*search_str) return xstrdup(orig_str);
    size_t search_len = strlen(search_str);
    size_t replace_len = strlen(replace_str);
    size_t count = 0;
    const char *tmp = orig_str;
    while ((tmp = strstr(tmp, search_str))) {
        count++;
        tmp += search_len;
    }
    if (count == 0) return xstrdup(orig_str);
    size_t orig_len = strlen(orig_str);
    size_t new_len = (replace_len >= search_len)
        ? orig_len + (replace_len - search_len) * count
        : orig_len - (search_len - replace_len) * count;
    char *result = (char *)xmalloc(new_len + 1);
    char *cur = result;
    tmp = orig_str;
    while (count--) {
        const char *hit = strstr(tmp, search_str);
        size_t front_len = (size_t)(hit - tmp);
        memcpy(cur, tmp, front_len);
        cur += front_len;
        memcpy(cur, replace_str, replace_len);
        cur += replace_len;
        tmp = hit + search_len;
    }
    strcpy(cur, tmp);
    return result;
}

typedef enum {
    FA_SC_NONE = 0,
    FA_SC_LONG_A,
    FA_SC_LABIAL,
    FA_SC_DENTAL,
    FA_SC_SIBILANT,
    FA_SC_LIQUID_N,
    FA_SC_BACK_GUT,
    FA_SC_GLIDE_Y
} FaSyllClass;

typedef struct {
    int      has_vowel;
    int      open_cons;
    uint32_t prev_cp;
    size_t   pos;
    size_t   seg_len;
    size_t   last_vowel_off;
    int      has_any_vowel;
} FaWordFormState;

static int fa_wf_is_letter(uint32_t cp) {
    static const uint32_t CPS[] = {
        0x0622, 0x0627, 0x0628, 0x067E, 0x062A, 0x062B, 0x062C, 0x0686,
        0x062D, 0x062E, 0x062F, 0x0630, 0x0631, 0x0632, 0x0698, 0x0633,
        0x0634, 0x0635, 0x0636, 0x0637, 0x0638, 0x0639, 0x063A, 0x0641,
        0x0642, 0x06A9, 0x06AF, 0x0644, 0x0645, 0x0646, 0x0648, 0x0647,
        0x06CC, 0x0626, 0x0624, 0x0623, 0x0625, 0x0621, 0x0629
    };
    size_t n = sizeof(CPS) / sizeof(CPS[0]);
    for (size_t i = 0; i < n; i++) {
        if (CPS[i] == cp) return 1;
    }
    return 0;
}

static FaSyllClass fa_wf_classify(uint32_t cp) {
    switch (cp) {
        case 0x0622: case 0x0627: case 0x0623: case 0x0625:
            return FA_SC_LONG_A;
        case 0x0628: case 0x067E: case 0x0645: case 0x0641:
        case 0x0648: case 0x0624:
            return FA_SC_LABIAL;
        case 0x062A: case 0x062B: case 0x062F: case 0x0630:
        case 0x0637: case 0x0638:
            return FA_SC_DENTAL;
        case 0x0633: case 0x0634: case 0x0635: case 0x0632:
        case 0x0698: case 0x062C: case 0x0686:
            return FA_SC_SIBILANT;
        case 0x0631: case 0x0644: case 0x0646:
            return FA_SC_LIQUID_N;
        case 0x06A9: case 0x06AF: case 0x0642: case 0x063A:
        case 0x062E: case 0x062D: case 0x0639: case 0x0647: case 0x0629:
        case 0x0626: case 0x0621:
            return FA_SC_BACK_GUT;
        case 0x06CC:
            return FA_SC_GLIDE_Y;
        default:
            return FA_SC_NONE;
    }
}

static int fa_wf_is_alef_like(uint32_t cp) {
    return cp == 0x0622 || cp == 0x0627 || cp == 0x0623 || cp == 0x0625;
}

static const char *fa_wf_cons_ipa(uint32_t cp) {
    switch (cp) {
        case 0x0628: return "b";
        case 0x067E: return "p";
        case 0x062A: return "t";
        case 0x062B: return "s";
        case 0x062C: return "d\xCA\x92";
        case 0x0686: return "t\xCA\x83";
        case 0x062D: return "h";
        case 0x062E: return "x";
        case 0x062F: return "d";
        case 0x0630: return "z";
        case 0x0631: return "r";
        case 0x0632: return "z";
        case 0x0698: return "\xCA\x92";
        case 0x0633: return "s";
        case 0x0634: return "\xCA\x83";
        case 0x0635: return "s";
        case 0x0636: return "z";
        case 0x0637: return "t";
        case 0x0638: return "z";
        case 0x0639: return "\xCA\x94";
        case 0x063A: return "q";
        case 0x0641: return "f";
        case 0x0642: return "q";
        case 0x06A9: return "k";
        case 0x06AF: return "\xC9\xA1";
        case 0x0644: return "l";
        case 0x0645: return "m";
        case 0x0646: return "n";
        case 0x0647:
        case 0x0629: return "h";
        case 0x0621:
        case 0x0626:
        case 0x0624: return "\xCA\x94";
        default:     return NULL;
    }
}

static int fa_wf_vav_vocalic(const uint32_t *seg, size_t seg_len, size_t idx,
                             const FaWordFormState *st) {
    uint32_t prev_cp = (idx > 0) ? seg[idx - 1] : 0;
    uint32_t next_cp = (idx + 1 < seg_len) ? seg[idx + 1] : 0;

    if (idx == 0) return 0;
    if (fa_wf_is_alef_like(prev_cp) || fa_wf_is_alef_like(next_cp)) return 0;
    if (prev_cp == 0x06CC) return 0;
    if (idx + 1 == seg_len && prev_cp != 0) return 1;
    if (prev_cp != 0 && !fa_wf_is_alef_like(prev_cp) &&
        next_cp != 0 && !fa_wf_is_alef_like(next_cp)) {
        return 1;
    }
    return (!st->has_vowel && idx > 0) ? 1 : 0;
}

static int fa_wf_ye_vocalic(const uint32_t *seg, size_t seg_len, size_t idx,
                            const FaWordFormState *st) {
    uint32_t prev_cp = (idx > 0) ? seg[idx - 1] : 0;
    uint32_t next_cp = (idx + 1 < seg_len) ? seg[idx + 1] : 0;

    if (idx == 0) return 0;
    if (fa_wf_is_alef_like(prev_cp) || prev_cp == 0x0648) return 0;
    if (fa_wf_is_alef_like(next_cp) || next_cp == 0x0648) return 0;
    if (idx + 1 == seg_len) return 1;
    /* همخوان + ی + همخوان (مثل پولیس، آشیل، اولیس، چرنوبیل، رئالیسم، میسیسیپی، روبیکا) همواره واکهٔ iː است */
    if (prev_cp != 0 && prev_cp != 0x06CC && next_cp != 0 && next_cp != 0x06CC) {
        return 1;
    }
    if (!st->has_vowel && next_cp != 0 && !fa_wf_is_alef_like(next_cp)) {
        return 1;
    }
    return (!st->has_vowel) ? 1 : 0;
}

static const char *fa_wf_short_vowel(const FaWordFormState *st,
                                     uint32_t curr_cp, uint32_t next_cp,
                                     int has_next) {
    int score_o = 0;
    int score_e = 0;
    int score_a = 2;

    FaSyllClass kc = fa_wf_classify(curr_cp);
    FaSyllClass kn = has_next ? fa_wf_classify(next_cp) : FA_SC_NONE;

    if (st->prev_cp == 0x0648 || st->prev_cp == 0x0624) score_o += 3;
    if (curr_cp == 0x0648 || curr_cp == 0x0624) score_o += 2;
    if (has_next && (next_cp == 0x0648 || next_cp == 0x0624)) score_o += 2;
    if (kc == FA_SC_LABIAL && score_o > 0) score_o += 1;

    if (st->prev_cp == 0x06CC || curr_cp == 0x06CC || (has_next && next_cp == 0x06CC)) {
        score_e += 3;
    }
    if (kc == FA_SC_SIBILANT && has_next && kn == FA_SC_DENTAL) {
        score_e += 2;
    }
    if (st->pos == 1 && st->seg_len >= 4) {
        score_e += 1;
        score_a += 1;
    }
    if (st->pos == 0) {
        score_a += 2;
    }

    if (score_o > score_a && score_o >= score_e) return "o";
    if (score_e > score_a && score_e > score_o)  return "e";
    return "a";
}

static void fa_wf_append_str(char **out, size_t *out_len, size_t *out_cap, const char *s) {
    if (!s || !*s) return;
    size_t n = strlen(s);
    if (*out_len + n + 1 > *out_cap) {
        while (*out_len + n + 1 > *out_cap) *out_cap *= 2;
        *out = (char *)realloc(*out, *out_cap);
        if (!*out) { fprintf(stderr, "fatal: realloc failed\n"); exit(1); }
    }
    memcpy(*out + *out_len, s, n + 1);
    *out_len += n;
}

static void fa_wf_emit_vowel(char **out, size_t *out_len, size_t *out_cap,
                             FaWordFormState *st, const char *v) {
    st->last_vowel_off = *out_len;
    st->has_any_vowel  = 1;
    fa_wf_append_str(out, out_len, out_cap, v);
}

static int fa_wf_is_written_vowel_at(const uint32_t *seg, size_t seg_len, size_t j,
                                     const FaWordFormState *st) {
    while (j < seg_len && seg[j] == 0x0651) j++;
    if (j >= seg_len) return 0;
    uint32_t cp = seg[j];
    if (cp == 0x064E || cp == 0x0650 || cp == 0x064F) return 1;
    if (cp == 0x0622 || cp == 0x0627 || cp == 0x0623 || cp == 0x0625) return 1;
    if (cp == 0x0648) return fa_wf_vav_vocalic(seg, seg_len, j, st);
    if (cp == 0x06CC) return fa_wf_ye_vocalic(seg, seg_len, j, st);
    if ((cp == 0x0647 || cp == 0x0629) && j + 1 == seg_len && seg_len >= 3) return 1;
    return 0;
}

static void fa_wf_build_segment(const uint32_t *seg, size_t seg_len,
                                char **out, size_t *out_len, size_t *out_cap,
                                int emit_stress) {
    if (!seg || seg_len == 0) return;

    size_t base_off = *out_len;
    FaWordFormState st = {0, 0, 0, 0, seg_len, base_off, 0};
    /* open_cons: تعداد همخوان‌های متوالیِ بدون واکه پس از آخرین واکه (یا آغاز هجا) */

    for (size_t i = 0; i < seg_len; i++) {
        uint32_t cp = seg[i];
        /* اعمال اعراب صریح (فتحه/کسره/ضمه/تشدید/سکون) در کلمات OOV */
        if (cp == 0x0651) { /* تشدید */
            if (*out_len > base_off) {
                fa_wf_append_str(out, out_len, out_cap, "\xCB\x90");
            }
            continue;
        }
        if (cp == 0x064E || cp == 0x0650 || cp == 0x064F) {
            /* اگر ترتیب یونیکد «اعراب + تشدید» بود، اول تشدید روی همخوان قبلی اعمال شود */
            if (i + 1 < seg_len && seg[i + 1] == 0x0651) {
                if (*out_len > base_off) {
                    fa_wf_append_str(out, out_len, out_cap, "\xCB\x90");
                }
                i++;
            }
            const char *dv = (cp == 0x064E) ? "a" : ((cp == 0x0650) ? "e" : "o");
            fa_wf_emit_vowel(out, out_len, out_cap, &st, dv);
            st.has_vowel = 1;
            st.open_cons = 0;
            continue;
        }
        if (cp == 0x0652) { /* سکون */
            st.has_vowel = 1;
            if (st.open_cons == 0) st.open_cons = 1;
            continue;
        }

        int at_start = (i == 0);
        size_t next_i = i + 1;
        while (next_i < seg_len && fa_is_diacritic_cp(seg[next_i])) next_i++;
        int at_end   = (next_i >= seg_len);
        uint32_t next_cp = (!at_end) ? seg[next_i] : 0;
        st.pos = i;

        if (cp == 0x0622) {
            if (st.open_cons && !st.has_vowel) {
                fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                 fa_wf_short_vowel(&st, cp, next_cp, !at_end));
            }
            /* هماهنگ با الفبای آوایی Piper: «آ» بدون کشش اضافه (ɑ) */
            fa_wf_emit_vowel(out, out_len, out_cap, &st, "\xC9\x91");
            st.has_vowel = 1;
            st.open_cons = 0;
        } else if (cp == 0x0627 || cp == 0x0623 || cp == 0x0625) {
            if (at_start) {
                fa_wf_append_str(out, out_len, out_cap, "\xCA\x94");
                /* «ایـ» آغازین مثل این/ایران -> ʔiː */
                if (cp == 0x0627 && next_cp == 0x06CC &&
                    (seg_len == 2 || !fa_wf_is_alef_like(seg[2]))) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st, "i\xCB\x90");
                    st.has_vowel = 1;
                    st.open_cons = 0;
                    st.prev_cp = 0x06CC;
                    i++;
                    continue;
                }
                /* «او» آغازین مثل او/اوست -> ʔuː */
                if (cp == 0x0627 && next_cp == 0x0648 &&
                    (seg_len == 2 || !fa_wf_is_alef_like(seg[2]))) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st, "u\xCB\x90");
                    st.has_vowel = 1;
                    st.open_cons = 0;
                    st.prev_cp = 0x0648;
                    i++;
                    continue;
                }
                /* خوشهٔ آغازین «اسـ + همخوان» مثل استاد/اسپورت -> ʔe */
                const char *init_v = (cp == 0x0625) ? "e" : "a";
                if (cp == 0x0627 && next_cp == 0x0633 && seg_len >= 3 &&
                    !fa_wf_is_alef_like(seg[2]) && seg[2] != 0x0648 && seg[2] != 0x06CC) {
                    init_v = "e";
                }
                fa_wf_emit_vowel(out, out_len, out_cap, &st, init_v);
                st.has_vowel = 1;
                st.open_cons = 0;
            } else {
                if (st.open_cons >= 2 || (st.open_cons == 1 && !st.has_vowel && i >= 2)) {
                    /* همخوان پیشین onset همین واکه است، پس واکهٔ میانجی لازم نیست */
                }
                fa_wf_emit_vowel(out, out_len, out_cap, &st, "\xC9\x91");
                st.has_vowel = 1;
                st.open_cons = 0;
            }
        } else if (cp == 0x0648) {
            if (st.prev_cp == 0x062E && (next_cp == 0x0627 || next_cp == 0x0622)) {
                st.prev_cp = cp;
                continue;
            }
            if (fa_wf_vav_vocalic(seg, seg_len, i, &st)) {
                fa_wf_emit_vowel(out, out_len, out_cap, &st, "u\xCB\x90");
                st.has_vowel = 1;
                st.open_cons = 0;
            } else {
                if (st.prev_cp == cp && st.has_vowel) {
                    fa_wf_append_str(out, out_len, out_cap, "\xCB\x90");
                    st.prev_cp = cp;
                    continue;
                }
                int next_is_v = (!at_end) && fa_wf_is_written_vowel_at(seg, seg_len, i + 1, &st);
                if (!st.has_vowel && st.open_cons >= 1) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                } else if (st.has_vowel && st.open_cons >= 2) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                }
                fa_wf_append_str(out, out_len, out_cap, "v");
                if (next_is_v) {
                    st.has_vowel = 0;
                    st.open_cons = 1;
                } else if (st.has_vowel && st.open_cons == 1 && !at_end) {
                    st.has_vowel = 0;
                    st.open_cons = 1;
                } else {
                    st.open_cons++;
                }
            }
        } else if (cp == 0x06CC) {
            /* پسوند پایانی «ـیه» در کلمات OOV (افسریه، سعدیه، فرمانیه، زعفرانیه -> -ijeː؛ سایه/پویه -> -jeː) */
            if (!at_start && (next_cp == 0x0647 || next_cp == 0x0629) && seg_len >= 3) {
                size_t after_he = next_i + 1;
                while (after_he < seg_len && fa_is_diacritic_cp(seg[after_he])) after_he++;
                if (after_he >= seg_len) {
                    if (fa_wf_is_alef_like(st.prev_cp) || st.prev_cp == 0x0648) {
                        fa_wf_append_str(out, out_len, out_cap, "j");
                    } else {
                        fa_wf_emit_vowel(out, out_len, out_cap, &st, "i");
                        fa_wf_append_str(out, out_len, out_cap, "j");
                    }
                    fa_wf_emit_vowel(out, out_len, out_cap, &st, "e\xCB\x90");
                    st.has_vowel = 1;
                    st.open_cons = 0;
                    st.prev_cp = 0x0647;
                    i = next_i;
                    continue;
                }
            }
            /* اضافهٔ پایانی «ـوی / ـای» در واژه‌های OOV (بازوی -> bɑzˈuːje، پیتزای -> piːtzˈɑje) */
            if (at_end && seg_len >= 4 && (st.prev_cp == 0x0648 || fa_wf_is_alef_like(st.prev_cp))) {
                fa_wf_append_str(out, out_len, out_cap, "je");
                st.has_vowel = 1;
                st.open_cons = 0;
                st.prev_cp = cp;
                continue;
            }
            if (fa_wf_ye_vocalic(seg, seg_len, i, &st)) {
                fa_wf_emit_vowel(out, out_len, out_cap, &st, "i\xCB\x90");
                st.has_vowel = 1;
                st.open_cons = 0;
            } else {
                if (st.prev_cp == cp && st.has_vowel) {
                    fa_wf_append_str(out, out_len, out_cap, "\xCB\x90");
                    st.prev_cp = cp;
                    continue;
                }
                int next_is_v = (!at_end) && fa_wf_is_written_vowel_at(seg, seg_len, i + 1, &st);
                if (!st.has_vowel && st.open_cons >= 1) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                } else if (st.has_vowel && st.open_cons >= 2) {
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                }
                fa_wf_append_str(out, out_len, out_cap, "j");
                if (next_is_v) {
                    st.has_vowel = 0;
                    st.open_cons = 1;
                } else if (st.has_vowel && st.open_cons == 1 && !at_end) {
                    st.has_vowel = 0;
                    st.open_cons = 1;
                } else {
                    st.open_cons++;
                }
            }
        } else if ((cp == 0x0647 || cp == 0x0629) && at_end && seg_len >= 3 && st.open_cons >= 1) {
            /* های غیرملفوظ پایانی: هماهنگ با dic.json (eː) */
            fa_wf_emit_vowel(out, out_len, out_cap, &st, "e\xCB\x90");
            st.has_vowel = 1;
            st.open_cons = 0;
        } else {
            const char *cipa = fa_wf_cons_ipa(cp);
            if (cipa) {
                /* همگونی n -> m پیش از ب و پ (عنبر -> ʔambar) */
                if (cp == 0x0646 && (next_cp == 0x0628 || next_cp == 0x067E)) {
                    cipa = "m";
                }
                /* همخوان مضاعف (تشدید املایی): کشش بدون واکهٔ میانجی */
                if (st.prev_cp == cp && st.has_vowel && !at_start) {
                    fa_wf_append_str(out, out_len, out_cap, "\xCB\x90");
                    st.prev_cp = cp;
                    continue;
                }

                int next_is_v = (!at_end) && fa_wf_is_written_vowel_at(seg, seg_len, i + 1, &st);

                if (at_start) {
                    fa_wf_append_str(out, out_len, out_cap, cipa);
                    st.has_vowel = 0;
                    st.open_cons = 1;
                } else if (!st.has_vowel && st.open_cons >= 1) {
                    /* فارسی خوشهٔ آغازین CC ندارد -> درج واکهٔ کوتاه بین onset و این همخوان */
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                    fa_wf_append_str(out, out_len, out_cap, cipa);
                    if (next_is_v) {
                        st.has_vowel = 0;
                        st.open_cons = 1;
                    } else {
                        st.open_cons = 1;
                    }
                } else if (st.has_vowel && st.open_cons == 0) {
                    /* نخستین همخوان پس از واکه */
                    fa_wf_append_str(out, out_len, out_cap, cipa);
                    if (next_is_v) {
                        st.has_vowel = 0;
                        st.open_cons = 1;
                    } else {
                        st.open_cons = 1;
                    }
                } else if (st.has_vowel && st.open_cons == 1) {
                    /* استثنا: در پایان فعل پس از غلتِ «ی» بعد از آ/ا/و (مثل آیم/بیایم/بگویم/بیاید)، «jm/jd» خوشهٔ پایانی نیست */
                    if (at_end && (cp == 0x0645u || cp == 0x062Fu) && st.prev_cp == 0x06CC && i >= 2 &&
                        (fa_wf_is_alef_like(seg[i - 2]) || seg[i - 2] == 0x0648)) {
                        fa_wf_emit_vowel(out, out_len, out_cap, &st, "a");
                        fa_wf_append_str(out, out_len, out_cap, cipa);
                        st.has_vowel = 1;
                        st.open_cons = 1;
                    } else if (!at_end && cp == 0x062Au && next_is_v && i >= 2 && seg[i - 2] == 0x0627u &&
                               st.prev_cp != 0x0633u && st.prev_cp != 0x0634u && st.prev_cp != 0x062Eu &&
                               st.prev_cp != 0x0641u && st.prev_cp != 0x0631u && st.prev_cp != 0x0646u) {
                        /* الگوی واجی عربیِ «ا + C + ت + مصوت» (مثل ریاضتی، غرابتی، صلابتی، نجابتی، عدالتی -> -ɑCat-) */
                        fa_wf_emit_vowel(out, out_len, out_cap, &st, "a");
                        fa_wf_append_str(out, out_len, out_cap, cipa);
                        st.has_vowel = 0;
                        st.open_cons = 1;
                    } else if (cp == 0x06AFu &&
                               ((i + 2u == seg_len && seg[i + 1u] == 0x06CCu && st.prev_cp != 0x0646u) ||
                                (i + 3u == seg_len && seg[i + 1u] == 0x0627u && seg[i + 2u] == 0x0646u &&
                                 (st.prev_cp == 0x062Fu || st.prev_cp == 0x062Au || st.prev_cp == 0x0631u ||
                                  st.prev_cp == 0x0644u || st.prev_cp == 0x0646u)))) {
                        /* پسوندهای فارسی «ـگی» (سالگی، خستگی، تازگی) و «ـگان» (نویسندگان، نمایندگان، برجستگان) -> -eɡ- */
                        fa_wf_emit_vowel(out, out_len, out_cap, &st, "e");
                        fa_wf_append_str(out, out_len, out_cap, cipa);
                        st.has_vowel = 0;
                        st.open_cons = 1;
                    } else {
                        /* خوشهٔ C₁C₂ پس از واکه:
                         * - در پایان کلمه: پایانهٔ مجاز CC (لیست -> liːst، سخت -> saxt)
                         * - در میانه (C₁C₂V یا C₁C₂C₃): C₁ پایانه و C₂ آغازهٔ هجای بعد (استاد -> ʔes-tɑd، دفتر -> daf-tar)
                         */
                        fa_wf_append_str(out, out_len, out_cap, cipa);
                        if (at_end) {
                            st.open_cons = 2;
                        } else {
                            st.has_vowel = 0;
                            st.open_cons = 1;
                        }
                    }
                } else {
                    /* سه همخوان متوالی (CCC): درج واکهٔ میانجی */
                    fa_wf_emit_vowel(out, out_len, out_cap, &st,
                                     fa_wf_short_vowel(&st, cp, next_cp, !at_end));
                    st.has_vowel = 1;
                    st.open_cons = 0;
                    fa_wf_append_str(out, out_len, out_cap, cipa);
                    if (next_is_v) {
                        st.has_vowel = 0;
                        st.open_cons = 1;
                    } else {
                        st.open_cons = 1;
                    }
                }
            }
        }

        st.prev_cp = cp;
    }

    if (emit_stress && st.has_any_vowel && st.last_vowel_off >= base_off && st.last_vowel_off <= *out_len) {
        size_t ins = st.last_vowel_off;
        size_t slen = 2;
        if (*out_len + slen + 1 > *out_cap) {
            while (*out_len + slen + 1 > *out_cap) *out_cap *= 2;
            *out = (char *)realloc(*out, *out_cap);
            if (!*out) { fprintf(stderr, "fatal: realloc failed\n"); exit(1); }
        }
        memmove(*out + ins + slen, *out + ins, *out_len - ins + 1);
        (*out)[ins]     = '\xCB';
        (*out)[ins + 1] = '\x88';
        *out_len += slen;
    }
}

static char *fa_fallback_word_ipa(const char *word_utf8, int is_standalone) {
    size_t cap = strlen(word_utf8) * 4 + 32;
    if (cap < 64) cap = 64;
    char *out = (char *)xmalloc(cap);
    out[0] = '\0';
    size_t out_len = 0;

    size_t n_cps = 0;
    const char *scan = word_utf8;
    unsigned cp = 0;
    while (*scan) {
        const char *next_scan = scan;
        unsigned char c = (unsigned char)*next_scan;
        if (c < 0x80) { n_cps++; scan += 1; }
        else if ((c >> 5) == 0x06 && next_scan[1]) { n_cps++; scan += 2; }
        else if ((c >> 4) == 0x0E && next_scan[1] && next_scan[2]) { n_cps++; scan += 3; }
        else if ((c >> 3) == 0x1E && next_scan[1] && next_scan[2] && next_scan[3]) { n_cps++; scan += 4; }
        else { n_cps++; scan += 1; }
    }

    if (n_cps == 0) return out;
    if (is_standalone && n_cps == 1) {
        unsigned lone_cp = 0;
        utf8_next(word_utf8, &lone_cp);
        const char *lname = NULL;
        switch (lone_cp) {
            case 0x0627: lname = "\xCA\x94" "al\xCB\x88" "ef"; break;
            case 0x0628: lname = "b\xCB\x88" "e\xCB\x90"; break;
            case 0x067E: lname = "p\xCB\x88" "e\xCB\x90"; break;
            case 0x062A: lname = "t\xCB\x88" "e\xCB\x90"; break;
            case 0x062B: lname = "s\xCB\x88" "e\xCB\x90"; break;
            case 0x062C: lname = "d\xCA\x92\xCB\x88i\xCB\x90m"; break;
            case 0x0686: lname = "t\xCA\x83\xCB\x88" "e\xCB\x90"; break;
            case 0x062D: lname = "h\xCB\x88" "e\xCB\x90"; break;
            case 0x062E: lname = "x\xCB\x88" "e\xCB\x90"; break;
            case 0x062F: lname = "d\xCB\x88\xC9\x91l"; break;
            case 0x0630: lname = "z\xCB\x88\xC9\x91l"; break;
            case 0x0631: lname = "r\xCB\x88" "e\xCB\x90"; break;
            case 0x0632: lname = "z\xCB\x88" "e\xCB\x90"; break;
            case 0x0698: lname = "\xCA\x92\xCB\x88" "e\xCB\x90"; break;
            case 0x0633: lname = "s\xCB\x88i\xCB\x90n"; break;
            case 0x0634: lname = "\xCA\x83\xCB\x88i\xCB\x90n"; break;
            case 0x0635: lname = "s\xCB\x88\xC9\x91" "d"; break;
            case 0x0636: lname = "z\xCB\x88\xC9\x91" "d"; break;
            case 0x0637: lname = "t\xCB\x88\xC9\x91"; break;
            case 0x0638: lname = "z\xCB\x88\xC9\x91"; break;
            case 0x0639: lname = "\xCA\x94\xCB\x88" "ejn"; break;
            case 0x063A: lname = "q\xCB\x88" "ejn"; break;
            case 0x0641: lname = "f\xCB\x88" "e\xCB\x90"; break;
            case 0x0642: lname = "q\xCB\x88\xC9\x91" "f"; break;
            case 0x06A9: lname = "k\xCB\x88\xC9\x91" "f"; break;
            case 0x06AF: lname = "\xC9\xA1\xCB\x88\xC9\x91" "f"; break;
            case 0x0644: lname = "l\xCB\x88\xC9\x91m"; break;
            case 0x0645: lname = "m\xCB\x88i\xCB\x90m"; break;
            case 0x0646: lname = "n\xCB\x88u\xCB\x90n"; break;
            case 0x0648: lname = "v\xCB\x88\xC9\x91v"; break;
            case 0x0647: lname = "h\xCB\x88" "e\xCB\x90"; break;
            case 0x06CC: lname = "j\xCB\x88" "e\xCB\x90"; break;
            default: break;
        }
        if (lname) {
            strcpy(out, lname);
            return out;
        }
    }
    uint32_t *cps = (uint32_t *)xmalloc(n_cps * sizeof(uint32_t));
    size_t idx = 0;
    scan = word_utf8;
    while (*scan && idx < n_cps) {
        unsigned char c = (unsigned char)*scan;
        if (c < 0x80) { cp = c; scan += 1; }
        else if ((c >> 5) == 0x06 && scan[1]) {
            cp = ((unsigned)(c & 0x1F) << 6) | (unsigned)(scan[1] & 0x3F);
            scan += 2;
        } else if ((c >> 4) == 0x0E && scan[1] && scan[2]) {
            cp = ((unsigned)(c & 0x0F) << 12) | ((unsigned)(scan[1] & 0x3F) << 6) | (unsigned)(scan[2] & 0x3F);
            scan += 3;
        } else if ((c >> 3) == 0x1E && scan[1] && scan[2] && scan[3]) {
            cp = ((unsigned)(c & 0x07) << 18) | ((unsigned)(scan[1] & 0x3F) << 12) |
                 ((unsigned)(scan[2] & 0x3F) << 6) | (unsigned)(scan[3] & 0x3F);
            scan += 4;
        } else { cp = c; scan += 1; }
        cps[idx++] = cp;
    }

    /* شمارش بخش‌های جداشده با نیم‌فاصله تا فقط یک تکیهٔ اصلی (روی آخرین بخش) درج شود */
    size_t last_seg_end = 0;
    for (size_t i = 0; i <= idx; i++) {
        if (i == idx || cps[i] == 0x200C) {
            if (i > last_seg_end) last_seg_end = i;
        }
    }

    size_t seg_start = 0;
    for (size_t i = 0; i <= idx; i++) {
        if (i == idx || cps[i] == 0x200C) {
            if (i > seg_start) {
                int is_last = (i == last_seg_end);
                fa_wf_build_segment(cps + seg_start, i - seg_start, &out, &out_len, &cap, is_last);
            }
            seg_start = i + 1;
        }
    }

    free(cps);
    return out;
}

#define FA_EZAFE_MARK "\xEE\x80\x84"

static inline size_t fa_ipa_strip_tags(const char *val, int *has_ez_out, int *has_adj_out) {
    if (has_ez_out) *has_ez_out = 0;
    if (has_adj_out) *has_adj_out = 0;
    if (!val) return 0;
    size_t len = strlen(val);
    if (len >= 3 && val[len - 3] == '|' && val[len - 2] == 'e' && val[len - 1] == 'z') {
        if (has_ez_out) *has_ez_out = 1;
        return len - 3;
    }
    if (len >= 4 && val[len - 4] == '|' && val[len - 3] == 'a' && val[len - 2] == 'd' && val[len - 1] == 'j') {
        if (has_adj_out) *has_adj_out = 1;
        return len - 4;
    }
    return len;
}

static inline size_t fa_ipa_strip_ez(const char *val, int *has_ez_out) {
    return fa_ipa_strip_tags(val, has_ez_out, NULL);
}

static char *fa_strdup_strip_ez(const char *val) {
    size_t n = fa_ipa_strip_ez(val, NULL);
    char *p = (char *)xmalloc(n + 1);
    if (n > 0) memcpy(p, val, n);
    p[n] = '\0';
    return p;
}

static int fa_should_apply_dic_ezafe(const FaDict *d, const FaG2PRules *rules, const char *after_p,
                                     const char *sp_mi, size_t mi_len,
                                     const char *sp_nemi, size_t nemi_len) {
    if (!after_p || !*after_p) return 0;
    /* اگر کسرهٔ اضافهٔ صریح (U+E004) از قبل وجود دارد، تکراری نگذار */
    if ((unsigned char)after_p[0] == 0xEE &&
        (unsigned char)after_p[1] == 0x80 &&
        (unsigned char)after_p[2] == 0x84) {
        return 0;
    }
    /* فقط در مرز فاصلهٔ واقعی بین دو واژه (نه پیش از نیم‌فاصله یا سجاوندی) */
    if (*after_p != ' ') return 0;
    const char *q = after_p;
    while (*q == ' ') q++;
    if ((unsigned char)q[0] == 0xEE && (unsigned char)q[1] == 0x80 && (unsigned char)q[2] == 0x89) {
        return 1; /* نشانگر واژهٔ انگلیسی در استریم (مثل درباره Python، رئیس Google) */
    }
    if ((unsigned char)q[0] == 0xEE && (unsigned char)q[1] == 0x80 && (unsigned char)q[2] == 0x85) {
        q += 3; /* نشانگر واژهٔ لاتین قدیمی */
    }
    if (!*q) return 0;

    unsigned first_cp = 0;
    utf8_next(q, &first_cp);
    if (!fa_wf_is_letter(first_cp)) return 0;

    char next_w[64];
    size_t nw_len = 0;
    const char *walk = q;
    while (*walk) {
        unsigned wcp = 0;
        const char *nx = utf8_next(walk, &wcp);
        if (fa_wf_is_letter(wcp)) {
            size_t cl = (size_t)(nx - walk);
            if (nw_len + cl < sizeof(next_w)) {
                memcpy(next_w + nw_len, walk, cl);
                nw_len += cl;
            } else {
                break;
            }
            walk = nx;
        } else if (fa_is_diacritic_cp(wcp)) {
            walk = nx;
        } else {
            break;
        }
    }
    next_w[nw_len] = '\0';
    if (nw_len == 0) return 0;

    /* اگر واژهٔ بعدی پیشوند فعلی «می/نمی» (با یا بدون نیم‌فاصله) یا فعل صرف‌شدهٔ خالص است، اضافه نگذار */
    if (mi_len > 0 && nw_len == mi_len && memcmp(next_w, sp_mi, mi_len) == 0) return 0;
    if (nemi_len > 0 && nw_len == nemi_len && memcmp(next_w, sp_nemi, nemi_len) == 0) return 0;
    if (d) {
        uint8_t npos = fa_dict_pos(d, next_w);
        if ((npos & FA_POS_VERB) != 0u && (npos & (FA_POS_NOUN | FA_POS_ADJ)) == 0u) return 0;
    }

    const char *blk = fa_rules_kv(rules, "sp.ezafe_block_next");
    if (blk && *blk && fa_space_list_contains(blk, next_w)) return 0;
    return 1;
}

typedef enum {
    FA_STEM_CONS = 0,
    FA_STEM_VOWEL_A,
    FA_STEM_VOWEL_UI,
    FA_STEM_SILENT_H
} FaStemEndKind;

static FaStemEndKind fa_classify_stem_end(const char *stem, size_t stem_bytes,
                                          const char *stem_ipa, size_t *letter_cnt_out) {
    uint32_t cps[32];
    size_t n = 0;
    const char *s = stem;
    const char *end = stem + stem_bytes;
    while (s < end && n < 32) {
        unsigned cp = 0;
        const char *nx = utf8_next(s, &cp);
        if (nx > end) break;
        if (fa_wf_is_letter(cp)) cps[n++] = cp;
        s = nx;
    }
    if (letter_cnt_out) *letter_cnt_out = n;
    if (n == 0) return FA_STEM_CONS;

    uint32_t last = cps[n - 1];
    uint32_t prev = (n >= 2) ? cps[n - 2] : 0;

    if (last == 0x0622 || last == 0x0627) {
        return FA_STEM_VOWEL_A;
    }

    /* در صورت وجود آوانگاریِ ریشه، پایانِ آواییِ واقعی برای «و/ی/ه» معیار دقیق‌تری از املاست */
    if (stem_ipa && *stem_ipa) {
        size_t ilen = fa_ipa_strip_ez(stem_ipa, NULL);
        while (ilen >= 2 && (unsigned char)stem_ipa[ilen - 2] == 0xCB && (unsigned char)stem_ipa[ilen - 1] == 0x90) {
            ilen -= 2; /* حذف ː پایانی */
        }
        if (ilen > 0) {
            unsigned char lc = (unsigned char)stem_ipa[ilen - 1];
            int ends_alpha_a = (ilen >= 2 && (unsigned char)stem_ipa[ilen - 2] == 0xC9 && lc == 0x91); /* ɑ */
            if (last == 0x0648 || last == 0x06CC) {
                if (ends_alpha_a) return FA_STEM_VOWEL_A;
                if (lc == 'i' || lc == 'u' || lc == 'o') return FA_STEM_VOWEL_UI;
                return FA_STEM_CONS;
            }
            if (last == 0x0647) {
                if (lc == 'e') return FA_STEM_SILENT_H;
                if (lc == 'h') return FA_STEM_CONS;
            }
        }
    }

    if (last == 0x06CC) {
        if (prev == 0x0622 || prev == 0x0627 || prev == 0x0648) {
            return FA_STEM_CONS;
        }
        return FA_STEM_VOWEL_UI;
    }
    if (last == 0x0648) {
        if (prev == 0x0622 || prev == 0x0627 || prev == 0x06CC) {
            return FA_STEM_CONS;
        }
        return FA_STEM_VOWEL_UI;
    }
    if (last == 0x0647) {
        if (n >= 3 && prev != 0x0622 && prev != 0x0627 && prev != 0x0648 && prev != 0x06CC) {
            return FA_STEM_SILENT_H;
        }
        return FA_STEM_CONS;
    }
    return FA_STEM_CONS;
}

static const char *fa_lookup_attached_clitic(const FaG2PRules *rules,
                                             const char *tail, FaStemEndKind end_kind,
                                             uint32_t stem_last_cp, int *out_stress_mode) {
    if (!rules || !rules->loaded || !tail || !*tail) {
        if (out_stress_mode) *out_stress_mode = 0;
        return NULL;
    }

    if (tail[0] == '\xDB' && tail[1] == '\x8C' && tail[2] == '\0') {
        if (out_stress_mode) *out_stress_mode = (int)rules->ye_raw[20];
        if (end_kind == FA_STEM_CONS) return fa_rules_str(rules, rd_u32_le(rules->ye_raw + 0u));
        if (end_kind == FA_STEM_VOWEL_UI && stem_last_cp == 0x06CC) return fa_rules_str(rules, rd_u32_le(rules->ye_raw + 8u));
        if (end_kind == FA_STEM_VOWEL_A) return fa_rules_str(rules, rd_u32_le(rules->ye_raw + 4u));
        if (end_kind == FA_STEM_SILENT_H) return fa_rules_str(rules, rd_u32_le(rules->ye_raw + 16u));
        return fa_rules_str(rules, rd_u32_le(rules->ye_raw + 12u));
    }

    /* در فارسی پسوند نکرهٔ «ای» به واژهٔ مختوم به «ی» بدون نیم‌فاصله نمی‌چسبد؛
     * صورت «...یای» همواره «...یا + یِ اضافه» است (مثل جغرافیای، آسیای، دریای) نه «جغرافی + ای» */
    if (stem_last_cp == 0x06CCu &&
        (unsigned char)tail[0] == 0xD8 && (unsigned char)tail[1] == 0xA7 &&
        (unsigned char)tail[2] == 0xDB && (unsigned char)tail[3] == 0x8C && tail[4] == '\0') {
        if (out_stress_mode) *out_stress_mode = 0;
        return NULL;
    }

    uint32_t lo = 0, hi = rules->n_clitic;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *rec = rules->clitic_raw + (size_t)mid * 24u;
        const char *suf = fa_rules_str(rules, rd_u32_le(rec + 0u));
        int cmp = strcmp(suf, tail);
        if (cmp == 0) {
            int sm = (int)rec[20];
            if (end_kind == FA_STEM_SILENT_H &&
                tail[0] == '\xD8' && tail[1] == '\xA7' &&
                tail[2] == '\xD8' && tail[3] == '\xAA' && tail[4] == '\0') {
                sm = 0;
            }
            if (out_stress_mode) *out_stress_mode = sm;
            switch (end_kind) {
                case FA_STEM_VOWEL_A:  return fa_rules_str(rules, rd_u32_le(rec + 8u));
                case FA_STEM_VOWEL_UI: return fa_rules_str(rules, rd_u32_le(rec + 12u));
                case FA_STEM_SILENT_H: return fa_rules_str(rules, rd_u32_le(rec + 16u));
                default:               return fa_rules_str(rules, rd_u32_le(rec + 4u));
            }
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (out_stress_mode) *out_stress_mode = 0;
    return NULL;
}

static int fa_is_ipa_vowel_start(const char *s) {
    unsigned char c0 = (unsigned char)s[0];
    if (c0 == 'a' || c0 == 'e' || c0 == 'i' || c0 == 'o' || c0 == 'u') return 1;
    /* ɑ = C9 91 */
    if (c0 == 0xC9 && (unsigned char)s[1] == 0x91) return 1;
    return 0;
}

static size_t fa_strip_primary_stress_range(char *buf, size_t start, size_t len) {
    size_t r = start, w = start;
    while (r < len) {
        if (r + 1 < len && (unsigned char)buf[r] == 0xCB && (unsigned char)buf[r + 1] == 0x88) {
            r += 2;
            continue;
        }
        buf[w++] = buf[r++];
    }
    buf[w] = '\0';
    return w;
}

/* add_stress_mode: 0=none, 1=first vowel (ها+ضمیر پیوسته), 2=last vowel (پسوندهای اشتقاقی/مکانی/فاعلی فارسی) */
static void fa_append_ipa_with_stress(char **out, size_t *out_len, size_t *out_cap,
                                      const char *ipa, size_t ipa_len, int strip_stress, int add_stress_mode) {
    size_t need = ipa_len + 4;
    if (*out_len + need > *out_cap) {
        while (*out_len + need > *out_cap) *out_cap *= 2;
        *out = (char *)realloc(*out, *out_cap);
        if (!*out) { fprintf(stderr, "fatal: realloc failed\n"); exit(1); }
    }
    size_t target_v = (size_t)-1;
    if (add_stress_mode == 1) {
        for (size_t i = 0; i < ipa_len; i++) {
            if (fa_is_ipa_vowel_start(ipa + i)) { target_v = i; break; }
        }
    } else if (add_stress_mode == 2) {
        for (size_t i = 0; i < ipa_len; i++) {
            if (fa_is_ipa_vowel_start(ipa + i)) { target_v = i; }
        }
    }
    for (size_t i = 0; i < ipa_len; ) {
        if (strip_stress && i + 1 < ipa_len &&
            (unsigned char)ipa[i] == 0xCB && (unsigned char)ipa[i + 1] == 0x88) {
            i += 2;
            continue;
        }
        if (i == target_v) {
            (*out)[(*out_len)++] = '\xCB';
            (*out)[(*out_len)++] = '\x88';
        }
        (*out)[(*out_len)++] = ipa[i++];
    }
    (*out)[*out_len] = '\0';
}

static size_t fa_count_utf8_letters(const char *s, size_t bytes) {
    size_t cnt = 0;
    const char *cur = s;
    const char *end = s + bytes;
    while (cur < end) {
        unsigned cp = 0;
        const char *nx = utf8_next(cur, &cp);
        if (nx > end) break;
        if (fa_wf_is_letter(cp)) cnt++;
        cur = nx;
    }
    return cnt;
}
static int fa_is_known_prefix(const FaG2PRules *rules, const char *s, size_t len) {
    return fa_rules_list_has_exact(rules, rules ? rules->comp_offs : NULL, rules ? rules->n_comp_pre : 0, s, len);
}

static char *fa_eval_rhs_ipa(const FaDict *d, const FaG2PRules *rules, const char *rhs, size_t rlen,
                             int depth, int *out_score) {
    if (!rhs || rlen == 0 || rlen >= 128) return NULL;
    char buf[128];
    memcpy(buf, rhs, rlen);
    buf[rlen] = '\0';

    size_t r_letters = fa_count_utf8_letters(buf, rlen);

    const char *direct = fa_dict_find(d, buf);
    if (direct) {
        *out_score += 20 + (int)(r_letters * 3);
        return fa_strdup_strip_ez(direct);
    }

    if (r_letters >= 3) {
        const char *cur = buf;
        const char *end = buf + rlen;
        const char *best_sval = NULL;
        const char *best_cipa = NULL;
        int best_sm = 0;
        int best_stem_score = -1;
        size_t stem_let = 0;
        unsigned last_letter_cp = 0;

        while (cur < end) {
            unsigned cp = 0;
            const char *nx = utf8_next(cur, &cp);
            if (nx == cur) break;
            if (fa_wf_is_letter(cp)) {
                stem_let++;
                last_letter_cp = cp;
            }
            size_t stem_b = (size_t)(nx - buf);
            if (stem_b < rlen && stem_let >= 2) {
                char stem_buf[128];
                memcpy(stem_buf, buf, stem_b);
                stem_buf[stem_b] = '\0';
                const char *sval = fa_dict_find(d, stem_buf);
                if (sval) {
                    char tail_clean[64];
                    size_t tlen = 0, tail_let = 0;
                    const char *tcur = nx;
                    while (tcur < end) {
                        unsigned tcp = 0;
                        const char *tnx = utf8_next(tcur, &tcp);
                        if (tnx == tcur) break;
                        if (fa_wf_is_letter(tcp)) {
                            size_t cl = (size_t)(tnx - tcur);
                            if (tlen + cl < sizeof(tail_clean)) {
                                memcpy(tail_clean + tlen, tcur, cl);
                                tlen += cl;
                                tail_let++;
                            }
                        }
                        tcur = tnx;
                    }
                    tail_clean[tlen] = '\0';
                    if (tlen > 0 && tail_let >= 1 && (tail_let >= 2 || stem_let >= 3)) {
                        int cand_sc = 16 + (int)(stem_let * 3) + (int)tail_let;
                        if (cand_sc > best_stem_score) {
                            FaStemEndKind ek = fa_classify_stem_end(stem_buf, stem_b, sval, NULL);
                            int sm = 0;
                            const char *cipa = fa_lookup_attached_clitic(rules, tail_clean, ek, last_letter_cp, &sm);
                            if (cipa) {
                                best_sval = sval;
                                best_cipa = cipa;
                                best_sm = sm;
                                best_stem_score = cand_sc;
                            }
                        }
                    }
                }
            }
            cur = nx;
        }
        if (best_sval) {
            size_t svlen = fa_ipa_strip_ez(best_sval, NULL);
            while (svlen > 0 && best_sval[svlen - 1] == ' ') svlen--;
            size_t clen = strlen(best_cipa);
            size_t cap = svlen + clen + 8;
            char *comb = (char *)xmalloc(cap);
            size_t olen = 0;
            fa_append_ipa_with_stress(&comb, &olen, &cap, best_sval, svlen, (best_sm != 0), 0);
            fa_append_ipa_with_stress(&comb, &olen, &cap, best_cipa, clen, 0, best_sm);
            *out_score += best_stem_score;
            return comb;
        }
    }

    if (depth < 1 && r_letters >= 5) {
        const char *cur = buf;
        const char *end = buf + rlen;
        const char *best_lval = NULL;
        char *best_r_ipa = NULL;
        int best_rec_sc = -10000;
        size_t l_let = 0;

        while (cur < end) {
            unsigned cp = 0;
            const char *nx = utf8_next(cur, &cp);
            if (nx == cur) break;
            if (fa_wf_is_letter(cp)) l_let++;
            size_t sp = (size_t)(nx - buf);
            size_t rem_let = r_letters - l_let;
            if (sp > 0 && sp < rlen &&
                (l_let >= 3 || (l_let == 2 && fa_is_known_prefix(rules, buf, sp))) &&
                rem_let >= 3) {
                char lbuf[128];
                memcpy(lbuf, buf, sp);
                lbuf[sp] = '\0';
                const char *lval = fa_dict_find(d, lbuf);
                if (lval) {
                    int sub_sc = 0;
                    char *r_ipa = fa_eval_rhs_ipa(d, rules, buf + sp, rlen - sp, depth + 1, &sub_sc);
                    if (r_ipa) {
                        int cand_sc = sub_sc + (int)(l_let * 2) - 12;
                        if (cand_sc > best_rec_sc) {
                            free(best_r_ipa);
                            best_lval = lval;
                            best_r_ipa = r_ipa;
                            best_rec_sc = cand_sc;
                        } else {
                            free(r_ipa);
                        }
                    }
                }
            }
            cur = nx;
        }
        if (best_lval && best_r_ipa) {
            size_t ll = fa_ipa_strip_ez(best_lval, NULL);
            while (ll > 0 && best_lval[ll - 1] == ' ') ll--;
            size_t cap = ll + strlen(best_r_ipa) + 8;
            char *comb = (char *)xmalloc(cap);
            size_t olen = 0;
            fa_append_ipa_with_stress(&comb, &olen, &cap, best_lval, ll, 1, 0);
            fa_append_ipa_with_stress(&comb, &olen, &cap, best_r_ipa, strlen(best_r_ipa), 0, 0);
            free(best_r_ipa);
            *out_score += best_rec_sc;
            return comb;
        }
    }

    return NULL;
}

/* جلوگیری از تکه‌تکه‌شدنِ واژه‌های OOV به پسوندهای دوحرفیِ ضمیر/حرف‌اضافه/حرف‌ربط یا مختوم به «ی» (مثل باز+وی، چاق+وی، زان+وی) */
static int fa_rhs_split_allowed(const FaDict *d, const char *rbuf, size_t rbytes, size_t r_let) {
    if (r_let != 2) return 1;
    if (rbytes >= 2 && (unsigned char)rbuf[rbytes - 2] == 0xDB && (unsigned char)rbuf[rbytes - 1] == 0x8C) {
        return 0; /* پایان دوحرفی با «ی» (وی/ای/دی/نی/ری/کی/می/پی/سی/گی) هرگز جزء دوم ترکیب بی‌نیم‌فاصله نیست */
    }
    uint8_t rp = fa_dict_pos(d, rbuf);
    if ((rp & (FA_POS_PRON | FA_POS_PREP | FA_POS_CONJ | FA_POS_DET | FA_POS_ADV)) != 0u) {
        return 0;
    }
    return 1;
}

static int fa_is_arabic_sun_cp(unsigned cp) {
    return cp == 0x062Au || cp == 0x062Bu || cp == 0x062Fu || cp == 0x0630u ||
           cp == 0x0631u || cp == 0x0632u || cp == 0x0633u || cp == 0x0634u ||
           cp == 0x0635u || cp == 0x0636u || cp == 0x0637u || cp == 0x0638u ||
           cp == 0x0644u || cp == 0x0646u;
}

static char *fa_try_compound_split(const FaDict *d, const FaG2PRules *rules, const char *wbuf, size_t wbytes) {
    if (!wbuf || wbytes == 0 || wbytes >= 128) return NULL;

    /* اگر واژهٔ OOV با پسوند جمع (داده از sp.pl_sufs در fa_rules.bin: هایی/های/ها) تمام شود
     * (بدون نیم‌فاصله مثل رفتارهای، جستارهای، گفتارهای)، ابتدا پسوند جمع را جدا کن و ریشه را حل کن
     * تا شکافتن مرکب وسطِ «های» را نبرد (مثلاً رفت + اره + ای!) */
    {
        const char *pl_list = fa_rules_kv(rules, "sp.pl_sufs");
        if (pl_list && *pl_list) {
            const char *plp = pl_list;
            while (*plp) {
                while (*plp == ' ') plp++;
                if (!*plp) break;
                const char *ple = plp;
                while (*ple && *ple != ' ') ple++;
                size_t slen = (size_t)(ple - plp);
                if (slen > 0 && slen < 16u && wbytes > slen + 4u &&
                    memcmp(wbuf + wbytes - slen, plp, slen) == 0) {
                    char suf_buf[16];
                    memcpy(suf_buf, plp, slen);
                    suf_buf[slen] = '\0';
                    size_t stem_b = wbytes - slen;
                    while (stem_b >= 3u &&
                           (unsigned char)wbuf[stem_b - 3u] == 0xE2 &&
                           (unsigned char)wbuf[stem_b - 2u] == 0x80 &&
                           (unsigned char)wbuf[stem_b - 1u] == 0x8C) {
                        stem_b -= 3u;
                    }
                    if (stem_b >= 6u && stem_b < 112u && fa_count_utf8_letters(wbuf, stem_b) >= 3u) {
                        char sbuf[112];
                        memcpy(sbuf, wbuf, stem_b);
                        sbuf[stem_b] = '\0';
                        const char *sval = fa_dict_find(d, sbuf);
                        char *s_dyn = NULL;
                        if (!sval) {
                            s_dyn = fa_try_compound_split(d, rules, sbuf, stem_b);
                            if (!s_dyn) s_dyn = fa_fallback_word_ipa(sbuf, 0);
                            sval = s_dyn;
                        }
                        if (sval) {
                            unsigned last_scp = 0;
                            const char *bk = sbuf + stem_b;
                            while (bk > sbuf) {
                                const char *pb = bk - 1;
                                while (pb > sbuf && (((unsigned char)*pb & 0xC0) == 0x80)) pb--;
                                unsigned cp = 0;
                                utf8_next(pb, &cp);
                                if (!fa_is_diacritic_cp(cp)) { last_scp = cp; break; }
                                bk = pb;
                            }
                            FaStemEndKind ek = fa_classify_stem_end(sbuf, stem_b, sval, NULL);
                            int sm = 0;
                            const char *cipa = fa_lookup_attached_clitic(rules, suf_buf, ek, last_scp, &sm);
                            if (cipa) {
                                size_t svlen = fa_ipa_strip_ez(sval, NULL);
                                while (svlen > 0 && sval[svlen - 1] == ' ') svlen--;
                                size_t clen = strlen(cipa);
                                size_t cap = svlen + clen + 8u;
                                char *comb = (char *)xmalloc(cap);
                                size_t olen = 0;
                                fa_append_ipa_with_stress(&comb, &olen, &cap, sval, svlen, (sm != 0), 0);
                                fa_append_ipa_with_stress(&comb, &olen, &cap, cipa, clen, 0, sm);
                                free(s_dyn);
                                return comb;
                            }
                        }
                        free(s_dyn);
                    }
                    break;
                }
                plp = ple;
            }
        }
    }

    const char *ar_al_w = fa_rules_kv(rules, "sp.ar_al");
    size_t ar_al_len = ar_al_w ? strlen(ar_al_w) : 0u;

    /* قاعدهٔ عام پیشوند «الـ» عربی در ابتدای کلمه (داده از sp.ar_al در fa_rules.bin، با ادغام حروف شمسی) */
    if (ar_al_len > 0 && wbytes >= ar_al_len + 4 && memcmp(wbuf, ar_al_w, ar_al_len) == 0) {
        const char *rptr = wbuf + ar_al_len;
        size_t rlen = wbytes - ar_al_len;
        if (rlen >= 4 && rlen < 96 && fa_count_utf8_letters(rptr, rlen) >= 2) {
            char rbuf[96];
            memcpy(rbuf, rptr, rlen);
            rbuf[rlen] = '\0';
            const char *rval = fa_dict_find(d, rbuf);
            char *r_dyn = NULL;
            if (!rval) {
                r_dyn = fa_try_compound_split(d, rules, rptr, rlen);
                if (!r_dyn && fa_count_utf8_letters(rptr, rlen) >= 3u) {
                    r_dyn = fa_fallback_word_ipa(rbuf, 0);
                }
                rval = r_dyn;
            }
            if (rval) {
                unsigned first_rcp = 0;
                utf8_next(rptr, &first_rcp);
                int is_sun = fa_is_arabic_sun_cp(first_rcp);
                size_t rvlen = fa_ipa_strip_ez(rval, NULL);
                while (rvlen > 0 && rval[rvlen - 1] == ' ') rvlen--;
                const char *rc = rval;
                if (rvlen >= 2 && (unsigned char)rc[0] == 0xCB &&
                    ((unsigned char)rc[1] == 0x88 || (unsigned char)rc[1] == 0x8C)) {
                    rc += 2;
                }
                int clen = utf8_char_len((unsigned char)*rc);
                size_t cap = rvlen + 16;
                char *comb = (char *)xmalloc(cap);
                size_t olen = 0;
                if (is_sun && clen > 0 && (size_t)(rc - rval) + (size_t)clen <= rvlen) {
                    fa_append_ipa_with_stress(&comb, &olen, &cap, "\xCA\x94" "a", 3, 0, 0);
                    fa_append_ipa_with_stress(&comb, &olen, &cap, rc, (size_t)clen, 0, 0);
                } else {
                    fa_append_ipa_with_stress(&comb, &olen, &cap, "\xCA\x94" "al", 4, 0, 0);
                }
                fa_append_ipa_with_stress(&comb, &olen, &cap, rval, rvlen, 0, 0);
                free(r_dyn);
                return comb;
            }
        }
    }

    /* قاعدهٔ عام ترکیبات عربیِ مختوم به «الله / اللهی» (داده از sp.allah / sp.allahi در fa_rules.bin) */
    {
        const char *allah_suf  = fa_rules_kv(rules, "sp.allah");
        const char *allahi_suf = fa_rules_kv(rules, "sp.allahi");
        const size_t allah_len  = allah_suf ? strlen(allah_suf) : 0u;
        const size_t allahi_len = allahi_suf ? strlen(allahi_suf) : 0u;
        size_t suf_len = 0;
        int is_allahi = 0;
        if (allahi_len > 0 && wbytes > allahi_len &&
            memcmp(wbuf + wbytes - allahi_len, allahi_suf, allahi_len) == 0) {
            suf_len = allahi_len;
            is_allahi = 1;
        } else if (allah_len > 0 && wbytes > allah_len &&
                   memcmp(wbuf + wbytes - allah_len, allah_suf, allah_len) == 0) {
            suf_len = allah_len;
        }
        if (suf_len > 0) {
            size_t plen = wbytes - suf_len;
            while (plen >= 3 &&
                   (unsigned char)wbuf[plen - 3] == 0xE2 &&
                   (unsigned char)wbuf[plen - 2] == 0x80 &&
                   (unsigned char)wbuf[plen - 1] == 0x8C) {
                plen -= 3;
            }
            if (plen >= 4 && plen < 96 && fa_count_utf8_letters(wbuf, plen) >= 2) {
                char pbuf[96];
                memcpy(pbuf, wbuf, plen);
                pbuf[plen] = '\0';
                const char *pval = fa_dict_find(d, pbuf);
                if (pval) {
                    size_t pvlen = fa_ipa_strip_ez(pval, NULL);
                    while (pvlen > 0 && pval[pvlen - 1] == ' ') pvlen--;
                    const char *tail_ipa = is_allahi ? "oll\xC9\x91h\xCB\x88i\xCB\x90" : "oll\xCB\x88\xC9\x91h";
                    const char *glide = "";
                    if (pvlen >= 3 && pval[pvlen - 3] == 'i' &&
                        (unsigned char)pval[pvlen - 2] == 0xCB && (unsigned char)pval[pvlen - 1] == 0x90) {
                        glide = "j";
                    } else if (pvlen >= 1 && pval[pvlen - 1] == 'i') {
                        glide = "j";
                    } else if (pvlen >= 2 &&
                               (unsigned char)pval[pvlen - 2] == 0xC9 && (unsigned char)pval[pvlen - 1] == 0x91) {
                        glide = "\xCA\x94";
                    }
                    size_t cap = pvlen + strlen(glide) + strlen(tail_ipa) + 8;
                    char *comb = (char *)xmalloc(cap);
                    size_t olen = 0;
                    fa_append_ipa_with_stress(&comb, &olen, &cap, pval, pvlen, 1, 0);
                    if (*glide) fa_append_ipa_with_stress(&comb, &olen, &cap, glide, strlen(glide), 0, 0);
                    fa_append_ipa_with_stress(&comb, &olen, &cap, tail_ipa, strlen(tail_ipa), 0, 0);
                    return comb;
                }
            }
        }
    }

    /* قاعدهٔ عام ترکیبات عربی با «الـ» میانی (ضمهٔ -ol- + ادغام حروف شمسی) */
    if (ar_al_len > 0) for (size_t sp = 4; sp + ar_al_len + 2 < wbytes; sp++) {
        if (memcmp(wbuf + sp, ar_al_w, ar_al_len) == 0) {
            size_t llen = sp;
            while (llen >= 3 &&
                   (unsigned char)wbuf[llen - 3] == 0xE2 &&
                   (unsigned char)wbuf[llen - 2] == 0x80 &&
                   (unsigned char)wbuf[llen - 1] == 0x8C) {
                llen -= 3;
            }
            const char *rptr = wbuf + sp + ar_al_len;
            size_t rlen = wbytes - (sp + ar_al_len);
            if (llen >= 4 && llen < 64 && rlen >= 4 && rlen < 64 &&
                fa_count_utf8_letters(wbuf, llen) >= 3 && fa_count_utf8_letters(rptr, rlen) >= 3) {
                char lbuf[64], rbuf[64];
                memcpy(lbuf, wbuf, llen); lbuf[llen] = '\0';
                memcpy(rbuf, rptr, rlen); rbuf[rlen] = '\0';
                const char *lval = fa_dict_find(d, lbuf);
                const char *rval = fa_dict_find(d, rbuf);
                char *r_fb = NULL;
                if (lval && !rval) {
                    r_fb = fa_fallback_word_ipa(rbuf, 0);
                    rval = r_fb;
                }
                if (lval && rval) {
                    unsigned first_rcp = 0;
                    utf8_next(rptr, &first_rcp);
                    int is_sun = fa_is_arabic_sun_cp(first_rcp);
                    size_t lvlen = fa_ipa_strip_ez(lval, NULL);
                    size_t rvlen = fa_ipa_strip_ez(rval, NULL);
                    while (lvlen > 0 && lval[lvlen - 1] == ' ') lvlen--;
                    while (rvlen > 0 && rval[rvlen - 1] == ' ') rvlen--;
                    /* اولین همخوان IPA برای ادغام شمسی (با رد شدن از علامت تکیهٔ ابتدایی) */
                    const char *rc = rval;
                    if (rvlen >= 2 && (unsigned char)rc[0] == 0xCB &&
                        ((unsigned char)rc[1] == 0x88 || (unsigned char)rc[1] == 0x8C)) {
                        rc += 2;
                    }
                    int clen = utf8_char_len((unsigned char)*rc);
                    size_t cap = lvlen + rvlen + 16;
                    char *comb = (char *)xmalloc(cap);
                    size_t olen = 0;
                    fa_append_ipa_with_stress(&comb, &olen, &cap, lval, lvlen, 1, 0);
                    if (is_sun && clen > 0 && (size_t)(rc - rval) + (size_t)clen <= rvlen) {
                        fa_append_ipa_with_stress(&comb, &olen, &cap, "o", 1, 0, 0);
                        fa_append_ipa_with_stress(&comb, &olen, &cap, rc, (size_t)clen, 0, 0);
                    } else {
                        fa_append_ipa_with_stress(&comb, &olen, &cap, "ol", 2, 0, 0);
                    }
                    fa_append_ipa_with_stress(&comb, &olen, &cap, rval, rvlen, 0, 0);
                    free(r_fb);
                    return comb;
                }
                free(r_fb);
            }
        }
    }

    /* قاعدهٔ ترکیبات عطفیِ چسبیده «XوY» (مثل چپوراست، بالاوپایین، پشتورو، کموبیش) هنگامی که «X و Y» در دیکشنری باشد */
    for (size_t sp = 4; sp + 4 <= wbytes; sp++) {
        if ((unsigned char)wbuf[sp] == 0xD9 && (unsigned char)wbuf[sp + 1] == 0x88) {
            size_t llen = sp;
            const char *rptr = wbuf + sp + 2;
            size_t rlen = wbytes - (sp + 2);
            if (llen >= 4 && llen < 60 && rlen >= 4 && rlen < 60 &&
                fa_count_utf8_letters(wbuf, llen) >= 2 && fa_count_utf8_letters(rptr, rlen) >= 2) {
                char lbuf[64], rbuf[64];
                memcpy(lbuf, wbuf, llen); lbuf[llen] = '\0';
                memcpy(rbuf, rptr, rlen); rbuf[rlen] = '\0';
                if (fa_vav_is_dict_idiom(d, lbuf, llen, rbuf, rlen)) {
                    const char *lval = fa_dict_find(d, lbuf);
                    const char *rval = fa_dict_find(d, rbuf);
                    if (lval && rval) {
                        size_t lvlen = fa_ipa_strip_ez(lval, NULL);
                        size_t rvlen = fa_ipa_strip_ez(rval, NULL);
                        while (lvlen > 0 && lval[lvlen - 1] == ' ') lvlen--;
                        while (rvlen > 0 && rval[rvlen - 1] == ' ') rvlen--;
                        /* بررسی مصوت پایانی جزء اول برای درج میانجی j پیش از o (مثل بالاوپایین -> bɑlɑjopɑjˈiːn) */
                        int l_vowel = 0;
                        if (lvlen > 0) {
                            size_t e = lvlen;
                            unsigned last = 0;
                            for (int pass = 0; pass < 2 && e > 0; pass++) {
                                size_t b = e - 1;
                                while (b > 0 && (((unsigned char)lval[b] & 0xC0) == 0x80)) b--;
                                unsigned cp = 0;
                                utf8_next(lval + b, &cp);
                                e = b;
                                last = cp;
                                if (cp != 0x02D0) break;
                            }
                            if (last == 'a' || last == 'e' || last == 'i' || last == 'o' || last == 'u' ||
                                last == 0x0251 || last == 0x0259 || last == 0x025B || last == 0x0254 || last == 0x00E6) {
                                l_vowel = 1;
                            }
                        }
                        size_t cap = lvlen + rvlen + 12;
                        char *comb = (char *)xmalloc(cap);
                        size_t olen = 0;
                        fa_append_ipa_with_stress(&comb, &olen, &cap, lval, lvlen, 1, 0);
                        if (l_vowel) fa_append_ipa_with_stress(&comb, &olen, &cap, "jo", 2, 0, 0);
                        else         fa_append_ipa_with_stress(&comb, &olen, &cap, "o", 1, 0, 0);
                        fa_append_ipa_with_stress(&comb, &olen, &cap, rval, rvlen, 0, 0);
                        return comb;
                    }
                }
            }
        }
    }

    size_t cuts[64];
    size_t n_cuts = 0;
    const char *cur = wbuf;
    const char *end = wbuf + wbytes;
    while (cur < end && n_cuts < 64) {
        unsigned cp = 0;
        const char *nxt = utf8_next(cur, &cp);
        if (nxt == cur) break;
        if (fa_wf_is_letter(cp)) cuts[n_cuts++] = (size_t)(nxt - wbuf);
        cur = nxt;
    }
    if (n_cuts < 4) return NULL;

    int best_score = -1;
    int best_is_pref = 0;
    const char *best_lval = NULL;
    char *best_r_ipa = NULL;

    for (size_t idx = 0; idx < n_cuts; idx++) {
        size_t sp = cuts[idx];
        if (sp == 0 || sp >= wbytes) continue;
        size_t l_let = idx + 1;
        size_t r_let = n_cuts - l_let;
        if (l_let < 2 || r_let < 2) continue;

        int is_pref = fa_is_known_prefix(rules, wbuf, sp);
        /* ترکیبات ۴حرفی فقط با پیشوند دوحرفیِ ثبت‌شده در fa_rules.bin + جزء دوم دوحرفیِ مستقیم در دیکشنری */
        if (n_cuts == 4 && !(l_let == 2 && r_let == 2 && is_pref)) continue;
        /* هیچ جزء دوحرفیِ آغازشده با «ا» یا مختوم به «ی» (به‌جز پیشوندهای ثبت‌شده مثل بی/می) جزء اول ترکیب بی‌نیم‌فاصله نیست */
        if (l_let == 2 && !is_pref &&
            (r_let < 4 ||
             ((unsigned char)wbuf[0] == 0xD8 && (unsigned char)wbuf[1] == 0xA7) ||
             (sp >= 2 && (unsigned char)wbuf[sp - 2] == 0xDB && (unsigned char)wbuf[sp - 1] == 0x8C))) continue;
        /* اگر جزء دوم با «الـ» عربی شروع شود، از شکافتن معمولی رد شو (توسط قاعدهٔ الـ میانی با -ol- پوشش داده می‌شود) */
        if (ar_al_len > 0 && (wbytes - sp) >= ar_al_len + 4u &&
            memcmp(wbuf + sp, ar_al_w, ar_al_len) == 0) continue;
        if (r_let == 2 && ((!is_pref && l_let < 3) || !fa_rhs_split_allowed(d, wbuf + sp, wbytes - sp, r_let))) continue;
        if (n_cuts == 4 && !fa_dict_find(d, wbuf + sp)) continue;
        /* از شکافتن پسوند وام‌واژه‌ای «ـیسم» به «ـی + سم (sˈam)» جلوگیری کن (پوپولیسم، مونادیسم، دوآلیسم) */
        if (r_let == 2 && sp >= 2 && (wbytes - sp) == 4 &&
            (unsigned char)wbuf[sp - 2] == 0xDB && (unsigned char)wbuf[sp - 1] == 0x8C &&
            (unsigned char)wbuf[sp] == 0xD8 && (unsigned char)wbuf[sp + 1] == 0xB3 &&
            (unsigned char)wbuf[sp + 2] == 0xD9 && (unsigned char)wbuf[sp + 3] == 0x85) continue;

        char lbuf[128];
        memcpy(lbuf, wbuf, sp);
        lbuf[sp] = '\0';
        const char *lval = fa_dict_find(d, lbuf);
        if (!lval) continue;

        int sc = 10 + (int)(l_let * 3);
        if (is_pref) sc += 8;

        char *r_ipa = fa_eval_rhs_ipa(d, rules, wbuf + sp, wbytes - sp, 0, &sc);
        if (!r_ipa) continue;

        if (sc > best_score) {
            best_score = sc;
            best_is_pref = is_pref;
            best_lval = lval;
            free(best_r_ipa);
            best_r_ipa = r_ipa;
        } else {
            free(r_ipa);
        }
    }

    if (!best_lval || !best_r_ipa) {
        free(best_r_ipa);
        return NULL;
    }

    int lhs_has_ez = 0;
    size_t lvlen = fa_ipa_strip_ez(best_lval, &lhs_has_ez);
    while (lvlen > 0 && best_lval[lvlen - 1] == ' ') lvlen--;
    size_t cap = lvlen + strlen(best_r_ipa) + 12;
    char *comb = (char *)xmalloc(cap);
    size_t olen = 0;
    fa_append_ipa_with_stress(&comb, &olen, &cap, best_lval, lvlen, 1, 0);
    if (lhs_has_ez && best_is_pref) {
        fa_append_ipa_with_stress(&comb, &olen, &cap, "e", 1, 0, 0);
    }
    fa_append_ipa_with_stress(&comb, &olen, &cap, best_r_ipa, strlen(best_r_ipa), 0, 0);
    free(best_r_ipa);
    return comb;
}

static int fa_clitic_is_nominal(const FaG2PRules *rules, const char *tail) {
    if (!tail || !*tail) return 0;
    return fa_rules_list_has_exact(rules, rules ? rules->nom_offs : NULL, rules ? rules->n_nom : 0, tail, strlen(tail));
}

/* نگاشت دقیقِ نامِ حروفِ لاتین که در dic_fa.bin با واژه‌های فارسی هم‌املا هستند (از fa_rules.bin) */
static int fa_latin_letter_ipa(const FaG2PRules *rules, const char *s, size_t len,
                               const char **ipa_out, size_t *ipa_len_out) {
    const char *tbl = fa_rules_kv(rules, "sp.latin_code_letters");
    if (!tbl || !*tbl) tbl = fa_rules_kv(rules, "lat.homograph_letters");
    if (!tbl || !*tbl || !s || len == 0) return 0;
    const char *cur = tbl;
    while (*cur) {
        while (*cur == ' ') cur++;
        if (!*cur) break;
        const char *ws = cur;
        const char *col = NULL;
        while (*cur && *cur != ' ') {
            if (*cur == ':' && !col) col = cur;
            cur++;
        }
        if (col && (size_t)(col - ws) == len && memcmp(ws, s, len) == 0) {
            size_t ilen = (size_t)(cur - (col + 1));
            if (ipa_out) *ipa_out = col + 1;
            if (ipa_len_out) *ipa_len_out = ilen;
            return (ilen > 0);
        }
    }
    return 0;
}

static char *text_to_ipa_ex(const char *text, const FaDict *d,
                            const FaG2PRules *rules, const FaHomograph *homo,
                            const FaPosModel *pos) {
    size_t tlen = strlen(text);
    char *pword = (char *)xmalloc(tlen + 3);
    pword[0] = ' ';
    memcpy(pword + 1, text, tlen);
    pword[tlen + 1] = ' ';
    pword[tlen + 2] = '\0';

    size_t out_cap = strlen(pword) * 3 + 1;
    if (out_cap < 1024) out_cap = 1024;
    char *out = (char *)xmalloc(out_cap);
    out[0] = '\0';
    size_t out_len = 0;

    FaHomoClauseCtx homo_ctx;
    fa_homo_clause_init_pos(&homo_ctx, homo, d, pos, pword);

    const char *sp_ru    = fa_rules_kv(rules, "sp.ru");
    const char *sp_sar   = fa_rules_kv(rules, "sp.sar");
    const char *sp_block = fa_rules_kv(rules, "sp.ru_sar_block");
    const char *sp_mi    = fa_rules_kv(rules, "sp.mi");
    const char *sp_nemi  = fa_rules_kv(rules, "sp.nemi");
    const char *sp_inf   = fa_rules_kv(rules, "sp.inf_d_tail");
    const char *sp_tanv  = fa_rules_kv(rules, "sp.tanvin_t_tail");
    const char *sp_ar_al = fa_rules_kv(rules, "sp.ar_al");
    size_t mi_len    = strlen(sp_mi);
    size_t nemi_len  = strlen(sp_nemi);
    size_t ar_al_len = sp_ar_al ? strlen(sp_ar_al) : 0u;

    int zwnj_chain = 0;
    int zwnj_mi_prefix = 0;
    int in_latin_word = 0;
    size_t zwnj_word_out_start = 0;

    const char *p = pword;
    while (*p) {
        if ((unsigned char)p[0] == 0xEE && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x85) {
            in_latin_word = 1;
            zwnj_word_out_start = out_len;
            zwnj_mi_prefix = 0;
            p += 3;
            continue;
        }
        if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x8C) {
            zwnj_chain = 1;
            p += 3;
            continue;
        }
        if (in_latin_word) {
            const char *seg_end = p;
            while (*seg_end) {
                unsigned scp = 0;
                const char *snx = utf8_next(seg_end, &scp);
                if (fa_wf_is_letter(scp)) seg_end = snx;
                else break;
            }
            size_t seg_len = (size_t)(seg_end - p);
            if (seg_len == 4) {
                int has_zwnj_after = ((unsigned char)seg_end[0] == 0xE2 &&
                                      (unsigned char)seg_end[1] == 0x80 &&
                                      (unsigned char)seg_end[2] == 0x8C);
                int at_end_tok = (*seg_end == '\0' || *seg_end == ' ' || has_zwnj_after);
                if (at_end_tok) {
                    const char *lat_ipa = NULL;
                    size_t lat_ipa_len = 0;
                    if (fa_latin_letter_ipa(rules, p, seg_len, &lat_ipa, &lat_ipa_len)) {
                        if (zwnj_chain) {
                            out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                        }
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, lat_ipa, lat_ipa_len, 0, 0);
                        p = seg_end;
                        zwnj_chain = 0;
                        continue;
                    }
                }
            }
        }

        if (zwnj_chain && !zwnj_mi_prefix) {
            const char *seg_end = p;
            char zseg_buf[48];
            size_t zseg_len = 0, zseg_letters = 0;
            unsigned first_zcp = 0;
            while (*seg_end) {
                unsigned zcp = 0;
                const char *znx = utf8_next(seg_end, &zcp);
                if (fa_wf_is_letter(zcp)) {
                    size_t cl = (size_t)(znx - seg_end);
                    if (zseg_len + cl < sizeof(zseg_buf)) {
                        if (zseg_letters == 0) first_zcp = zcp;
                        memcpy(zseg_buf + zseg_len, seg_end, cl);
                        zseg_len += cl;
                        zseg_letters++;
                    } else {
                        zseg_len = 0;
                        break;
                    }
                    seg_end = znx;
                } else if (fa_is_diacritic_cp(zcp)) {
                    seg_end = znx;
                } else {
                    break;
                }
            }
            zseg_buf[zseg_len] = '\0';
            if (zseg_len > 0 && zseg_letters >= 2 && !(zseg_letters == 2 && first_zcp == 0x0627)) {
                FaStemEndKind prev_ek = FA_STEM_CONS;
                unsigned prev_last_cp = 0;
                if (p >= pword + 3) {
                    const char *pe = p - 3;
                    const char *ps = pe;
                    while (ps > pword) {
                        const char *bk = ps - 1;
                        while (bk > pword && (((unsigned char)*bk & 0xC0) == 0x80)) bk--;
                        unsigned bcp = 0;
                        utf8_next(bk, &bcp);
                        if (fa_wf_is_letter(bcp) || fa_is_diacritic_cp(bcp)) {
                            if (prev_last_cp == 0 && fa_wf_is_letter(bcp)) prev_last_cp = bcp;
                            ps = bk;
                        } else {
                            break;
                        }
                    }
                    if (pe > ps) {
                        const char *prev_ipa = (out_len > zwnj_word_out_start) ? (out + zwnj_word_out_start) : NULL;
                        prev_ek = fa_classify_stem_end(ps, (size_t)(pe - ps), prev_ipa, NULL);
                    }
                }
                int zsm = 0;
                const char *zsuf_ipa = fa_lookup_attached_clitic(rules, zseg_buf, prev_ek, prev_last_cp, &zsm);
                if (zsuf_ipa && zsm == 2) {
                    out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, zsuf_ipa, strlen(zsuf_ipa), 0, zsm);
                    p = seg_end;
                    zwnj_chain = 0;
                    continue;
                }
                if (zsuf_ipa && zsm == 0) {
                    int has_zwnj_after = ((unsigned char)seg_end[0] == 0xE2 &&
                                          (unsigned char)seg_end[1] == 0x80 &&
                                          (unsigned char)seg_end[2] == 0x8C);
                    const char *zcop = fa_rules_kv(rules, "sp.zwnj_copula");
                    if (!has_zwnj_after && zcop && *zcop && fa_space_list_contains(zcop, zseg_buf)) {
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, zsuf_ipa, strlen(zsuf_ipa), 0, 0);
                        p = seg_end;
                        zwnj_chain = 0;
                        continue;
                    }
                }
                /* پسوند اشتقاقی + واژه‌بستِ چسبیده پس از نیم‌فاصله (مثل پلی‌گونها، پلی‌گونهای، پلی‌گونش، پلی‌گونم) */
                if (!zsuf_ipa && zseg_letters >= 3) {
                    const char *best_base = NULL, *best_tail = NULL;
                    int best_bsm = 0, best_tsm = 0;
                    size_t best_blet = 0;
                    const char *scur = zseg_buf;
                    size_t blet = 0;
                    unsigned last_bcp = 0;
                    while (*scur) {
                        unsigned bcp = 0;
                        const char *snx = utf8_next(scur, &bcp);
                        if (snx == scur) break;
                        blet++;
                        last_bcp = bcp;
                        size_t blen = (size_t)(snx - zseg_buf);
                        if (blen < zseg_len && blet >= 2 && !(blet == 2 && first_zcp == 0x0627) &&
                            !(last_bcp == 0x0647 && (unsigned char)zseg_buf[blen] == 0xD8 && (unsigned char)zseg_buf[blen + 1] == 0xA7)) {
                            char bbuf[48];
                            memcpy(bbuf, zseg_buf, blen);
                            bbuf[blen] = '\0';
                            int bsm = 0;
                            const char *bipa = fa_lookup_attached_clitic(rules, bbuf, prev_ek, prev_last_cp, &bsm);
                            if (bipa && bsm == 2) {
                                FaStemEndKind bek = fa_classify_stem_end(bbuf, blen, bipa, NULL);
                                int tsm = 0;
                                const char *tipa = fa_lookup_attached_clitic(rules, zseg_buf + blen, bek, last_bcp, &tsm);
                                if (tipa && blet > best_blet) {
                                    best_base = bipa;
                                    best_tail = tipa;
                                    best_bsm  = bsm;
                                    best_tsm  = tsm;
                                    best_blet = blet;
                                }
                            }
                        }
                        scur = snx;
                    }
                    if (best_base && best_tail) {
                        out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, best_base, strlen(best_base),
                                                  (best_tsm != 0), (best_tsm == 0) ? best_bsm : 0);
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, best_tail, strlen(best_tail),
                                                  0, best_tsm);
                        p = seg_end;
                        zwnj_chain = 0;
                        continue;
                    }
                }
            }
        }

        if (!zwnj_chain && (p == pword || p[-1] == ' ')) {
            const char *w_end = p;
            while (*w_end) {
                unsigned wcp = 0;
                const char *nx = utf8_next(w_end, &wcp);
                if (fa_wf_is_letter(wcp)) w_end = nx;
                else break;
            }
            size_t seg_b = (size_t)(w_end - p);
            if (seg_b >= 8 && seg_b < 96 &&
                (unsigned char)w_end[-4] == 0xD8 && (unsigned char)w_end[-3] == 0xA8 &&
                (unsigned char)w_end[-2] == 0xD9 && (unsigned char)w_end[-1] == 0x87 &&
                (unsigned char)w_end[0] == 0xE2 && (unsigned char)w_end[1] == 0x80 && (unsigned char)w_end[2] == 0x8C) {
                const char *y_start = w_end + 3;
                const char *y_end = y_start;
                while (*y_end) {
                    unsigned ycp = 0;
                    const char *nx = utf8_next(y_end, &ycp);
                    if (fa_wf_is_letter(ycp)) y_end = nx;
                    else break;
                }
                size_t y_b = (size_t)(y_end - y_start);
                size_t x_b = seg_b - 4;
                if (y_b >= 4 && x_b >= 4) {
                    char xbuf[96], ybuf[96];
                    if (y_b < sizeof(ybuf)) {
                        memcpy(xbuf, p, x_b); xbuf[x_b] = '\0';
                        memcpy(ybuf, y_start, y_b); ybuf[y_b] = '\0';
                        int is_redup = (y_b >= x_b && memcmp(ybuf, xbuf, x_b) == 0);
                        int is_ru_sar = ((strcmp(xbuf, sp_ru) == 0 || strcmp(xbuf, sp_sar) == 0) &&
                                         !fa_clitic_is_nominal(rules, ybuf) &&
                                         !fa_space_list_contains(sp_block, ybuf));
                        int has_full_dic = 0;
                        size_t full_b = (size_t)(y_end - p);
                        if ((is_redup || is_ru_sar) && full_b < 128) {
                            char full_buf[128];
                            memcpy(full_buf, p, full_b);
                            full_buf[full_b] = '\0';
                            if (fa_dict_find(d, full_buf) != NULL) has_full_dic = 1;
                        }
                        if (!has_full_dic && (is_redup || is_ru_sar)) {
                            const char *x_val = fa_dict_find(d, xbuf);
                            if (x_val) {
                                zwnj_word_out_start = out_len;
                                zwnj_mi_prefix = 0;
                                fa_append_ipa_with_stress(&out, &out_len, &out_cap, x_val, fa_ipa_strip_ez(x_val, NULL), 1, 0);
                                fa_append_ipa_with_stress(&out, &out_len, &out_cap, "be", 2, 0, 0);
                                p = w_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        {
            unsigned first_cp_tv = 0;
            utf8_next(p, &first_cp_tv);
            if (fa_wf_is_letter(first_cp_tv) && (p == pword || p[-1] == ' ')) {
                const char *walk = p;
                char tv_cand[72];
                size_t tv_len = 0;
                int hit_e003 = 0;
                while (*walk && tv_len + 4 < sizeof(tv_cand)) {
                    if ((unsigned char)walk[0] == 0xEE && (unsigned char)walk[1] == 0x80 && (unsigned char)walk[2] == 0x83) {
                        hit_e003 = 1;
                        walk += 3;
                        break;
                    }
                    unsigned wcp = 0;
                    const char *nx = utf8_next(walk, &wcp);
                    if (fa_wf_is_letter(wcp)) {
                        size_t cl = (size_t)(nx - walk);
                        memcpy(tv_cand + tv_len, walk, cl);
                        tv_len += cl;
                        walk = nx;
                    } else if (fa_is_diacritic_cp(wcp)) {
                        walk = nx;
                    } else {
                        break;
                    }
                }
                if (hit_e003 && tv_len >= 4) {
                    tv_cand[tv_len]     = '\xD8';
                    tv_cand[tv_len + 1] = '\xA7';
                    tv_cand[tv_len + 2] = '\0';
                    const char *tv_val = fa_dict_find(d, tv_cand);
                    if (tv_val) {
                        size_t tv_vlen = fa_ipa_strip_ez(tv_val, NULL);
                        if (tv_vlen >= 2 && tv_val[tv_vlen - 2] == 'a' && tv_val[tv_vlen - 1] == 'n') {
                            fa_append_ipa_with_stress(&out, &out_len, &out_cap, tv_val, tv_vlen, 0, 0);
                            p = walk;
                            zwnj_chain = 0;
                            continue;
                        }
                    }
                }
            }
        }

        const char *matched_val = NULL;
        int max_match_bytes = 0;
        uint32_t matched_ez_mask = 0u;

        uint32_t r_lo = 0, r_hi = 0;
        fa_dict_initial_range(d, p, &r_lo, &r_hi);

        if (r_lo < r_hi) {
            const char *cur = p;
            char sub[128];
            int sub_bytes = 0;
            int sub_has_space = 0;
            int sub_has_vowel_diac = 0;
            int cur_word_idx = 0;
            uint32_t cur_ez_mask = 0u;
            for (int char_count = 0; char_count < 24 && *cur && r_lo < r_hi; ) {
                unsigned cur_cp = 0;
                const char *next_cur = utf8_next(cur, &cur_cp);
                int clen = (int)(next_cur - cur);
                if (cur_cp == 0xE005 || cur_cp == 0xE009) break;
                if (cur_cp == 0xE004) {
                    if (sub_bytes > 0 && *next_cur == ' ') {
                        if (cur_word_idx < 32) cur_ez_mask |= (1u << cur_word_idx);
                        cur = next_cur;
                        continue;
                    }
                    break;
                }
                if (cur_cp == ' ' && in_latin_word) break;
                if (fa_is_diacritic_cp(cur_cp)) {
                    if (cur_cp == 0x064E || cur_cp == 0x064F || cur_cp == 0x0650) sub_has_vowel_diac = 1;
                    cur = next_cur;
                    if (matched_val && max_match_bytes == (int)(cur - clen - p)) {
                        max_match_bytes = (int)(cur - p);
                    }
                    continue;
                }
                if (cur_cp == ' ') { sub_has_space = 1; cur_word_idx++; }
                if (sub_bytes + clen >= 128) break;
                memcpy(sub + sub_bytes, cur, (size_t)clen);
                sub_bytes += clen;
                sub[sub_bytes] = '\0';
                cur = next_cur;
                char_count++;

                while (*cur) {
                    unsigned dcp = 0;
                    const char *dnext = utf8_next(cur, &dcp);
                    if (fa_is_diacritic_cp(dcp)) {
                        if (dcp == 0x064E || dcp == 0x064F || dcp == 0x0650) sub_has_vowel_diac = 1;
                        cur = dnext;
                    } else break;
                }

                uint32_t lo = r_lo, hi = r_hi;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (strcmp(fa_dict_key(d, mid), sub) < 0) lo = mid + 1;
                    else hi = mid;
                }
                r_lo = lo;
                if (r_lo >= r_hi) break;

                const char *mk = fa_dict_key(d, r_lo);
                if (strncmp(mk, sub, (size_t)sub_bytes) != 0) break;

                if (mk[sub_bytes] == '\0' && !(sub_has_space && sub_has_vowel_diac)) {
                    int mw_boundary_ok = 1;
                    if (sub_has_space && *cur) {
                        unsigned after_mw_cp = 0;
                        utf8_next(cur, &after_mw_cp);
                        if (fa_wf_is_letter(after_mw_cp)) mw_boundary_ok = 0;
                    }
                    if (mw_boundary_ok) {
                        matched_val = fa_dict_val(d, r_lo);
                        max_match_bytes = (int)(cur - p);
                        matched_ez_mask = sub_has_space ? cur_ez_mask : 0u;
                    }
                }

                uint32_t ulo = r_lo, uhi = r_hi;
                while (ulo < uhi) {
                    uint32_t mid = ulo + ((uhi - ulo) >> 1);
                    if (strncmp(fa_dict_key(d, mid), sub, (size_t)sub_bytes) == 0) ulo = mid + 1;
                    else uhi = mid;
                }
                r_hi = ulo;
            }
        }

        /* جستجوی پشتیبان بدون همزه/تاء مربوطه (فقط در صورت وجود ء/أ/إ/ؤ/ة در ۲۴ نویسهٔ پیش‌رو؛ اولویت همیشه با تطبیق دقیقِ هم‌طول است) */
        {
            const char *chk = p;
            int has_hmz = 0;
            for (int ci = 0; ci < 24 && *chk; ci++) {
                unsigned ccp = 0;
                const char *cnx = utf8_next(chk, &ccp);
                if (ccp == 0xE005 || ccp == 0xE009 || (ccp == ' ' && in_latin_word)) break;
                if (ccp == 0x0621 || ccp == 0x0623 || ccp == 0x0624 || ccp == 0x0625 || ccp == 0x0629) {
                    has_hmz = 1;
                    break;
                }
                chk = cnx;
            }
            if (has_hmz) {
                char fb_sub[128];
                int fb_bytes = 0;
                int fb_has_space = 0;
                int fb_has_vowel_diac = 0;
                const char *fcur = p;
                uint32_t fr_lo = 0, fr_hi = d->n_word;
                int first_range_done = 0;
                const char *fb_matched_val = NULL;
                int fb_max_bytes = 0;

                for (int char_count = 0; char_count < 24 && *fcur && fr_lo < fr_hi; ) {
                    unsigned cur_cp = 0;
                    const char *next_cur = utf8_next(fcur, &cur_cp);
                    int clen = (int)(next_cur - fcur);
                    if (cur_cp == 0xE005 || cur_cp == 0xE009) break;
                    if (cur_cp == ' ' && in_latin_word) break;
                    if (fa_is_diacritic_cp(cur_cp)) {
                        if (cur_cp == 0x064E || cur_cp == 0x064F || cur_cp == 0x0650) fb_has_vowel_diac = 1;
                        fcur = next_cur;
                        if (fb_matched_val && fb_max_bytes == (int)(fcur - clen - p)) {
                            fb_max_bytes = (int)(fcur - p);
                        }
                        continue;
                    }
                    if (cur_cp == 0x0621) {
                        fcur = next_cur;
                        if (fb_matched_val && fb_max_bytes == (int)(fcur - clen - p)) {
                            fb_max_bytes = (int)(fcur - p);
                        }
                        char_count++;
                        continue;
                    }
                    if (cur_cp == ' ') fb_has_space = 1;
                    const char *emit = fcur;
                    int emit_len = clen;
                    if (cur_cp == 0x0623 || cur_cp == 0x0625) { emit = "\xD8\xA7"; emit_len = 2; }
                    else if (cur_cp == 0x0624) { emit = "\xD9\x88"; emit_len = 2; }
                    else if (cur_cp == 0x0629) { emit = "\xD9\x87"; emit_len = 2; }
                    if (fb_bytes + emit_len >= 128) break;
                    memcpy(fb_sub + fb_bytes, emit, (size_t)emit_len);
                    fb_bytes += emit_len;
                    fb_sub[fb_bytes] = '\0';
                    fcur = next_cur;
                    char_count++;

                    while (*fcur) {
                        unsigned dcp = 0;
                        const char *dnext = utf8_next(fcur, &dcp);
                        if (fa_is_diacritic_cp(dcp)) {
                            if (dcp == 0x064E || dcp == 0x064F || dcp == 0x0650) fb_has_vowel_diac = 1;
                            fcur = dnext;
                        } else if (dcp == 0x0621) {
                            fcur = dnext;
                        } else break;
                    }

                    if (!first_range_done) {
                        fa_dict_initial_range(d, fb_sub, &fr_lo, &fr_hi);
                        first_range_done = 1;
                        if (fr_lo >= fr_hi) break;
                    }

                    uint32_t lo = fr_lo, hi = fr_hi;
                    while (lo < hi) {
                        uint32_t mid = lo + ((hi - lo) >> 1);
                        if (strcmp(fa_dict_key(d, mid), fb_sub) < 0) lo = mid + 1;
                        else hi = mid;
                    }
                    fr_lo = lo;
                    if (fr_lo >= fr_hi) break;

                    const char *mk = fa_dict_key(d, fr_lo);
                    if (strncmp(mk, fb_sub, (size_t)fb_bytes) != 0) break;

                    if (mk[fb_bytes] == '\0' && !(fb_has_space && fb_has_vowel_diac)) {
                        int mw_boundary_ok = 1;
                        if (fb_has_space && *fcur) {
                            unsigned after_mw_cp = 0;
                            utf8_next(fcur, &after_mw_cp);
                            if (fa_wf_is_letter(after_mw_cp)) mw_boundary_ok = 0;
                        }
                        if (mw_boundary_ok) {
                            fb_matched_val = fa_dict_val(d, fr_lo);
                            fb_max_bytes = (int)(fcur - p);
                        }
                    }

                    uint32_t ulo = fr_lo, uhi = fr_hi;
                    while (ulo < uhi) {
                        uint32_t mid = ulo + ((uhi - ulo) >> 1);
                        if (strncmp(fa_dict_key(d, mid), fb_sub, (size_t)fb_bytes) == 0) ulo = mid + 1;
                        else uhi = mid;
                    }
                    fr_hi = ulo;
                }

                if (fb_matched_val && fb_max_bytes > max_match_bytes) {
                    matched_val = fb_matched_val;
                    max_match_bytes = fb_max_bytes;
                    matched_ez_mask = 0u;
                }
            }
        }

        /* تطبیق ریشه‌ای پیشوند فعلی «می‌/نمی‌» (با نیم‌فاصله یا فاصله) با صورت چسبیده در دیکشنری */
        if (matched_val && !zwnj_chain && !in_latin_word && (p == pword || p[-1] == ' ')) {
            int is_mi_pre   = (mi_len > 0 && (size_t)max_match_bytes == mi_len && memcmp(p, sp_mi, mi_len) == 0);
            int is_nemi_pre = (!is_mi_pre && nemi_len > 0 && (size_t)max_match_bytes == nemi_len && memcmp(p, sp_nemi, nemi_len) == 0);
            int mi_sep = 0;
            if (is_mi_pre || is_nemi_pre) {
                if ((unsigned char)p[max_match_bytes] == 0xE2 &&
                    (unsigned char)p[max_match_bytes + 1] == 0x80 &&
                    (unsigned char)p[max_match_bytes + 2] == 0x8C) {
                    mi_sep = 3;
                } else if (p[max_match_bytes] == ' ') {
                    mi_sep = 1;
                }
            }
            if (mi_sep > 0) {
                const char *stem_p = p + max_match_bytes + mi_sep;
                const char *stem_e = stem_p;
                char att_buf[128];
                size_t att_len = (size_t)max_match_bytes;
                if (att_len < sizeof(att_buf)) {
                    memcpy(att_buf, p, att_len);
                    size_t stem_let = 0;
                    while (*stem_e) {
                        unsigned scp = 0;
                        const char *snx = utf8_next(stem_e, &scp);
                        if (fa_wf_is_letter(scp)) {
                            size_t cl = (size_t)(snx - stem_e);
                            if (att_len + cl < sizeof(att_buf)) {
                                memcpy(att_buf + att_len, stem_e, cl);
                                att_len += cl;
                                stem_let++;
                            } else {
                                stem_let = 0;
                                break;
                            }
                            stem_e = snx;
                        } else if (fa_is_diacritic_cp(scp)) {
                            stem_e = snx;
                        } else {
                            break;
                        }
                    }
                    att_buf[att_len] = '\0';
                    if (stem_let >= 2) {
                        const char *att_val = fa_dict_find(d, att_buf);
                        if (att_val && (mi_sep == 3 || (fa_dict_pos(d, att_buf) & FA_POS_VERB) != 0u)) {
                            /* محافظ ضدتله: فقط اگر تلفظِ صورت چسبیده الگوی پیشوند فعلی mi/nemi داشته باشد (نه میدان/میمون/میگو) */
                            int ok_prefix_ipa = 0;
                            if (is_nemi_pre) {
                                ok_prefix_ipa = (att_val[0] == 'n');
                            } else if (att_val[0] == 'm') {
                                if (att_val[1] == 'i') ok_prefix_ipa = 1;
                                else if ((unsigned char)att_val[1] == 0xCB &&
                                         ((unsigned char)att_val[2] == 0x88 || (unsigned char)att_val[2] == 0x8C) &&
                                         att_val[3] == 'i') ok_prefix_ipa = 1;
                            }
                            if (ok_prefix_ipa) {
                                matched_val = att_val;
                                max_match_bytes = (int)(stem_e - p);
                            }
                        }
                    }
                }
            }
        }

        /* جلوگیری از شکستنِ پیشوندیِ کلمات «الـ...» و «...الله / ...اللهی» وقتی کل کلمه در دیکشنری نیست
         * تا مستقیماً به قاعدهٔ عامِ fa_try_compound_split (با ادغام شمسی و ضمهٔ -ollˈɑh) بروند */
        if (matched_val && !in_latin_word && !zwnj_chain && max_match_bytes > 0 && p[max_match_bytes]) {
            unsigned after_m_cp = 0;
            utf8_next(p + max_match_bytes, &after_m_cp);
            if (fa_wf_is_letter(after_m_cp)) {
                const char *we = p + max_match_bytes;
                while (*we) {
                    unsigned wcp = 0;
                    const char *wnx = utf8_next(we, &wcp);
                    if (fa_wf_is_letter(wcp) || fa_is_diacritic_cp(wcp) || wcp == 0x200C) we = wnx;
                    else break;
                }
                size_t full_wb = (size_t)(we - p);
                const char *ar_al_s  = fa_rules_kv(rules, "sp.ar_al");
                const char *allah_s  = fa_rules_kv(rules, "sp.allah");
                const char *allahi_s = fa_rules_kv(rules, "sp.allahi");
                size_t ar_al_l  = ar_al_s  ? strlen(ar_al_s)  : 0u;
                size_t allah_l  = allah_s  ? strlen(allah_s)  : 0u;
                size_t allahi_l = allahi_s ? strlen(allahi_s) : 0u;
                int starts_al = 0;
                if (ar_al_l > 0 && full_wb >= ar_al_l + 4 && full_wb < 100 &&
                    memcmp(p, ar_al_s, ar_al_l) == 0 &&
                    max_match_bytes <= (int)(ar_al_l + 2u)) {
                    char al_stem[96];
                    size_t slen = full_wb - ar_al_l;
                    memcpy(al_stem, p + ar_al_l, slen);
                    al_stem[slen] = '\0';
                    if (fa_count_utf8_letters(al_stem, slen) >= 2 && fa_dict_find(d, al_stem) != NULL) {
                        starts_al = 1;
                    }
                }
                int ends_allah = (allah_l > 0 && full_wb > allah_l &&
                    memcmp(we - allah_l, allah_s, allah_l) == 0);
                int ends_allahi = (allahi_l > 0 && full_wb > allahi_l &&
                    memcmp(we - allahi_l, allahi_s, allahi_l) == 0);
                /* جلوگیری از ربودن پیشوندی واژه‌های تنوین‌دار بدون اعراب (مثل شدیدا=ʃadˈidan در شدیدالحن، عملا در عملاق) */
                int ends_alef_tanvin = 0;
                if (after_m_cp != 0x062A && max_match_bytes >= 6 &&
                    (unsigned char)p[max_match_bytes - 2] == 0xD8 &&
                    (unsigned char)p[max_match_bytes - 1] == 0xA7) {
                    size_t mv_len = fa_ipa_strip_ez(matched_val, NULL);
                    if (mv_len >= 2 && matched_val[mv_len - 2] == 'a' && matched_val[mv_len - 1] == 'n') {
                        ends_alef_tanvin = 1;
                    }
                }
                if (starts_al || ends_allah || ends_allahi || ends_alef_tanvin) {
                    matched_val = NULL;
                    max_match_bytes = 0;
                }
            }
        }

        if (matched_val && max_match_bytes <= 4 &&
            fa_count_utf8_letters(p, (size_t)max_match_bytes) == 1) {
            int prev_is_let = 0, next_is_let = 0;
            if (p > pword && !zwnj_chain) {
                unsigned pcp = 0;
                const char *bk = p - 1;
                while (bk > pword && (((unsigned char)*bk & 0xC0) == 0x80)) bk--;
                utf8_next(bk, &pcp);
                prev_is_let = fa_wf_is_letter(pcp);
            }
            if (p[max_match_bytes]) {
                unsigned ncp = 0;
                utf8_next(p + max_match_bytes, &ncp);
                next_is_let = fa_wf_is_letter(ncp);
            }
            if (prev_is_let || next_is_let) {
                matched_val = NULL;
                max_match_bytes = 0;
            }
        }

        if (matched_val) {
            int at_word_start = (p == pword) || zwnj_chain;
            if (!at_word_start) {
                unsigned prev_cp = 0;
                const char *back = p - 1;
                while (back > pword && (((unsigned char)*back & 0xC0) == 0x80)) back--;
                utf8_next(back, &prev_cp);
                at_word_start = !fa_wf_is_letter(prev_cp);
            }

            if (!zwnj_chain) {
                zwnj_word_out_start = out_len;
                zwnj_mi_prefix = 0;
            }

            const char *clitic_ipa = NULL;
            int clitic_stress_mode = 0;
            int is_split_prefix = 0;
            char tail_buf[48];
            tail_buf[0] = '\0';
            const char *word_end_p = p + max_match_bytes;

            if (at_word_start && max_match_bytes > 0 && *word_end_p) {
                const char *clitic_start = word_end_p;
                int had_zwnj = 0;
                if ((unsigned char)clitic_start[0] == 0xE2 &&
                    (unsigned char)clitic_start[1] == 0x80 &&
                    (unsigned char)clitic_start[2] == 0x8C) {
                    clitic_start += 3;
                    had_zwnj = 1;
                }
                unsigned next_cp = 0;
                utf8_next(clitic_start, &next_cp);
                int is_mi_zwnj = (had_zwnj &&
                    ((mi_len > 0 && (size_t)max_match_bytes == mi_len && memcmp(p, sp_mi, mi_len) == 0) ||
                     (nemi_len > 0 && (size_t)max_match_bytes == nemi_len && memcmp(p, sp_nemi, nemi_len) == 0)));
                if (fa_wf_is_letter(next_cp) && !is_mi_zwnj) {
                    size_t stem_letters = 0;
                    FaStemEndKind ek = fa_classify_stem_end(p, (size_t)max_match_bytes, matched_val, &stem_letters);
                    if (stem_letters >= 2) {
                        const char *walk = clitic_start;
                        size_t tail_clean_len = 0;
                        while (*walk) {
                            unsigned wcp = 0;
                            const char *after = utf8_next(walk, &wcp);
                            if (fa_wf_is_letter(wcp)) {
                                size_t cl = (size_t)(after - walk);
                                if (tail_clean_len + cl < sizeof(tail_buf)) {
                                    memcpy(tail_buf + tail_clean_len, walk, cl);
                                    tail_clean_len += cl;
                                }
                                walk = after;
                            } else if (fa_is_diacritic_cp(wcp)) {
                                walk = after;
                            } else {
                                break;
                            }
                        }
                        tail_buf[tail_clean_len] = '\0';
                        if (tail_clean_len > 0 && tail_clean_len < sizeof(tail_buf)) {
                            size_t tail_letters = fa_count_utf8_letters(tail_buf, tail_clean_len);
                            int tail_is_ye = (tail_letters == 1 && tail_clean_len == 2 &&
                                (unsigned char)tail_buf[0] == 0xDB && (unsigned char)tail_buf[1] == 0x8C);
                            int tail_is_poss = (tail_letters == 1 && tail_clean_len == 2 &&
                                (((unsigned char)tail_buf[0] == 0xD8 && (unsigned char)tail_buf[1] == 0xB4) ||
                                 ((unsigned char)tail_buf[0] == 0xD9 && (unsigned char)tail_buf[1] == 0x85) ||
                                 ((unsigned char)tail_buf[0] == 0xD8 && (unsigned char)tail_buf[1] == 0xAA)));
                            if (had_zwnj || tail_letters >= 2 || stem_letters >= 3 ||
                                (stem_letters == 2 && (tail_is_ye || tail_is_poss))) {
                                unsigned last_stem_cp = 0;
                                const char *sb = p + max_match_bytes;
                                while (sb > p) {
                                    const char *prev_b = sb - 1;
                                    while (prev_b > p && (((unsigned char)*prev_b & 0xC0) == 0x80)) prev_b--;
                                    unsigned scp = 0;
                                    utf8_next(prev_b, &scp);
                                    if (!fa_is_diacritic_cp(scp)) { last_stem_cp = scp; break; }
                                    sb = prev_b;
                                }

                                int inf_d_fixed = 0;
                                if (!had_zwnj && tail_clean_len == 2 &&
                                    (unsigned char)tail_buf[0] == 0xD8 && (unsigned char)tail_buf[1] == 0xAF &&
                                    max_match_bytes >= 6 &&
                                    (unsigned char)p[max_match_bytes - 2] == 0xD9 &&
                                    (unsigned char)p[max_match_bytes - 1] == 0x86 &&
                                    (unsigned char)p[max_match_bytes - 4] == 0xD8 &&
                                    ((unsigned char)p[max_match_bytes - 3] == 0xAA ||
                                     (unsigned char)p[max_match_bytes - 3] == 0xAF)) {
                                    char past_stem[128];
                                    size_t ps_len = (size_t)(max_match_bytes - 2);
                                    if (ps_len < sizeof(past_stem)) {
                                        memcpy(past_stem, p, ps_len);
                                        past_stem[ps_len] = '\0';
                                        const char *ps_val = fa_dict_find(d, past_stem);
                                        if (ps_val) {
                                            matched_val = ps_val;
                                            max_match_bytes = (int)ps_len;
                                            strncpy(tail_buf, sp_inf, sizeof(tail_buf) - 1);
                                            tail_buf[sizeof(tail_buf) - 1] = '\0';
                                            clitic_ipa = "and";
                                            word_end_p = walk;
                                            inf_d_fixed = 1;
                                        }
                                    }
                                }
                                if (!inf_d_fixed && !had_zwnj && tail_clean_len == 2 &&
                                    (unsigned char)tail_buf[0] == 0xD8 && (unsigned char)tail_buf[1] == 0xAA &&
                                    max_match_bytes >= 6 &&
                                    (unsigned char)p[max_match_bytes - 2] == 0xD8 &&
                                    (unsigned char)p[max_match_bytes - 1] == 0xA7) {
                                    size_t mv_len = strlen(matched_val);
                                    if (mv_len >= 2 && matched_val[mv_len - 2] == 'a' && matched_val[mv_len - 1] == 'n') {
                                        char base_stem[128];
                                        size_t bs_len = (size_t)(max_match_bytes - 2);
                                        if (bs_len < sizeof(base_stem)) {
                                            memcpy(base_stem, p, bs_len);
                                            base_stem[bs_len] = '\0';
                                            const char *bs_val = fa_dict_find(d, base_stem);
                                            if (bs_val) {
                                                matched_val = bs_val;
                                                max_match_bytes = (int)bs_len;
                                                strncpy(tail_buf, sp_tanv, sizeof(tail_buf) - 1);
                                                tail_buf[sizeof(tail_buf) - 1] = '\0';
                                                clitic_ipa = "\xC9\x91t";
                                                clitic_stress_mode = 2;
                                                word_end_p = walk;
                                                inf_d_fixed = 1;
                                            }
                                        }
                                    }
                                }
                                if (!inf_d_fixed && !had_zwnj && tail_clean_len >= 2 &&
                                    (unsigned char)tail_buf[0] == 0xD8 && (unsigned char)tail_buf[1] == 0xA7 &&
                                    max_match_bytes >= 6 &&
                                    (unsigned char)p[max_match_bytes - 2] == 0xD9 &&
                                    (unsigned char)p[max_match_bytes - 1] == 0x87 &&
                                    tail_clean_len + 2 < sizeof(tail_buf)) {
                                    char base_stem[128];
                                    size_t bs_len = (size_t)(max_match_bytes - 2);
                                    if (bs_len < sizeof(base_stem) && fa_count_utf8_letters(p, bs_len) >= 2) {
                                        memcpy(base_stem, p, bs_len);
                                        base_stem[bs_len] = '\0';
                                        const char *bs_val = fa_dict_find(d, base_stem);
                                        if (bs_val) {
                                            char ha_tail[52];
                                            ha_tail[0] = '\xD9';
                                            ha_tail[1] = '\x87';
                                            memcpy(ha_tail + 2, tail_buf, tail_clean_len + 1);
                                            size_t bs_letters = 0;
                                            FaStemEndKind bs_ek = fa_classify_stem_end(p, bs_len, bs_val, &bs_letters);
                                            unsigned bs_last_cp = 0;
                                            const char *bsb = p + bs_len - 1;
                                            while (bsb > p && (((unsigned char)*bsb & 0xC0) == 0x80)) bsb--;
                                            utf8_next(bsb, &bs_last_cp);
                                            int ha_sm = 0;
                                            const char *ha_ipa = fa_lookup_attached_clitic(rules, ha_tail, bs_ek, bs_last_cp, &ha_sm);
                                            if (ha_ipa) {
                                                matched_val = bs_val;
                                                max_match_bytes = (int)bs_len;
                                                strcpy(tail_buf, ha_tail);
                                                clitic_ipa = ha_ipa;
                                                clitic_stress_mode = ha_sm;
                                                word_end_p = walk;
                                                inf_d_fixed = 1;
                                            }
                                        }
                                    }
                                }
                                if (!inf_d_fixed) {
                                    clitic_ipa = fa_lookup_attached_clitic(rules, tail_buf, ek, last_stem_cp, &clitic_stress_mode);
                                    if (!clitic_ipa && at_word_start && *word_end_p) {
                                        unsigned rem_cp = 0;
                                        utf8_next(word_end_p, &rem_cp);
                                        if (fa_wf_is_letter(rem_cp)) {
                                            const char *full_end = word_end_p;
                                            while (*full_end) {
                                                unsigned c2 = 0;
                                                const char *nxt = utf8_next(full_end, &c2);
                                                if (!fa_wf_is_letter(c2)) break;
                                                full_end = nxt;
                                            }
                                            size_t full_bytes = (size_t)(full_end - p);
                                            if (full_bytes > 4 && full_bytes < 128 &&
                                                (unsigned char)p[0] == 0xD9 && (unsigned char)p[1] == 0xBE &&
                                                (unsigned char)p[2] == 0xD8 && (unsigned char)p[3] == 0xB1) {
                                                size_t por_rem_bytes = full_bytes - 4;
                                                if (fa_count_utf8_letters(p + 4, por_rem_bytes) >= 3) {
                                                    char prbuf[128];
                                                    memcpy(prbuf, p + 4, por_rem_bytes);
                                                    prbuf[por_rem_bytes] = '\0';
                                                    const char *pr_val = fa_dict_find(d, prbuf);
                                                    if (pr_val) {
                                                        if (zwnj_chain && !zwnj_mi_prefix) {
                                                            out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                                                        }
                                                        int strip_pr = (zwnj_chain && zwnj_mi_prefix);
                                                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, "por", 3, 0, 0);
                                                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, pr_val, fa_ipa_strip_ez(pr_val, NULL), strip_pr, 0);
                                                        p = full_end;
                                                        zwnj_chain = 0;
                                                        continue;
                                                    }
                                                }
                                            }
                                            int pref_n = (int)fa_count_utf8_letters(p, (size_t)max_match_bytes);
                                            int rem_n  = (int)fa_count_utf8_letters(word_end_p, (size_t)(full_end - word_end_p));
                                            int allow_split = 0;
                                            /* جلوگیری از شکستن واو معدوله «خوا» به «خ + وا» (بخوای، مخواه) */
                                            int breaks_khva = (max_match_bytes >= 2 &&
                                                (unsigned char)p[max_match_bytes - 2] == 0xD8 &&
                                                (unsigned char)p[max_match_bytes - 1] == 0xAE &&
                                                (size_t)(full_end - word_end_p) >= 4 &&
                                                (unsigned char)word_end_p[0] == 0xD9 &&
                                                (unsigned char)word_end_p[1] == 0x88 &&
                                                (unsigned char)word_end_p[2] == 0xD8 &&
                                                ((unsigned char)word_end_p[3] == 0xA7 || (unsigned char)word_end_p[3] == 0xA2));
                                            if (!breaks_khva && pref_n >= 2 && rem_n >= 2 && (pref_n >= 3 || rem_n >= 3)) {
                                                size_t rbytes = (size_t)(full_end - word_end_p);
                                                if (rbytes < 128) {
                                                    char rbuf[128];
                                                    memcpy(rbuf, word_end_p, rbytes);
                                                    rbuf[rbytes] = '\0';
                                                    int rhs_is_ar_al = (ar_al_len > 0 && rbytes >= ar_al_len + 4u &&
                                                                        memcmp(rbuf, sp_ar_al, ar_al_len) == 0);
                                                    if (!rhs_is_ar_al && fa_dict_find(d, rbuf) != NULL &&
                                                        fa_rhs_split_allowed(d, rbuf, rbytes, (size_t)rem_n)) {
                                                        allow_split = 1;
                                                    }
                                                }
                                            }
                                            if (allow_split) is_split_prefix = 1;
                                            if (!allow_split) {
                                                size_t wbytes = (size_t)(full_end - p);
                                                char *wbuf = (char *)xmalloc(wbytes + 1);
                                                memcpy(wbuf, p, wbytes);
                                                wbuf[wbytes] = '\0';
                                                char *fb_ipa = in_latin_word ? NULL : fa_try_compound_split(d, rules, wbuf, wbytes);
                                                if (!fb_ipa) fb_ipa = fa_fallback_word_ipa(wbuf, 0);
                                                size_t flen = strlen(fb_ipa);
                                                int strip_fb = 0;
                                                if (zwnj_chain) {
                                                    if (zwnj_mi_prefix) strip_fb = 1;
                                                    else out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                                                }
                                                const char *fb_emit = fb_ipa;
                size_t fb_emit_len = flen;
                if (zwnj_chain && !in_latin_word && ar_al_len > 0 &&
                    wbytes >= ar_al_len + 4u &&
                    memcmp(wbuf, sp_ar_al, ar_al_len) == 0 &&
                    fb_emit_len >= 3u && (unsigned char)fb_emit[0] == 0xCA &&
                    (unsigned char)fb_emit[1] == 0x94 && fb_emit[2] == 'a') {
                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                    fb_emit += 3u;
                    fb_emit_len -= 3u;
                }
                fa_append_ipa_with_stress(&out, &out_len, &out_cap, fb_emit, fb_emit_len, strip_fb, 0);
                                                free(fb_ipa);
                                                free(wbuf);
                                                p = full_end;
                                                zwnj_chain = 0;
                                                continue;
                                            }
                                        }
                                    }
                                    if (clitic_ipa) word_end_p = walk;
                                }
                            } else if (!had_zwnj && stem_letters == 2 && tail_letters == 1) {
                                /* واژهٔ سه‌حرفیِ OOV که پسوند پیوستهٔ معتبر نیست (مثل شنا، آخه، بشه، لبه) -> هجاسازِ کامل به‌جای برش ۲+۱ */
                                size_t wbytes = (size_t)(walk - p);
                                char *wbuf = (char *)xmalloc(wbytes + 1);
                                memcpy(wbuf, p, wbytes);
                                wbuf[wbytes] = '\0';
                                char *fb_ipa = fa_fallback_word_ipa(wbuf, 0);
                                size_t flen = strlen(fb_ipa);
                                int strip_fb = 0;
                                if (zwnj_chain) {
                                    if (zwnj_mi_prefix) strip_fb = 1;
                                    else out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                                }
                                const char *fb_emit = fb_ipa;
                size_t fb_emit_len = flen;
                if (zwnj_chain && !in_latin_word && ar_al_len > 0 &&
                    wbytes >= ar_al_len + 4u &&
                    memcmp(wbuf, sp_ar_al, ar_al_len) == 0 &&
                    fb_emit_len >= 3u && (unsigned char)fb_emit[0] == 0xCA &&
                    (unsigned char)fb_emit[1] == 0x94 && fb_emit[2] == 'a') {
                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                    fb_emit += 3u;
                    fb_emit_len -= 3u;
                }
                fa_append_ipa_with_stress(&out, &out_len, &out_cap, fb_emit, fb_emit_len, strip_fb, 0);
                                free(fb_ipa);
                                free(wbuf);
                                p = walk;
                                zwnj_chain = 0;
                                continue;
                            }
                        }
                    }
                }
            }

            int strip_this_stress = 0;
            if (zwnj_chain) {
                if (zwnj_mi_prefix) strip_this_stress = 1;
                else out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
            }

            if (zwnj_chain && !in_latin_word && !clitic_ipa && max_match_bytes == 4 &&
                (unsigned char)p[0] == 0xD8 && (unsigned char)p[1] == 0xA7 &&
                (unsigned char)p[2] == 0xDB && (unsigned char)p[3] == 0x8C) {
                unsigned after_ei_cp = 0;
                if (*word_end_p) utf8_next(word_end_p, &after_ei_cp);
                if (!*word_end_p || !fa_wf_is_letter(after_ei_cp)) {
                    const char *ei_ipa = fa_lookup_attached_clitic(rules, "\xD8\xA7\xDB\x8C", FA_STEM_SILENT_H, 0x0647u, NULL);
                    if (ei_ipa) matched_val = ei_ipa;
                }
            }

            int dic_orig_has_ez = 0;
            const char *dic_orig_val = matched_val;
            size_t dic_orig_vlen = fa_ipa_strip_ez(dic_orig_val, &dic_orig_has_ez);

            if (at_word_start && !in_latin_word) {
                unsigned after_cp = 0;
                if (*word_end_p) utf8_next(word_end_p, &after_cp);
                int is_mi_zwnj_verb = (!clitic_ipa && mi_len > 0 &&
                    (size_t)max_match_bytes == mi_len && memcmp(p, sp_mi, mi_len) == 0 &&
                    after_cp == 0x200C);
                if (is_mi_zwnj_verb) {
                    matched_val = "m\xCB\x88i\xCB\x90";
                } else if (!*word_end_p || !fa_wf_is_letter(after_cp)) {
                    /* صفت مفعولی OOV (ریشهٔ ماضی + «ه» مثل خورده/خوانده/مانده/رانده/آورده): نباید توسط هموگراف التزامی ریشه (اگر/که) به مضارع برگردد */
                    int is_past_part_clitic = 0;
                    if (clitic_ipa &&
                        (unsigned char)tail_buf[0] == 0xD9 && (unsigned char)tail_buf[1] == 0x87 &&
                        tail_buf[2] == '\0' && max_match_bytes > 0 && max_match_bytes < 64) {
                        char stem_tmp[64];
                        memcpy(stem_tmp, p, (size_t)max_match_bytes);
                        stem_tmp[max_match_bytes] = '\0';
                        if ((fa_dict_pos(d, stem_tmp) & FA_POS_VERB) != 0u) {
                            is_past_part_clitic = 1;
                        }
                    }
                    if (!is_past_part_clitic) {
                        int is_nom = clitic_ipa ? fa_clitic_is_nominal(rules, tail_buf) : 0;
                        const char *h_ipa = fa_homograph_resolve_ctx(&homo_ctx, p, (size_t)max_match_bytes, is_nom);
                        if (h_ipa) matched_val = h_ipa;
                    }
                }
            }

            if (clitic_ipa) {
                size_t vlen = fa_ipa_strip_ez(matched_val, NULL);
                while (vlen > 0 && matched_val[vlen - 1] == ' ') vlen--;
                size_t clen = strlen(clitic_ipa);
                /* حذف کسرهٔ اضافهٔ چسبیده در پایان ریشه‌های مختوم به «ی» (مثل برای=barˈɑje + م=am -> barˈɑjam، بالای + ی -> bɑlɑjˈiː) */
                if (vlen >= 2 && matched_val[vlen - 2] == 'j' && matched_val[vlen - 1] == 'e' &&
                    max_match_bytes >= 2 &&
                    (unsigned char)p[max_match_bytes - 2] == 0xDB &&
                    (unsigned char)p[max_match_bytes - 1] == 0x8C &&
                    clen > 0 && (clitic_ipa[0] == 'a' || clitic_ipa[0] == 'e' || clitic_ipa[0] == 'i' ||
                                 clitic_ipa[0] == 'o' || clitic_ipa[0] == 'u')) {
                    vlen--;
                }
                int stress_mode = (!strip_this_stress) ? clitic_stress_mode : 0;
                fa_append_ipa_with_stress(&out, &out_len, &out_cap, matched_val, vlen,
                                          strip_this_stress || (stress_mode != 0), 0);
                fa_append_ipa_with_stress(&out, &out_len, &out_cap, clitic_ipa, clen,
                                          0, stress_mode);
                p = word_end_p;
            } else {
                int has_dic_ez = 0;
                size_t vlen = fa_ipa_strip_ez(matched_val, &has_dic_ez);
                if (!has_dic_ez && dic_orig_has_ez && vlen == dic_orig_vlen &&
                    memcmp(matched_val, dic_orig_val, vlen) == 0) {
                    has_dic_ez = 1;
                }
                int is_mi = (!zwnj_chain) && (
                    (mi_len > 0 && (size_t)max_match_bytes == mi_len && memcmp(p, sp_mi, mi_len) == 0) ||
                    (nemi_len > 0 && (size_t)max_match_bytes == nemi_len && memcmp(p, sp_nemi, nemi_len) == 0)
                );
                if (is_mi &&
                    (unsigned char)p[max_match_bytes] == 0xE2 &&
                    (unsigned char)p[max_match_bytes + 1] == 0x80 &&
                    (unsigned char)p[max_match_bytes + 2] == 0x8C) {
                    zwnj_mi_prefix = 1;
                }
                /* در ترکیب نیم‌فاصله‌دار با «الـ» میانی (جلال‌الدین، کمال‌الدین، نجم‌الدین، بین‌النهرین)،
                 * «ʔa» آغازین به ضمهٔ میانی «o» تبدیل می‌شود (dʒalɑloddˈiːn نه dʒalɑlʔaddˈiːn) */
                const char *emit_val = matched_val;
                size_t emit_len = vlen;
                if (zwnj_chain && !in_latin_word && ar_al_len > 0 &&
                    (size_t)max_match_bytes >= ar_al_len + 4u &&
                    memcmp(p, sp_ar_al, ar_al_len) == 0) {
                    if (emit_len >= 3u && (unsigned char)emit_val[0] == 0xCA &&
                        (unsigned char)emit_val[1] == 0x94 && emit_val[2] == 'a') {
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                        emit_val += 3u;
                        emit_len -= 3u;
                    } else if (emit_len >= 3u && (unsigned char)emit_val[0] == 0xCB &&
                               (unsigned char)emit_val[1] == 0x88 && emit_val[2] == 'a') {
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                        emit_val += 3u;
                        emit_len -= 3u;
                    } else if (emit_len >= 1u && emit_val[0] == 'a') {
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                        emit_val += 1u;
                        emit_len -= 1u;
                    }
                }
                if (matched_ez_mask != 0u) {
                    int widx = 0;
                    size_t seg_s = 0;
                    int st_flag = strip_this_stress || (is_split_prefix && !is_mi);
                    for (size_t k = 0; k <= emit_len; k++) {
                        if (k == emit_len || emit_val[k] == ' ') {
                            fa_append_ipa_with_stress(&out, &out_len, &out_cap, emit_val + seg_s, k - seg_s,
                                                      st_flag, 0);
                            if (k < emit_len) {
                                int next_ar_link_o = (k + 1 < emit_len && emit_val[k + 1] == 'o');
                                if (!next_ar_link_o && widx < 32 && (matched_ez_mask & (1u << widx))) {
                                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, FA_EZAFE_MARK, 3, 0, 0);
                                }
                                fa_append_ipa_with_stress(&out, &out_len, &out_cap, " ", 1, 0, 0);
                                widx++;
                                seg_s = k + 1;
                            }
                        }
                    }
                } else {
                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, emit_val, emit_len,
                                              strip_this_stress || (is_split_prefix && !is_mi), 0);
                }
                if (has_dic_ez && !in_latin_word) {
                    const char *after_m = p + max_match_bytes;
                    if (!is_split_prefix &&
                        fa_should_apply_dic_ezafe(d, rules, after_m, sp_mi, mi_len, sp_nemi, nemi_len)) {
                        fa_append_ipa_with_stress(&out, &out_len, &out_cap, FA_EZAFE_MARK, 3, 0, 0);
                    } else if (fa_is_known_prefix(rules, p, (size_t)max_match_bytes)) {
                        const char *nz = NULL;
                        if (is_split_prefix) {
                            nz = after_m;
                        } else if ((unsigned char)after_m[0] == 0xE2 &&
                                   (unsigned char)after_m[1] == 0x80 &&
                                   (unsigned char)after_m[2] == 0x8C) {
                            nz = after_m + 3;
                        }
                        if (nz && *nz) {
                            unsigned ncp = 0;
                            utf8_next(nz, &ncp);
                            int starts_ar_al = (ar_al_len > 0 && memcmp(nz, sp_ar_al, ar_al_len) == 0);
                            if (fa_wf_is_letter(ncp) && !starts_ar_al) {
                                fa_append_ipa_with_stress(&out, &out_len, &out_cap, "e", 1, 0, 0);
                            }
                        }
                    }
                }
                p += max_match_bytes;
            }
            zwnj_chain = 0;
        } else {
            const char *tmp_p = p;
            unsigned first_cp = 0;
            tmp_p = utf8_next(tmp_p, &first_cp);
            if (fa_wf_is_letter(first_cp)) {
                const char *end_p = p;
                const char *walk = p;
                while (*walk) {
                    unsigned wcp = 0;
                    const char *after = utf8_next(walk, &wcp);
                    if (fa_wf_is_letter(wcp) || fa_is_diacritic_cp(wcp) || wcp == 0x200C) {
                        end_p = after;
                        walk = after;
                    } else {
                        break;
                    }
                }
                size_t wbytes = (size_t)(end_p - p);
                char *wbuf = (char *)xmalloc(wbytes + 1);
                memcpy(wbuf, p, wbytes);
                wbuf[wbytes] = '\0';
                int is_alone = (p == pword || (!zwnj_chain && !fa_wf_is_letter((unsigned char)p[-1])));
                if (is_alone && p > pword && !zwnj_chain) {
                    unsigned pcp = 0;
                    const char *bk = p - 1;
                    while (bk > pword && (((unsigned char)*bk & 0xC0) == 0x80)) bk--;
                    utf8_next(bk, &pcp);
                    is_alone = !fa_wf_is_letter(pcp);
                }
                char *fb_ipa = in_latin_word ? NULL : fa_try_compound_split(d, rules, wbuf, wbytes);
                if (!fb_ipa) fb_ipa = fa_fallback_word_ipa(wbuf, is_alone && !in_latin_word);
                size_t flen = strlen(fb_ipa);
                int strip_fb = 0;
                if (zwnj_chain) {
                    if (zwnj_mi_prefix) strip_fb = 1;
                    else out_len = fa_strip_primary_stress_range(out, zwnj_word_out_start, out_len);
                } else {
                    zwnj_word_out_start = out_len;
                    zwnj_mi_prefix = 0;
                }
                const char *fb_emit = fb_ipa;
                size_t fb_emit_len = flen;
                if (zwnj_chain && !in_latin_word && ar_al_len > 0 &&
                    wbytes >= ar_al_len + 4u &&
                    memcmp(wbuf, sp_ar_al, ar_al_len) == 0 &&
                    fb_emit_len >= 3u && (unsigned char)fb_emit[0] == 0xCA &&
                    (unsigned char)fb_emit[1] == 0x94 && fb_emit[2] == 'a') {
                    fa_append_ipa_with_stress(&out, &out_len, &out_cap, "o", 1, 0, 0);
                    fb_emit += 3u;
                    fb_emit_len -= 3u;
                }
                fa_append_ipa_with_stress(&out, &out_len, &out_cap, fb_emit, fb_emit_len, strip_fb, 0);
                free(fb_ipa);
                free(wbuf);
                p = end_p;
                zwnj_chain = 0;
            } else {
                zwnj_chain = 0;
                zwnj_mi_prefix = 0;
                in_latin_word = 0;
                int clen = utf8_char_len((unsigned char)*p);
                if (out_len + (size_t)clen + 1 > out_cap) {
                    out_cap = (out_len + (size_t)clen + 1) * 2;
                    out = (char *)realloc(out, out_cap);
                    if (!out) { fprintf(stderr, "fatal: realloc failed\n"); exit(1); }
                }
                memcpy(out + out_len, p, (size_t)clen);
                out_len += (size_t)clen;
                out[out_len] = '\0';
                p += clen;
            }
        }
    }
    /* تضمین حداکثر یک تکیهٔ اصلی (ˈ) در هر توکن IPA */
    {
        size_t r = 0, w = 0;
        while (r < out_len) {
            unsigned char ch = (unsigned char)out[r];
            if (ch == ' ' || ch == '.' || ch == ',' || ch == ';' || ch == ':' || ch == '!' || ch == '?') {
                out[w++] = out[r++];
                continue;
            }
            size_t tstart = r;
            size_t scount = 0, first_s = (size_t)-1, last_s = (size_t)-1;
            while (r < out_len) {
                unsigned char tc = (unsigned char)out[r];
                if (tc == ' ' || tc == '.' || tc == ',' || tc == ';' || tc == ':' || tc == '!' || tc == '?') break;
                if (r + 1 < out_len && tc == 0xCB && (unsigned char)out[r + 1] == 0x88) {
                    if (first_s == (size_t)-1) first_s = r;
                    last_s = r;
                    scount++;
                    r += 2;
                    continue;
                }
                r++;
            }
            size_t tend = r;
            if (scount <= 1) {
                if (w != tstart) memmove(out + w, out + tstart, tend - tstart);
                w += tend - tstart;
            } else {
                int keep_first = ((tend - tstart >= 6 && memcmp(out + tstart, "m\xCB\x88i\xCB\x90", 6) == 0) ||
                                  (tend - tstart >= 8 && memcmp(out + tstart, "n\xCB\x88" "emi\xCB\x90", 8) == 0));
                size_t keep_pos = keep_first ? first_s : last_s;
                for (size_t k = tstart; k < tend; ) {
                    if (k + 1 < tend && (unsigned char)out[k] == 0xCB && (unsigned char)out[k + 1] == 0x88) {
                        if (k == keep_pos) {
                            out[w++] = out[k];
                            out[w++] = out[k + 1];
                        }
                        k += 2;
                    } else {
                        out[w++] = out[k++];
                    }
                }
            }
        }
        out[w] = '\0';
    }
    fa_homo_clause_free(&homo_ctx);
    free(pword);
    return out;
}

/* ============================================================
 * بخش ۳: بندبندی سجاوندی و رابط یکپارچه FaG2P
 * ============================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb, size_t cap) {
    sb->cap  = cap < 64 ? 64 : cap;
    sb->data = (char *)xmalloc(sb->cap);
    sb->len  = 0;
    sb->data[0] = '\0';
}

static void sb_grow(StrBuf *sb, size_t add) {
    if (sb->len + add + 1 <= sb->cap) return;
    while (sb->len + add + 1 > sb->cap) sb->cap *= 2;
    sb->data = (char *)realloc(sb->data, sb->cap);
    if (!sb->data) { fprintf(stderr, "fatal: realloc failed\n"); exit(1); }
}

static void sb_putc(StrBuf *sb, char c) {
    sb_grow(sb, 1);
    sb->data[sb->len++] = c;
    sb->data[sb->len]   = '\0';
}

static char *normalize_fa_punct(const char *src) {
    StrBuf sb;
    sb_init(&sb, strlen(src) + 16);
    const unsigned char *p = (const unsigned char *)src;
    while (*p) {
        if (p[0] == 0xD8 && p[1] == 0x9F) { sb_putc(&sb, '?'); p += 2; continue; }
        if (p[0] == 0xD8 && p[1] == 0x8C) { sb_putc(&sb, ','); p += 2; continue; }
        if (p[0] == 0xD8 && p[1] == 0x9B) { sb_putc(&sb, ';'); p += 2; continue; }
        sb_putc(&sb, (char)*p++);
    }
    return sb.data;
}

static int is_piper_punct(char c) {
    return (c == '?' || c == ',' || c == ';' || c == ':' || c == '!' || c == '.');
}

static void sb_append_clean_ipa(StrBuf *dst, const char *ipa) {
    const char *s = ipa;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
    if (!*s) return;

    if (dst->len > 0 && dst->data[dst->len - 1] != ' ') {
        sb_putc(dst, ' ');
    }

    int in_sp = 0;
    size_t start_len = dst->len;
    while (*s) {
        char c = *s++;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            in_sp = 1;
        } else {
            if (in_sp && dst->len > start_len) sb_putc(dst, ' ');
            in_sp = 0;
            sb_putc(dst, c);
        }
    }
}

static void sb_append_punct(StrBuf *dst, char c) {
    while (dst->len > 0 && dst->data[dst->len - 1] == ' ') {
        dst->data[--dst->len] = '\0';
    }
    if (dst->len > 0 && is_piper_punct(dst->data[dst->len - 1])) {
        if (fa_punct_priority((uint32_t)(unsigned char)c) >
            fa_punct_priority((uint32_t)(unsigned char)dst->data[dst->len - 1])) {
            dst->data[dst->len - 1] = c;
        }
        return;
    }
    sb_putc(dst, c);
}

static char *text_to_ipa_piper_ex(const char *text, const FaDict *d,
                                  const FaG2PRules *rules, const FaHomograph *homo,
                                  const FaPosModel *pos) {
    char *norm = normalize_fa_punct(text);
    StrBuf out, clause;
    sb_init(&out, strlen(norm) * 3 + 32);
    sb_init(&clause, 256);

    for (const char *p = norm; ; p++) {
        char c = *p;
        int end  = (c == '\0');
        int is_p = (!end && is_piper_punct(c));

        if (end || is_p) {
            if (clause.len > 0) {
                char *c_ipa = text_to_ipa_ex(clause.data, d, rules, homo, pos);
                sb_append_clean_ipa(&out, c_ipa);
                free(c_ipa);
                clause.len = 0;
                clause.data[0] = '\0';
            }
            if (is_p) sb_append_punct(&out, c);
            if (end) break;
        } else {
            sb_putc(&clause, c);
        }
    }

    free(clause.data);
    free(norm);
    return out.data;
}

static inline char *text_to_ipa_piper(const char *text, const FaDict *d,
                                      const FaG2PRules *rules, const FaHomograph *homo) {
    return text_to_ipa_piper_ex(text, d, rules, homo, NULL);
}

static char *fa_apply_post_replacements(const FaG2PRules *rules, const char *ipa) {
    char *cur = xstrdup(ipa ? ipa : "");
    if (!rules || !rules->loaded || !rules->post_raw || rules->n_post == 0) return cur;
    for (uint32_t i = 0; i < rules->n_post; i++) {
        const uint8_t *rec = rules->post_raw + (size_t)i * 8u;
        const char *frm = fa_rules_str(rules, rd_u32_le(rec + 0u));
        const char *to  = fa_rules_str(rules, rd_u32_le(rec + 4u));
        if (*frm) {
            char *nxt = replace_all(cur, frm, to);
            free(cur);
            cur = nxt;
        }
    }
    return cur;
}

static inline int is_sentence_break_punct(char c) {
    return (c == '.' || c == '?' || c == '!' || c == ';' || c == ':');
}

/* ---- برچسب‌زن نقش دستوری بافت‌محور Viterbi فارسی (FPOS v1 — int8) ---- */

struct FaPosModel {
    uint32_t      n_tags;     /* 8 */
    uint32_t      n_buckets;  /* power of 2 (e.g. 32768) */
    uint32_t      mask;       /* n_buckets - 1 */
    float         scale;
    const int8_t *init_w;     /* [8] */
    const int8_t *trans_w;    /* [64] = prev * 8 + cur */
    const int8_t *bias_w;     /* [8] */
    const int8_t *weights;    /* [n_buckets * 8] */
    int           loaded;
};

static inline int fa_pos_init(FaPosModel *pm, const uint8_t *buf, size_t sz) {
    memset(pm, 0, sizeof(*pm));
    if (!buf || sz < 24u) return -1;
    if (memcmp(buf, "FPOS", 4) != 0) return -2;
    if (rd_u32_le(buf + 4u) != 1u) return -3;
    uint32_t nt = rd_u32_le(buf + 8u);
    uint32_t nb = rd_u32_le(buf + 12u);
    if (nt != 8u || nb == 0u || (nb & (nb - 1u)) != 0u) return -4;
    size_t expected = 24u + 8u + 64u + 8u + (size_t)nb * 8u;
    if (sz != expected) return -5;

    float sc = 0.0f;
    memcpy(&sc, buf + 16u, 4u);

    pm->n_tags    = nt;
    pm->n_buckets = nb;
    pm->mask      = nb - 1u;
    pm->scale     = sc;
    pm->init_w    = (const int8_t *)(buf + 24u);
    pm->trans_w   = (const int8_t *)(buf + 24u + 8u);
    pm->bias_w    = (const int8_t *)(buf + 24u + 8u + 64u);
    pm->weights   = (const int8_t *)(buf + 24u + 8u + 64u + 8u);
    pm->loaded    = 1;
    return 0;
}

static inline const char *fa_pos_tag_name(uint8_t bit) {
    if (bit & FA_POS_NOUN) return "NOUN";
    if (bit & FA_POS_ADJ)  return "ADJ";
    if (bit & FA_POS_VERB) return "VERB";
    if (bit & FA_POS_PREP) return "PREP";
    if (bit & FA_POS_DET)  return "DET";
    if (bit & FA_POS_PRON) return "PRON";
    if (bit & FA_POS_ADV)  return "ADV";
    if (bit & FA_POS_CONJ) return "CONJ";
    return "UNK";
}

/* ---- مدل خطی int8 کسرهٔ اضافه (FEZF v1/v2) ---- */

typedef struct {
    uint32_t      version;
    uint32_t      n_buckets;
    uint32_t      mask;
    float         scale;
    float         bias;
    float         threshold;
    const int8_t *weights;
    int           loaded;
} FaEzafeModel;

static inline int fa_ezafe_init(FaEzafeModel *ez, const uint8_t *buf, size_t sz) {
    memset(ez, 0, sizeof(*ez));
    if (!buf || sz < 24u) return -1;
    if (memcmp(buf, "FEZF", 4) != 0) return -2;
    uint32_t ver = rd_u32_le(buf + 4u);
    if (ver != 1u && ver != 2u) return -3;
    uint32_t nb = rd_u32_le(buf + 8u);
    if (nb == 0u || (nb & (nb - 1u)) != 0u) return -4;
    if (24u + (size_t)nb != sz) return -5;

    float sc = 0.0f, bi = 0.0f, th = 0.0f;
    memcpy(&sc, buf + 12u, 4u);
    memcpy(&bi, buf + 16u, 4u);
    memcpy(&th, buf + 20u, 4u);

    ez->version   = ver;
    ez->n_buckets = nb;
    ez->mask      = nb - 1u;
    ez->scale     = sc;
    ez->bias      = bi;
    ez->threshold = th;
    ez->weights   = (const int8_t *)(buf + 24u);
    ez->loaded    = 1;
    return 0;
}

typedef struct {
    FaDict       fa_dict;
    FaLatinDict  latin_dict; /* alias/mirror of en_g2p.dic for backward compatibility */
    EnG2P        en_g2p;
    FaHomograph  homograph;
    FaG2PRules   rules;
    FaPosModel   pos;
    FaEzafeModel ezafe;
    int          loaded;
} FaG2P;

static int fa_g2p_init(FaG2P *g2p,
                       const uint8_t *dic_buf, size_t dic_sz,
                       const uint8_t *latin_buf, size_t latin_sz,
                       const uint8_t *homo_buf, size_t homo_sz,
                       const uint8_t *rules_buf, size_t rules_sz) {
    memset(g2p, 0, sizeof(*g2p));
    if (fa_dict_init(&g2p->fa_dict, dic_buf, dic_sz) != 0) return -1;
    if (latin_buf && latin_sz > 0) {
        if (en_g2p_init(&g2p->en_g2p, latin_buf, latin_sz, NULL, 0, NULL, 0) != 0) return -2;
        g2p->latin_dict = g2p->en_g2p.dic;
    }
    if (fa_homograph_init(&g2p->homograph, homo_buf, homo_sz) != 0) return -3;
    if (fa_g2p_rules_init(&g2p->rules, rules_buf, rules_sz) != 0) return -4;
    g2p->loaded = 1;
    return 0;
}

/* Load optional 64KB int8 Persian Viterbi POS model (pos_model.bin, FPOS v1) */
static inline int fa_g2p_init_pos(FaG2P *g2p, const uint8_t *pos_buf, size_t pos_sz) {
    if (!g2p || !pos_buf || pos_sz == 0) return -1;
    return fa_pos_init(&g2p->pos, pos_buf, pos_sz);
}

/* Load optional 32KB int8 Persian Ezafe model (ezafe_model.bin, FEZF v1) */
static inline int fa_g2p_init_ezafe(FaG2P *g2p, const uint8_t *ez_buf, size_t ez_sz) {
    if (!g2p || !ez_buf || ez_sz == 0) return -1;
    return fa_ezafe_init(&g2p->ezafe, ez_buf, ez_sz);
}

/* Load full symmetric 3-bin English G2P (en_dic.bin + en_homograph.bin + en_rules.bin) */
static inline int fa_g2p_init_en(FaG2P *g2p,
                                 const uint8_t *en_dic_buf, size_t en_dic_sz,
                                 const uint8_t *en_homo_buf, size_t en_homo_sz,
                                 const uint8_t *en_rules_buf, size_t en_rules_sz) {
    if (!g2p) return -1;
    int rc = en_g2p_init(&g2p->en_g2p, en_dic_buf, en_dic_sz, en_homo_buf, en_homo_sz, en_rules_buf, en_rules_sz);
    if (rc != 0) return rc;
    g2p->latin_dict = g2p->en_g2p.dic;
    return 0;
}

/* ---- کسرهٔ اضافه (اعرابِ پایان واژه) ----
 * کسرهٔ آخرِ واژه (مثل «کتابِ من») حذف و با نشانگر U+E004 بلافاصله پس از واژه جایگزین می‌شود.
 * نشانگر از لایهٔ واج‌نویسی عبور می‌کند و در پایان به «e» (پس از همخوان) یا «je» (پس از مصوت) تبدیل می‌شود.
 * واژه‌های تک‌حرفی و واژه‌های پیش از نیم‌فاصله دست‌نخورده می‌مانند. */
static char *fa_mark_ezafe_kasra(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)xmalloc(n * 2 + 8);
    size_t o = 0;
    const char *p = s;
    while (*p) {
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx <= p) { out[o++] = *p++; continue; }
        if (!(fa_wf_is_letter(cp) || fa_is_diacritic_cp(cp))) {
            memcpy(out + o, p, (size_t)(nx - p));
            o += (size_t)(nx - p);
            p = nx;
            continue;
        }
        const char *ws = p, *q = p, *tail = NULL;
        int letters = 0;
        while (*q) {
            unsigned c2 = 0;
            const char *n2 = utf8_next(q, &c2);
            if (n2 <= q) break;
            if (fa_wf_is_letter(c2)) { letters++; tail = NULL; }
            else if (fa_is_diacritic_cp(c2)) { if (!tail) tail = q; }
            else break;
            q = n2;
        }
        int has_kasra = 0;
        unsigned next_cp = 0;
        if (*q) utf8_next(q, &next_cp);
        if (letters >= 2 && tail && next_cp != 0x200C) {
            for (const char *t = tail; t < q; ) {
                unsigned c3 = 0;
                const char *n3 = utf8_next(t, &c3);
                if (n3 <= t) break;
                if (c3 == 0x0650) has_kasra = 1;
                t = n3;
            }
        }
        if (!has_kasra) {
            memcpy(out + o, ws, (size_t)(q - ws));
            o += (size_t)(q - ws);
        } else {
            memcpy(out + o, ws, (size_t)(tail - ws));
            o += (size_t)(tail - ws);
            for (const char *t = tail; t < q; ) {
                unsigned c3 = 0;
                const char *n3 = utf8_next(t, &c3);
                if (n3 <= t) break;
                if (c3 != 0x0650) { memcpy(out + o, t, (size_t)(n3 - t)); o += (size_t)(n3 - t); }
                t = n3;
            }
            memcpy(out + o, FA_EZAFE_MARK, 3);
            o += 3;
        }
        p = q;
    }
    out[o] = '\0';
    return out;
}

static int fa_ipa_cp_is_vowel(unsigned cp) {
    switch (cp) {
        case 'a': case 'e': case 'i': case 'o': case 'u':
        case 0x0251: case 0x0259: case 0x025B: case 0x0254: case 0x00E6:
            return 1;
        default:
            return 0;
    }
}

static char *fa_resolve_ezafe_marks(const char *ipa) {
    if (!ipa) return xstrdup("");
    if (!strstr(ipa, FA_EZAFE_MARK) && !strstr(ipa, "\xEE\x80\x81") && !strstr(ipa, " o")) {
        return xstrdup(ipa);
    }
    size_t n = strlen(ipa);
    char *out = (char *)xmalloc(n * 2 + 32);
    size_t o = 0;
    const char *p = ipa;
    while (*p) {
        if ((unsigned char)p[0] == 0xEE && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x81) {
            /* «و» پیوندیِ اعداد (U+E001): به‌صورت واژه‌بستِ چسبیده به عدد پیشین (-o پس از همخوان، -jo پس از مصوت مثل sˈijo pˈandʒ، bˈisto pˈandʒ، hˈezɑro tʃɑhˈɑrsado tʃahˈɑr) */
            p += 3;
            while (o > 0 && out[o - 1] == ' ') o--;
            size_t e = o;
            unsigned last = 0;
            for (int pass = 0; pass < 2 && e > 0; pass++) {
                size_t b = e - 1;
                while (b > 0 && (((unsigned char)out[b] & 0xC0) == 0x80)) b--;
                unsigned cp = 0;
                utf8_next(out + b, &cp);
                e = b;
                last = cp;
                if (cp != 0x02D0) break;
            }
            if (e == 0 && last == 0) {
                out[o++] = 'o';
            } else {
                if (fa_ipa_cp_is_vowel(last)) out[o++] = 'j';
                out[o++] = 'o';
            }
            continue;
        }
        if ((unsigned char)p[0] == 0xEE && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x84) {
            p += 3;
            /* آخرین کدپوینت خروجی را پیدا کن (از «ː» عبور کن) */
            size_t e = o;
            unsigned last = 0;
            for (int pass = 0; pass < 2 && e > 0; pass++) {
                size_t b = e - 1;
                while (b > 0 && (((unsigned char)out[b] & 0xC0) == 0x80)) b--;
                unsigned cp = 0;
                utf8_next(out + b, &cp);
                e = b;
                last = cp;
                if (cp != 0x02D0) break;
            }
            if (e == 0 && last == 0) continue;         /* نشانگر در آغاز: حذف */
            if (last == ' ') continue;                 /* واژه IPA نداشت */
            /* اگر واژه پیش‌تر به «je» یا کسرهٔ کوتاه «e» (بدون ː مثل kˈolle / pˈore) ختم شده، تکراری نیفزا */
            if (o >= 2 && out[o - 2] == 'j' && out[o - 1] == 'e') continue;
            if (o >= 1 && out[o - 1] == 'e') continue;
            if (fa_ipa_cp_is_vowel(last)) { out[o++] = 'j'; }
            out[o++] = 'e';
            continue;
        }
        /* «و» عطفیِ مستقل (" o "):
         *  - پس از همخوان: به‌صورت واژه‌بستِ چسبیده (-o) بدون فاصلهٔ قبلی (kˈetɑbo dˈaftar، mˈano tˈo، rˈafto ʔɑmˈad)
         *  - پس از واکه (ɑ, eː, iː, uː, o, oː)، کنار توکن انگلیسی (U+E009) یا پس از سجاوندی: «va» برای حذف التقای واکه */
        if (*p == 'o' && o > 0 && out[o - 1] == ' ' &&
            (p[1] == ' ' || p[1] == '\0' || is_piper_punct(p[1]))) {
            size_t ot = o;
            while (ot > 0 && out[ot - 1] == ' ') ot--;
            int prev_is_en = (ot >= 3 &&
                              (unsigned char)out[ot - 3] == 0xEE &&
                              (unsigned char)out[ot - 2] == 0x80 &&
                              (unsigned char)out[ot - 1] == 0x89);
            const char *nx = p + 1;
            while (*nx == ' ') nx++;
            int next_is_en = ((unsigned char)nx[0] == 0xEE &&
                              (unsigned char)nx[1] == 0x80 &&
                              (unsigned char)nx[2] == 0x89);
            int use_va = (ot == 0 || prev_is_en || next_is_en || is_piper_punct(out[ot - 1]));
            if (!use_va) {
                size_t e = ot;
                unsigned last = 0;
                for (int pass = 0; pass < 2 && e > 0; pass++) {
                    size_t b = e - 1;
                    while (b > 0 && (((unsigned char)out[b] & 0xC0) == 0x80)) b--;
                    unsigned cp = 0;
                    utf8_next(out + b, &cp);
                    e = b;
                    last = cp;
                    if (cp != 0x02D0) break;
                }
                if (last == 0 || fa_ipa_cp_is_vowel(last)) use_va = 1;
            }
            if (use_va) {
                out[o++] = 'v';
                out[o++] = 'a';
            } else {
                o = ot;
                out[o++] = 'o';
            }
            p++;
            continue;
        }
        out[o++] = *p++;
    }
    out[o] = '\0';
    return out;
}

static int fa_read_clean_token(const char *p, char *out_buf, size_t out_cap,
                               const char **end_out, int *has_ez_mark_out, int *letter_cnt_out) {
    if (has_ez_mark_out) *has_ez_mark_out = 0;
    if (letter_cnt_out) *letter_cnt_out = 0;
    size_t n = 0;
    int letters = 0;
    const char *q = p;
    if ((unsigned char)q[0] == 0xEE && (unsigned char)q[1] == 0x80 && (unsigned char)q[2] == 0x85) {
        q += 3; /* نشانگر لاتین */
    }
    while (*q) {
        if ((unsigned char)q[0] == 0xEE && (unsigned char)q[1] == 0x80 && (unsigned char)q[2] == 0x83) {
            /* U+E003 (تنوین اً): به‌صورت «اً» حفظ شود تا POS قید تنوین‌دار را ADV بشناسد و بند نشکند */
            if (n + 4 < out_cap) {
                memcpy(out_buf + n, "\xD8\xA7\xD9\x8B", 4);
                n += 4;
                letters++;
            }
            q += 3;
            continue;
        }
        if ((unsigned char)q[0] == 0xEE && (unsigned char)q[1] == 0x80 && (unsigned char)q[2] == 0x84) {
            if (has_ez_mark_out) *has_ez_mark_out = 1;
            q += 3;
            break;
        }
        unsigned cp = 0;
        const char *nx = utf8_next(q, &cp);
        if (nx <= q) break;
        if (fa_wf_is_letter(cp) || cp == 0x200C) {
            size_t cl = (size_t)(nx - q);
            if (n + cl < out_cap) {
                memcpy(out_buf + n, q, cl);
                n += cl;
            } else {
                n = 0;
                break;
            }
            if (fa_wf_is_letter(cp)) letters++;
            q = nx;
        } else if (fa_is_diacritic_cp(cp)) {
            q = nx;
        } else {
            break;
        }
    }
    out_buf[n] = '\0';
    if (end_out) *end_out = q;
    if (letter_cnt_out) *letter_cnt_out = letters;
    return (n > 0);
}

static int fa_starts_with_mi_zwnj(const char *w, const char *sp_mi, size_t mi_len,
                                  const char *sp_nemi, size_t nemi_len) {
    size_t wl = strlen(w);
    if (mi_len > 0 && wl > mi_len + 3 && memcmp(w, sp_mi, mi_len) == 0 &&
        (unsigned char)w[mi_len] == 0xE2 && (unsigned char)w[mi_len + 1] == 0x80 && (unsigned char)w[mi_len + 2] == 0x8C)
        return 1;
    if (nemi_len > 0 && wl > nemi_len + 3 && memcmp(w, sp_nemi, nemi_len) == 0 &&
        (unsigned char)w[nemi_len] == 0xE2 && (unsigned char)w[nemi_len + 1] == 0x80 && (unsigned char)w[nemi_len + 2] == 0x8C)
        return 1;
    return 0;
}

static inline uint32_t fa_ez_fnv1a(const char *s) {
    uint32_t h = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint32_t)(*p);
        h *= 16777619u;
    }
    return h;
}

/* استخراج n نویسهٔ پایانی UTF-8 واژه (دقیقاً همسان با utf8_suffix در train_ezafe_model.py) */
static void fa_ez_utf8_suffix(const char *w, int n_chars, char *dst, size_t cap) {
    if (!w || !*w || w[0] == '<') { dst[0] = '\0'; return; }
    const char *starts[64];
    int n = 0;
    const char *p = w;
    while (*p && n < 64) {
        starts[n++] = p;
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx <= p) break;
        p = nx;
    }
    const char *from = (n > n_chars) ? starts[n - n_chars] : starts[0];
    size_t len = (size_t)(p - from);
    if (len >= cap) len = cap - 1;
    memcpy(dst, from, len);
    dst[len] = '\0';
}

static inline int32_t fa_ez_add_feat(const FaEzafeModel *ez, const char *fstr) {
    uint32_t idx = fa_ez_fnv1a(fstr) & ez->mask;
    return (int32_t)ez->weights[idx];
}

static int fa_ezafe_model_predict(const FaEzafeModel *ez,
                                  const char *wm1, const char *w0, const char *w1, const char *w2,
                                  uint8_t pm1, uint8_t p0, uint8_t p1, uint8_t p2,
                                  int t0_ez, int t0_adj, int t1_ez, int t1_adj,
                                  int prev_ez) {
    if (!ez || !ez->loaded) return 0;
    char s0_2[24], s0_3[32], s1_2[24], s1_3[32];
    fa_ez_utf8_suffix(w0, 2, s0_2, sizeof(s0_2));
    fa_ez_utf8_suffix(w0, 3, s0_3, sizeof(s0_3));
    fa_ez_utf8_suffix(w1, 2, s1_2, sizeof(s1_2));
    fa_ez_utf8_suffix(w1, 3, s1_3, sizeof(s1_3));
    int is_bos = (wm1[0] == '<') ? 1 : 0;
    int is_eos = (w2[0] == '<') ? 1 : 0;

    char fb[256];
    int32_t acc = 0;
    snprintf(fb, sizeof(fb), "p0=%u", (unsigned)p0); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "p1=%u", (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "p01=%u_%u", (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "pm1_01=%u_%u_%u", (unsigned)pm1, (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "p01_2=%u_%u_%u", (unsigned)p0, (unsigned)p1, (unsigned)p2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "pm1_01_2=%u_%u_%u_%u", (unsigned)pm1, (unsigned)p0, (unsigned)p1, (unsigned)p2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "tags=%d%d_%d%d", t0_ez, t0_adj, t1_ez, t1_adj); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "s0_2=%s", s0_2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "s0_3=%s", s0_3); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "s1_2=%s", s1_2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "s1_3=%s", s1_3); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "s0_p1=%s_%u", s0_2, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "p0_s1=%u_%s", (unsigned)p0, s1_2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "w0=%s", w0); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "w1=%s", w1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "w01=%s|%s", w0, w1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "w0_p1=%s_%u", w0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "pm1_w0=%u_%s", (unsigned)pm1, w0); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "w1_p2=%s_%u", w1, (unsigned)p2); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "bos=%d_%u_%u", is_bos, (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    snprintf(fb, sizeof(fb), "eos=%d_%u_%u", is_eos, (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);

    if (ez->version >= 2u) {
        snprintf(fb, sizeof(fb), "p0_w1=%u_%s", (unsigned)p0, w1); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "wm1_w0=%s|%s", wm1, w0); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "w1_w2=%s|%s", w1, w2); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "w0_w2=%s|%s", w0, w2); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "wm1_01=%s|%s|%s", wm1, w0, w1); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "w012=%s|%s|%s", w0, w1, w2); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "pez=%d_%u_%u", prev_ez, (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "pez_w0=%d_%s", prev_ez, w0); acc += fa_ez_add_feat(ez, fb);
        snprintf(fb, sizeof(fb), "wm1_p01=%s_%u_%u", wm1, (unsigned)p0, (unsigned)p1); acc += fa_ez_add_feat(ez, fb);
    }

    float score = ez->bias + ez->scale * (float)acc;
    return (score >= ez->threshold) ? 1 : 0;
}

/* بررسی اینکه آیا واژهٔ OOV به «ی» نکره یا ضمیر ملکی پیوسته (ـم/ـت/ـش/ـمان/ـتان/ـشان/ـمون/ـتون/ـشون) ختم شده است */
static int fa_ez_has_indef_or_poss_clitic(const FaDict *d, const char *w) {
    if (!d || !w || !*w) return 0;
    if (fa_dict_find(d, w) != NULL) return 0; /* در دیکشنری ثبت شده -> ریشهٔ ذاتی است (مثل صندلی، کشتی، ماهی) */
    size_t n = strlen(w);
    /* پایان با «ی» نکره (مردی، کتابی، خانه‌ای) */
    if (n >= 6 && (unsigned char)w[n - 2] == 0xDB && (unsigned char)w[n - 1] == 0x8C) {
        /* استثنا: جمعِ «های» که خودش اضافهٔ یایی دارد را دست نزن (در fa_resolve_ezafe_marks هم skip می‌شود) */
        if (n >= 6 && (unsigned char)w[n - 6] == 0xD9 && (unsigned char)w[n - 5] == 0x87 &&
            (unsigned char)w[n - 4] == 0xD8 && (unsigned char)w[n - 3] == 0xA7) {
            return 1;
        }
        /* اگر ریشهٔ قبل از «ی» (یا قبل از «‌ای») در دیکشنری باشد -> قطعا نکره است */
        char stem[64];
        if (n - 2 < sizeof(stem)) {
            memcpy(stem, w, n - 2);
            stem[n - 2] = '\0';
            if (fa_dict_find(d, stem) != NULL) return 1;
            /* خانه‌ای -> خانه */
            if (n >= 9 && (unsigned char)w[n - 4] == 0xD8 && (unsigned char)w[n - 3] == 0xA7) {
                size_t sl = n - 4;
                if (sl >= 3 && (unsigned char)w[sl - 3] == 0xE2 && (unsigned char)w[sl - 2] == 0x80 && (unsigned char)w[sl - 1] == 0x8C) sl -= 3;
                if (sl >= 4 && sl < sizeof(stem)) {
                    memcpy(stem, w, sl); stem[sl] = '\0';
                    if (fa_dict_find(d, stem) != NULL) return 1;
                }
            }
        }
    }
    /* ضمایر پیوسته ملکی روی ریشهٔ دیکشنری (کتابم، کتابت، کتابش، دوستانمان، خانه‌ام، ...) */
    static const char *const POSS[] = {
        "\xD9\x85\xD8\xA7\xD9\x86", /* مان */
        "\xD8\xAA\xD8\xA7\xD9\x86", /* تان */
        "\xD8\xB4\xD8\xA7\xD9\x86", /* شان */
        "\xD9\x85\xD9\x88\xD9\x86", /* مون */
        "\xD8\xAA\xD9\x88\xD9\x86", /* تون */
        "\xD8\xB4\xD9\x88\xD9\x86", /* شون */
        "\xD8\xA7\xD9\x85",         /* ام */
        "\xD8\xA7\xD8\xAA",         /* ات */
        "\xD8\xA7\xD8\xB4",         /* اش */
        "\xD9\x85",                 /* م */
        "\xD8\xAA",                 /* ت */
        "\xD8\xB4",                 /* ش */
    };
    for (size_t i = 0; i < sizeof(POSS) / sizeof(POSS[0]); i++) {
        size_t pl = strlen(POSS[i]);
        if (n > pl + 3 && memcmp(w + n - pl, POSS[i], pl) == 0) {
            size_t sl = n - pl;
            if (sl >= 3 && (unsigned char)w[sl - 3] == 0xE2 && (unsigned char)w[sl - 2] == 0x80 && (unsigned char)w[sl - 1] == 0x8C) sl -= 3;
            if (sl >= 4 && sl < 64) {
                char stem[64];
                memcpy(stem, w, sl);
                stem[sl] = '\0';
                if (fa_dict_find(d, stem) != NULL) return 1;
            }
        }
    }
    return 0;
}

static int fa_ez_is_num_word(const FaG2PRules *rules, const char *w) {
    if (!rules || !w || !*w) return 0;
    const char *z_w = fa_rules_kv(rules, "num.zero");
    if (z_w && strcmp(w, z_w) == 0) return 1;
    for (int ni = 1; ni <= 9; ni++) {
        const char *ow = fa_rules_kv_idx(rules, "num.ones", ni);
        if (ow && *ow && strcmp(w, ow) == 0) return 1;
        const char *hw = fa_rules_kv_idx(rules, "num.hundreds", ni);
        if (hw && *hw && strcmp(w, hw) == 0) return 1;
    }
    for (int ni = 0; ni <= 9; ni++) {
        const char *tw = fa_rules_kv_idx(rules, "num.teens", ni);
        if (tw && *tw && strcmp(w, tw) == 0) return 1;
    }
    for (int ni = 2; ni <= 9; ni++) {
        const char *tn = fa_rules_kv_idx(rules, "num.tens", ni);
        if (tn && *tn && strcmp(w, tn) == 0) return 1;
    }
    for (int ni = 0; ni < 4; ni++) {
        const char *sc = fa_rules_kv_idx(rules, "num.scale", ni);
        if (sc && *sc && strcmp(w, sc) == 0) return 1;
    }
    return 0;
}

/* ---- تحلیلگر صرفی OOV و دیکدر Viterbi برای FPOS v1 ---- */

static void fa_pos_strip_zwnj(const char *src, char *dst, size_t cap, int *had_zw_out) {
    size_t o = 0;
    int hz = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; ) {
        if (p[0] == 0xE2 && p[1] == 0x80 && p[2] == 0x8C) {
            hz = 1;
            p += 3;
            continue;
        }
        if (o + 1 < cap) dst[o++] = (char)*p;
        p++;
    }
    dst[o] = '\0';
    if (had_zw_out) *had_zw_out = hz;
}

static int fa_pos_utf8_len(const char *s) {
    int c = 0;
    while (*s) {
        unsigned cp = 0;
        const char *nx = utf8_next(s, &cp);
        if (nx <= s) break;
        c++;
        s = nx;
    }
    return c;
}

static void fa_pos_utf8_prefix(const char *w, int n_chars, char *dst, size_t cap) {
    if (!w || !*w || w[0] == '<') { dst[0] = '\0'; return; }
    const char *p = w;
    int c = 0;
    while (*p && c < n_chars) {
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx <= p) break;
        p = nx;
        c++;
    }
    size_t len = (size_t)(p - w);
    if (len >= cap) len = cap - 1;
    memcpy(dst, w, len);
    dst[len] = '\0';
}

static int fa_pos_ends_any(const char *w, size_t wl, const char *const *sufs, size_t ns) {
    for (size_t i = 0; i < ns; i++) {
        size_t sl = strlen(sufs[i]);
        if (wl >= sl && memcmp(w + wl - sl, sufs[i], sl) == 0) return 1;
    }
    return 0;
}

static int fa_pos_starts_any(const char *w, size_t wl, const char *const *pres, size_t np) {
    for (size_t i = 0; i < np; i++) {
        size_t pl = strlen(pres[i]);
        if (wl >= pl && memcmp(w, pres[i], pl) == 0) return 1;
    }
    return 0;
}

/* دقیقاً همسان با oov_morph_mask() در tools/train_pos_model.py */
static uint8_t fa_pos_oov_morph_mask(const FaDict *d, const char *word) {
    if (!word || !*word || word[0] == '<') return FA_POS_NOUN;
    char w[96];
    fa_pos_strip_zwnj(word, w, sizeof(w), NULL);
    size_t wl = strlen(w);
    int nch = fa_pos_utf8_len(w);
    uint8_t m = 0u;

    /* پیشوند فعلی می/نمی + شناسه */
    if (nch >= 4 && ((wl >= 4 && memcmp(w, "\xD9\x85\xDB\x8C", 4) == 0) ||
                     (wl >= 6 && memcmp(w, "\xD9\x86\xD9\x85\xDB\x8C", 6) == 0))) {
        static const char *const V_ENDS[] = {
            "\xD9\x85", "\xDB\x8C", "\xD8\xAF", "\xDB\x8C\xD9\x85",
            "\xDB\x8C\xD8\xAF", "\xD9\x86\xD8\xAF", "\xD9\x87"
        };
        static const char *const MI_EX[] = {
            "\xD9\x85\xDB\x8C\xD8\xAF\xD8\xA7\xD9\x86",         /* میدان */
            "\xD9\x85\xDB\x8C\xD9\x85\xD9\x88\xD9\x86",         /* میمون */
            "\xD9\x85\xDB\x8C\xD9\x88\xD9\x87",                 /* میوه */
            "\xD9\x85\xDB\x8C\xD8\xB2\xD8\xA7\xD9\x86",         /* میزان */
            "\xD9\x85\xDB\x8C\xD9\x84\xD8\xA7\xD8\xAF",         /* میلاد */
            "\xD9\x85\xDB\x8C\xD8\xB1\xD8\xA7\xD8\xAB",         /* میراث */
            "\xD9\x85\xDB\x8C\xD8\xB2\xD8\xA8\xD8\xA7\xD9\x86", /* میزبان */
            "\xD9\x85\xDB\x8C\xD9\x87\xD9\x86",                 /* میهن */
            "\xD9\x85\xDB\x8C\xD9\x87\xD9\x85",                 /* میهم */
            "\xD9\x85\xDB\x8C\xD9\x86\xD8\xA7",                 /* مینا */
            "\xD9\x85\xDB\x8C\xD9\x84\xDB\x8C",                 /* میلی */
            "\xD9\x85\xDB\x8C\xD8\xB1\xD8\xB2\xD8\xA7"          /* میرزا */
        };
        if (fa_pos_ends_any(w, wl, V_ENDS, sizeof(V_ENDS)/sizeof(V_ENDS[0])) &&
            !fa_pos_starts_any(w, wl, MI_EX, sizeof(MI_EX)/sizeof(MI_EX[0]))) {
            m |= FA_POS_VERB;
        }
    }
    /* قید تنوین‌دار (ـاً) */
    if (nch >= 3 && wl >= 4 && memcmp(w + wl - 4, "\xD8\xA7\xD9\x8B", 4) == 0) m |= FA_POS_ADV;
    /* اسم/صفت/قید با پسوند ـانه (سامانه، کتابخانه، دوستانه، سالانه) */
    if (nch >= 5 && wl >= 6 && memcmp(w + wl - 6, "\xD8\xA7\xD9\x86\xD9\x87", 6) == 0) m |= (FA_POS_NOUN | FA_POS_ADJ | FA_POS_ADV);
    /* صفت/قید تفضیلی/عالی (ـتر / ـترین) */
    if (nch >= 4 && ((wl >= 8 && memcmp(w + wl - 8, "\xD8\xAA\xD8\xB1\xDB\x8C\xD9\x86", 8) == 0) ||
                     (wl >= 4 && memcmp(w + wl - 4, "\xD8\xAA\xD8\xB1", 4) == 0))) {
        m |= (FA_POS_ADJ | FA_POS_ADV);
    }
    /* پسوندهای صفت/اسم اشتقاقی (شهردار، استانداردساز، ارزشمند) */
    if (nch >= 5) {
        static const char *const ADJ_SUFS[] = {
            "\xD9\x86\xD8\xA7\xDA\xA9",         /* ناک */
            "\xD9\x85\xD9\x86\xD8\xAF",         /* مند */
            "\xD8\xA2\xD9\x85\xDB\x8C\xD8\xB2", /* آمیز */
            "\xD8\xA7\xD9\x86\xDA\xAF\xDB\x8C\xD8\xB2", /* انگیز */
            "\xD9\xBE\xD8\xB0\xDB\x8C\xD8\xB1", /* پذیر */
            "\xD9\xBE\xD8\xB3\xD9\x86\xD8\xAF", /* پسند */
            "\xD8\xA2\xD9\x88\xD8\xB1",         /* آور */
            "\xDA\xAF\xD9\x88\xD9\x86\xD9\x87", /* گونه */
            "\xD9\x81\xD8\xA7\xD9\x85",         /* فام */
            "\xDA\xAF\xD9\x88\xD9\x86",         /* گون */
            "\xD8\xAF\xD8\xA7\xD8\xB1",         /* دار */
            "\xD9\x88\xD8\xA7\xD8\xB1",         /* وار */
            "\xD8\xA8\xD8\xAE\xD8\xB4",         /* بخش */
            "\xD8\xB3\xD8\xA7\xD8\xB2",         /* ساز */
            "\xDA\xAF\xD8\xB1\xD8\xA7",         /* گرا */
            "\xD8\xB7\xD9\x84\xD8\xA8",         /* طلب */
            "\xD8\xAF\xD9\x88\xD8\xB3\xD8\xAA"  /* دوست */
        };
        if (fa_pos_ends_any(w, wl, ADJ_SUFS, sizeof(ADJ_SUFS)/sizeof(ADJ_SUFS[0]))) m |= (FA_POS_NOUN | FA_POS_ADJ);
    }
    /* صفات مفعولی/اسمی (ـیده، ـشته، ـخته، ـفته، ـسته، ـشده، ـکرده، ـداده، ـگرفته، ـیافته) */
    if (nch >= 4) {
        static const char *const PART_SUFS[] = {
            "\xDB\x8C\xD8\xAF\xD9\x87",         /* یده */
            "\xD8\xB4\xD8\xAA\xD9\x87",         /* شته */
            "\xD8\xAE\xD8\xAA\xD9\x87",         /* خته */
            "\xD9\x81\xD8\xAA\xD9\x87",         /* فته */
            "\xD8\xB3\xD8\xAA\xD9\x87",         /* سته */
            "\xD8\xB4\xD8\xAF\xD9\x87",         /* شده */
            "\xDA\xA9\xD8\xB1\xD8\xAF\xD9\x87", /* کرده */
            "\xD8\xAF\xD8\xA7\xD8\xAF\xD9\x87", /* داده */
            "\xDA\xAF\xD8\xB1\xD9\x81\xD8\xAA\xD9\x87", /* گرفته */
            "\xDB\x8C\xD8\xA7\xD9\x81\xD8\xAA\xD9\x87"  /* یافته */
        };
        if (fa_pos_ends_any(w, wl, PART_SUFS, sizeof(PART_SUFS)/sizeof(PART_SUFS[0]))) m |= (FA_POS_NOUN | FA_POS_ADJ | FA_POS_VERB);
    }
    /* صفت مفعولی + فعل معین چسبیده/نیم‌فاصله‌دار (کرده‌اند، شده‌اند، گفته‌ام، داده‌ایم، گرفته‌اید) */
    if (m == 0u && nch >= 5 && wl >= 8) {
        static const char *const PERF_SUFS[] = {
            "\xD9\x87\xD8\xA7\xD9\x86\xD8\xAF", /* هاند */
            "\xD9\x87\xD8\xA7\xDB\x8C\xD9\x85", /* هایم */
            "\xD9\x87\xD8\xA7\xDB\x8C\xD8\xAF", /* هاید */
            "\xD9\x87\xD8\xA7\xD9\x85",         /* هام */
            "\xD9\x87\xD8\xA7\xDB\x8C"          /* های */
        };
        static const char *const PERF_STEMS[] = {
            "\xDA\xA9\xD8\xB1\xD8\xAF",         /* کرد */
            "\xD8\xB4\xD8\xAF",                 /* شد */
            "\xD8\xA8\xD9\x88\xD8\xAF",         /* بود */
            "\xD8\xAF\xD8\xA7\xD8\xAF",         /* داد */
            "\xDA\xAF\xD9\x81\xD8\xAA",         /* گفت */
            "\xDA\xAF\xD8\xB1\xD9\x81\xD8\xAA", /* گرفت */
            "\xDB\x8C\xD8\xA7\xD9\x81\xD8\xAA", /* یافت */
            "\xD8\xB1\xD9\x81\xD8\xAA",         /* رفت */
            "\xD8\xA2\xD9\x85\xD8\xAF",         /* آمد */
            "\xD8\xB3\xD8\xA7\xD8\xAE\xD8\xAA", /* ساخت */
            "\xD9\x86\xD9\x88\xD8\xB4\xD8\xAA", /* نوشت */
            "\xD8\xAE\xD9\x88\xD8\xA7\xD9\x86\xD8\xAF", /* خواند */
            "\xD9\x85\xD8\xA7\xD9\x86\xD8\xAF", /* ماند */
            "\xD8\xAE\xD9\x88\xD8\xB1\xD8\xAF", /* خورد */
            "\xD8\xA2\xD9\x88\xD8\xB1\xD8\xAF", /* آورد */
            "\xD8\xAF\xDB\x8C\xD8\xAF",         /* دید */
            "\xD8\xB2\xD8\xAF"                  /* زد */
        };
        for (size_t pi = 0; pi < sizeof(PERF_SUFS) / sizeof(PERF_SUFS[0]); pi++) {
            size_t pl = strlen(PERF_SUFS[pi]);
            if (wl > pl + 3 && memcmp(w + wl - pl, PERF_SUFS[pi], pl) == 0) {
                size_t sl = wl - pl;
                for (size_t si = 0; si < sizeof(PERF_STEMS) / sizeof(PERF_STEMS[0]); si++) {
                    size_t stl = strlen(PERF_STEMS[si]);
                    if (sl >= stl && memcmp(w + sl - stl, PERF_STEMS[si], stl) == 0) {
                        m |= FA_POS_VERB;
                        break;
                    }
                }
                if (m) break;
            }
        }
    }
    /* «ی» نکره/نسبی و ضمایر ملکی (-م/-ت/-ش) روی ریشهٔ دیکشنری (پیش از پسوند ماضی تا «جدیدی/دوستم» فعل نشود!) */
    if (m == 0u && nch >= 4 && wl >= 4 && d) {
        int is_ye = ((unsigned char)w[wl - 2] == 0xDB && (unsigned char)w[wl - 1] == 0x8C);
        int is_cl = (is_ye ||
                     ((unsigned char)w[wl - 2] == 0xD9 && (unsigned char)w[wl - 1] == 0x85) || /* م */
                     ((unsigned char)w[wl - 2] == 0xD8 && (unsigned char)w[wl - 1] == 0xAA) || /* ت */
                     ((unsigned char)w[wl - 2] == 0xD8 && (unsigned char)w[wl - 1] == 0xB4));  /* ش */
        if (is_cl) {
            char stem[96];
            size_t sl = wl - 2;
            memcpy(stem, w, sl);
            stem[sl] = '\0';
            uint8_t sp = 0u;
            if (fa_dict_find_exact_pos(d, stem, &sp) && (sp & (FA_POS_NOUN | FA_POS_ADJ)) && !(sp & FA_POS_VERB)) {
                m = FA_POS_NOUN | FA_POS_ADJ;
            } else if (is_ye && sl >= 4 && (unsigned char)stem[sl - 2] == 0xD8 && (unsigned char)stem[sl - 1] == 0xA7) {
                stem[sl - 2] = '\0';
                if (fa_dict_find_exact_pos(d, stem, &sp) && (sp & (FA_POS_NOUN | FA_POS_ADJ)) && !(sp & FA_POS_VERB)) {
                    m = FA_POS_NOUN | FA_POS_ADJ;
                }
            }
        }
    }
    /* افعال پیشوندی OOV (فراخواندند، برمی‌گردد، درمی‌آورد، فروپاشیدند، بازگرداندند، پدیدآوردند) */
    if (m == 0u && nch >= 5 && d) {
        static const char *const V_PREVERBS[] = {
            "\xD9\xBE\xD8\xAF\xDB\x8C\xD8\xAF", /* پدید */
            "\xD9\x81\xD8\xB1\xD9\x88\xD8\xAF", /* فرود */
            "\xD9\x81\xD8\xB1\xD8\xA7",         /* فرا */
            "\xD9\x81\xD8\xB1\xD9\x88",         /* فرو */
            "\xD8\xA8\xD8\xA7\xD8\xB2",         /* باز */
            "\xD8\xA8\xD8\xB1",                 /* بر */
            "\xD8\xAF\xD8\xB1",                 /* در */
            "\xD9\x88\xD8\xA7",                 /* وا */
            "\xD9\x88\xD8\xB1"                  /* ور */
        };
        for (size_t pi = 0; pi < sizeof(V_PREVERBS) / sizeof(V_PREVERBS[0]); pi++) {
            size_t pl = strlen(V_PREVERBS[pi]);
            if (wl > pl + 3 && memcmp(w, V_PREVERBS[pi], pl) == 0) {
                const char *rest = w + pl;
                uint8_t rp = 0u;
                if (fa_dict_find_exact_pos(d, rest, &rp) && (rp & FA_POS_VERB) != 0u) {
                    m |= FA_POS_VERB;
                    break;
                }
                size_t rl = wl - pl;
                if ((rl >= 6 && memcmp(rest, "\xD9\x85\xDB\x8C", 4) == 0) ||
                    (rl >= 8 && memcmp(rest, "\xD9\x86\xD9\x85\xDB\x8C", 6) == 0)) {
                    m |= FA_POS_VERB;
                    break;
                }
            }
        }
    }
    /* افعال ماضی با شناسه (ـیدی/ـفتی مبهم با صفت نسبی، بقیه صرفاً فعل) */
    if (m == 0u && nch >= 5) {
        static const char *const PAST_YE[] = {
            "\xDB\x8C\xD8\xAF\xDB\x8C", "\xD8\xB4\xD8\xAA\xDB\x8C", "\xD8\xAE\xD8\xAA\xDB\x8C",
            "\xD9\x81\xD8\xAA\xDB\x8C", "\xD8\xB3\xD8\xAA\xDB\x8C"
        };
        static const char *const PAST_SUFS[] = {
            "\xDB\x8C\xD8\xAF\xD9\x85", "\xDB\x8C\xD8\xAF\xDB\x8C\xD9\x85", "\xDB\x8C\xD8\xAF\xDB\x8C\xD8\xAF", "\xDB\x8C\xD8\xAF\xD9\x86\xD8\xAF",
            "\xD8\xB4\xD8\xAA\xD9\x85", "\xD8\xB4\xD8\xAA\xDB\x8C\xD9\x85", "\xD8\xB4\xD8\xAA\xDB\x8C\xD8\xAF", "\xD8\xB4\xD8\xAA\xD9\x86\xD8\xAF",
            "\xD8\xAE\xD8\xAA\xD9\x85", "\xD8\xAE\xD8\xAA\xDB\x8C\xD9\x85", "\xD8\xAE\xD8\xAA\xDB\x8C\xD8\xAF", "\xD8\xAE\xD8\xAA\xD9\x86\xD8\xAF",
            "\xD9\x81\xD8\xAA\xD9\x85", "\xD9\x81\xD8\xAA\xDB\x8C\xD9\x85", "\xD9\x81\xD8\xAA\xDB\x8C\xD8\xAF", "\xD9\x81\xD8\xAA\xD9\x86\xD8\xAF",
            "\xD8\xB3\xD8\xAA\xD9\x85", "\xD8\xB3\xD8\xAA\xDB\x8C\xD9\x85", "\xD8\xB3\xD8\xAA\xDB\x8C\xD8\xAF", "\xD8\xB3\xD8\xAA\xD9\x86\xD8\xAF"
        };
        if (fa_pos_ends_any(w, wl, PAST_YE, sizeof(PAST_YE)/sizeof(PAST_YE[0]))) m |= (FA_POS_NOUN | FA_POS_ADJ | FA_POS_VERB);
        else if (fa_pos_ends_any(w, wl, PAST_SUFS, sizeof(PAST_SUFS)/sizeof(PAST_SUFS[0]))) m |= FA_POS_VERB;
    }
    /* اسم‌های جمع (ـها / ـهای / ـگان / ـیان / ـندگان) */
    if (nch >= 4) {
        static const char *const PL_SUFS[] = {
            "\xD9\x87\xD8\xA7", "\xD9\x87\xD8\xA7\xDB\x8C", "\xD9\x87\xD8\xA7\xDB\x8C\xDB\x8C",
            "\xD9\x87\xD8\xA7\xD9\x85", "\xD9\x87\xD8\xA7\xD8\xAA", "\xD9\x87\xD8\xA7\xD8\xB4",
            "\xD9\x87\xD8\xA7\xD9\x85\xD8\xA7\xD9\x86", "\xD9\x87\xD8\xA7\xDB\x8C\xD9\x85\xD8\xA7\xD9\x86",
            "\xD9\x87\xD8\xA7\xDB\x8C\xD8\xB4", "\xDA\xAF\xD8\xA7\xD9\x86", "\xDB\x8C\xD8\xA7\xD9\x86",
            "\xD9\x86\xD8\xAF\xDA\xAF\xD8\xA7\xD9\x86"
        };
        if (fa_pos_ends_any(w, wl, PL_SUFS, sizeof(PL_SUFS)/sizeof(PL_SUFS[0]))) m |= FA_POS_NOUN;
    }
    if (m == 0u) m = (uint8_t)(FA_POS_NOUN | FA_POS_ADJ | FA_POS_VERB);
    return m;
}

static uint8_t fa_pos_token_mask(const FaDict *d, const char *w) {
    if (!w || !*w || strcmp(w, "<EN>") == 0) return FA_POS_NOUN;
    if (d && d->pos_tbl) {
        uint8_t pos = 0u;
        if (fa_dict_find_exact_pos(d, w, &pos) && pos != 0u) return pos;
        char nozw[96];
        int hz = 0;
        fa_pos_strip_zwnj(w, nozw, sizeof(nozw), &hz);
        if (hz && fa_dict_find_exact_pos(d, nozw, &pos) && pos != 0u) return pos;
        pos = fa_dict_pos(d, w);
        if (pos != 0u) return pos;
    }
    return fa_pos_oov_morph_mask(d, w);
}

static inline void fa_pos_add_feat(const FaPosModel *pm, const char *fstr, int32_t em[8]) {
    uint32_t idx = fa_ez_fnv1a(fstr) & pm->mask;
    const int8_t *row = pm->weights + (size_t)idx * 8u;
    for (int t = 0; t < 8; t++) em[t] += (int32_t)row[t];
}

static void fa_pos_tag_clause(const FaPosModel *pm, const FaDict *d,
                              const char *const *toks, size_t n, uint8_t *out_pos) {
    if (n == 0 || !toks || !out_pos) return;
    uint8_t masks_stack[256];
    uint8_t *masks = (n <= 256) ? masks_stack : (uint8_t *)xmalloc(n);
    for (size_t i = 0; i < n; i++) masks[i] = fa_pos_token_mask(d, toks[i]);

    if (!pm || !pm->loaded) {
        memcpy(out_pos, masks, n);
        if (masks != masks_stack) free(masks);
        return;
    }

    uint8_t bp_stack[256 * 8];
    uint8_t *bp = (n <= 256) ? bp_stack : (uint8_t *)xmalloc(n * 8u);
    int32_t dp_prev[8], dp_cur[8];

    for (size_t i = 0; i < n; i++) {
        const char *w0  = toks[i];
        const char *wm1 = (i >= 1) ? toks[i - 1] : "<BOS>";
        const char *wm2 = (i >= 2) ? toks[i - 2] : "<BOS>";
        const char *wp1 = (i + 1 < n) ? toks[i + 1] : "<EOS>";
        const char *wp2 = (i + 2 < n) ? toks[i + 2] : "<EOS>";

        uint8_t m0  = masks[i];
        uint8_t mm1 = (i >= 1) ? masks[i - 1] : 0u;
        uint8_t mm2 = (i >= 2) ? masks[i - 2] : 0u;
        uint8_t mp1 = (i + 1 < n) ? masks[i + 1] : 0u;
        uint8_t mp2 = (i + 2 < n) ? masks[i + 2] : 0u;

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

        int32_t em[8];
        for (int t = 0; t < 8; t++) em[t] = (int32_t)pm->bias_w[t];

        char fb[192];
        snprintf(fb, sizeof(fb), "w0=%s", w0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "wm1=%s", wm1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "wp1=%s", wp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "wm2=%s", wm2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "wp2=%s", wp2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "w0_wm1=%s|%s", w0, wm1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "w0_wp1=%s|%s", w0, wp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0=%u", (unsigned)m0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mm1=%u", (unsigned)mm1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mp1=%u", (unsigned)mp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mm1_m0=%u_%u", (unsigned)mm1, (unsigned)m0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_mp1=%u_%u", (unsigned)m0, (unsigned)mp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mm1_m0_mp1=%u_%u_%u", (unsigned)mm1, (unsigned)m0, (unsigned)mp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mm2_mm1_m0=%u_%u_%u", (unsigned)mm2, (unsigned)mm1, (unsigned)m0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_mp1_mp2=%u_%u_%u", (unsigned)m0, (unsigned)mp1, (unsigned)mp2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "p2=%s", p2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "p3=%s", p3); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "s1=%s", s1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "s2=%s", s2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "s3=%s", s3); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "s4=%s", s4); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_s2=%u_%s", (unsigned)m0, s2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_s3=%u_%s", (unsigned)m0, s3); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_eos=%u_%d", (unsigned)m0, is_eos); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_bos=%u_%d", (unsigned)m0, is_bos); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_peos=%u_%d", (unsigned)m0, is_peos); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "w0_eos=%s_%d", w0, is_eos); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "w0_bos=%s_%d", w0, is_bos); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "wm1_m0=%s_%u", wm1, (unsigned)m0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "m0_wp1=%u_%s", (unsigned)m0, wp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "s2_mp1=%s_%u", s2, (unsigned)mp1); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "mm1_s2=%u_%s", (unsigned)mm1, s2); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "zw=%d_%u", has_zw, (unsigned)m0); fa_pos_add_feat(pm, fb, em);
        snprintf(fb, sizeof(fb), "en=%d", is_en); fa_pos_add_feat(pm, fb, em);

        uint8_t allow = (m0 == 0u) ? 0xFFu : ((m0 == FA_POS_NOUN) ? (uint8_t)(FA_POS_NOUN | FA_POS_ADJ) : m0);
        const int32_t NEG_INF = -1000000000;

        if (i == 0) {
            for (int t = 0; t < 8; t++) {
                dp_cur[t] = (allow & (1u << t)) ? ((int32_t)pm->init_w[t] + em[t]) : NEG_INF;
                bp[t] = 0u;
            }
        } else {
            for (int t = 0; t < 8; t++) {
                if (!(allow & (1u << t))) {
                    dp_cur[t] = NEG_INF;
                    bp[i * 8u + (size_t)t] = 0u;
                    continue;
                }
                int32_t best_sc = NEG_INF;
                uint8_t best_p  = 0u;
                for (int p = 0; p < 8; p++) {
                    if (dp_prev[p] <= NEG_INF / 2) continue;
                    int32_t sc = dp_prev[p] + (int32_t)pm->trans_w[p * 8 + t];
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_p  = (uint8_t)p;
                    }
                }
                dp_cur[t] = best_sc + em[t];
                bp[i * 8u + (size_t)t] = best_p;
            }
        }
        memcpy(dp_prev, dp_cur, sizeof(dp_prev));
    }

    int best_last = 0;
    for (int t = 1; t < 8; t++) {
        if (dp_prev[t] > dp_prev[best_last]) best_last = t;
    }
    int cur_tag = best_last;
    for (size_t i = n; i > 0; i--) {
        out_pos[i - 1] = (uint8_t)(1u << cur_tag);
        if (i > 1) cur_tag = (int)bp[(i - 1) * 8u + (size_t)cur_tag];
    }

    if (bp != bp_stack) free(bp);
    if (masks != masks_stack) free(masks);
}

typedef struct {
    const char *raw_start;
    const char *raw_end;
    char        w[64];
    int         has_ez;
    int         letters;
    int         is_en;
} FaEzClauseTok;

/* محافظ‌های دقیق ضد کسرهٔ اشتباه برای فعل مرکب و صفت مفعولی (تمام فهرست‌ها از fa_rules.bin خوانده می‌شوند) */
static int fa_ez_is_lv_preverb(const FaG2PRules *rules, const char *w) {
    const char *lst = fa_rules_kv(rules, "sp.ez_lv_preverbs");
    return (lst && *lst && fa_space_list_contains(lst, w)) ? 1 : 0;
}

static int fa_ez_is_past_participle(const FaDict *d, const FaG2PRules *rules, const char *w) {
    if (!w || !*w) return 0;
    size_t wl = strlen(w);
    if (wl < 6 || (unsigned char)w[wl - 2] != 0xD9 || (unsigned char)w[wl - 1] != 0x87) return 0; /* پایان با «ه» */
    uint8_t m = 0u;
    if (d && fa_dict_find_exact_pos(d, w, &m) && (m & FA_POS_VERB) != 0u) return 1;
    static const char *const PART_ENDS[] = {
        "\xDB\x8C\xD8\xAF\xD9\x87", "\xD8\xB4\xD8\xAA\xD9\x87", "\xD8\xAE\xD8\xAA\xD9\x87",
        "\xD9\x81\xD8\xAA\xD9\x87", "\xD8\xB3\xD8\xAA\xD9\x87", "\xD8\xB4\xD8\xAF\xD9\x87",
        "\xDA\xA9\xD8\xB1\xD8\xAF\xD9\x87", "\xD8\xAF\xD8\xA7\xD8\xAF\xD9\x87",
        "\xDA\xAF\xD8\xB1\xD9\x81\xD8\xAA\xD9\x87", "\xDB\x8C\xD8\xA7\xD9\x81\xD8\xAA\xD9\x87"
    };
    if (fa_pos_ends_any(w, wl, PART_ENDS, sizeof(PART_ENDS)/sizeof(PART_ENDS[0]))) return 1;
    const char *parts = fa_rules_kv(rules, "sp.ez_past_participles");
    return (parts && *parts && fa_space_list_contains(parts, w)) ? 1 : 0;
}

static int fa_raw_has_tanvin(const char *s, const char *e) {
    if (!s || !e) return 0;
    for (const unsigned char *p = (const unsigned char *)s; p < (const unsigned char *)e; p++) {
        if (p + 1 < (const unsigned char *)e && p[0] == 0xD9 && p[1] == 0x8B) return 1;
        if (p + 2 < (const unsigned char *)e && p[0] == 0xEE && p[1] == 0x80 && p[2] == 0x83) return 1;
    }
    if ((unsigned char)e[0] == 0xEE && (unsigned char)e[1] == 0x80 && (unsigned char)e[2] == 0x83) return 1;
    return 0;
}

static void fa_ez_flush_clause(FaBuf *out, const FaEzClauseTok *toks, size_t ntok,
                               const FaDict *d, const FaG2PRules *rules,
                               const FaEzafeModel *ez, const FaPosModel *pos,
                               const char *blk_prev, const char *blk_next, const char *blk_w3,
                               const char *sp_mi, size_t mi_len, const char *sp_nemi, size_t nemi_len) {
    if (ntok == 0) return;
    const char *ptrs[256];
    uint8_t cpos[256];
    for (size_t i = 0; i < ntok; i++) ptrs[i] = toks[i].w;
    fa_pos_tag_clause(pos, d, ptrs, ntok, cpos);

    int prev_injected_ez = 0;
    for (size_t i = 0; i < ntok; i++) {
        if (i > 0) {
            fabuf_append_n(out, toks[i - 1].raw_end, (size_t)(toks[i].raw_start - toks[i - 1].raw_end));
        }
        size_t raw_len = (size_t)(toks[i].raw_end - toks[i].raw_start);
        /* ارتقای هوشمند «و» به «va» در دو جایگاه نحوی دقیق:
         *  ۱) پس از فعل صرف‌شده در مرز دو بند (کار کرد و نتیجه گرفت، باران بارید و هوا سرد شد)
         *     به‌جز ترکیب‌های عطفی ثابت (رفت و آمد، گفت و گو، بگو و بخند، آمد و شد، زد و خورد)
         *  ۲) در مرز دو گروه اسمی بلند (۳+ واژه در هر طرف، مثل «رئیس جمهور آمریکا و وزیر خارجه آلمان»)
         *     برای نفس‌گیری طبیعی خبری/کتابی (به‌جز زنجیره‌های عددی و اصطلاحات ثابت) */
        int upgrade_clause_va = 0;
        int upgrade_num_o = 0;
        if (raw_len == 2u &&
            (unsigned char)toks[i].raw_start[0] == 0xD9 &&
            (unsigned char)toks[i].raw_start[1] == 0x88 &&
            i > 0 && i + 1 < ntok) {
            const char *pw = toks[i - 1].w;
            const char *nw = toks[i + 1].w;
            size_t pl = strlen(pw), nl = strlen(nw);
            if (fa_ez_is_num_word(rules, pw) && fa_ez_is_num_word(rules, nw)) {
                upgrade_num_o = 1; /* اعداد نوشتاری مثل «سی و پنج» -> sˈijo pˈandʒ همسان با «۳۵» */
            }
            int is_idiom = upgrade_num_o;
            if (!is_idiom && pl >= 4 && nl >= 4 &&
                (unsigned char)pw[0] == 0xD8 && (unsigned char)pw[1] == 0xA8 &&
                (unsigned char)nw[0] == 0xD8 && (unsigned char)nw[1] == 0xA8) {
                is_idiom = 1; /* بگو و بخند، بگیر و ببند، بزن و بکوب، بده و بستان */
            }
            if (!is_idiom && fa_vav_is_dict_idiom(d, pw, pl, nw, nl)) {
                is_idiom = 1;
            }
            if (!is_idiom) {
                if (toks[i - 1].is_en || toks[i + 1].is_en || (cpos[i - 1] & FA_POS_VERB) != 0u) {
                    upgrade_clause_va = 1;
                } else if (!fa_ez_is_num_word(rules, pw) && !fa_ez_is_num_word(rules, nw)) {
                    size_t lnp = 0, rnp = 0;
                    for (size_t k = i; k > 0; k--) {
                        const char *kw = toks[k - 1].w;
                        uint8_t kp = cpos[k - 1];
                        if ((kp & (FA_POS_VERB | FA_POS_CONJ | FA_POS_PREP)) != 0u ||
                            (kw[0] == '\xD9' && kw[1] == '\x88' && kw[2] == '\0') ||
                            fa_ez_is_num_word(rules, kw)) {
                            break;
                        }
                        lnp++;
                    }
                    for (size_t k = i + 1; k < ntok; k++) {
                        const char *kw = toks[k].w;
                        uint8_t kp = cpos[k];
                        if ((kp & (FA_POS_VERB | FA_POS_CONJ | FA_POS_PREP)) != 0u ||
                            (kw[0] == '\xD9' && kw[1] == '\x88' && kw[2] == '\0') ||
                            fa_ez_is_num_word(rules, kw)) {
                            break;
                        }
                        rnp++;
                    }
                    int has_other_vav = 0;
                    if (lnp >= 2u && rnp >= 2u && (lnp < 3u || rnp < 3u)) {
                        for (size_t k = 0; k < ntok; k++) {
                            if (k != i && toks[k].w[0] == '\xD9' && toks[k].w[1] == '\x88' && toks[k].w[2] == '\0') {
                                has_other_vav = 1;
                                break;
                            }
                        }
                    }
                    if ((lnp >= 3u && rnp >= 3u) || (has_other_vav && lnp >= 2u && rnp >= 2u)) {
                        upgrade_clause_va = 1;
                    }
                }
            }
        }
        if (upgrade_num_o) {
            fabuf_append_n(out, "\xEE\x80\x81", 3);
        } else if (upgrade_clause_va) {
            fabuf_append_n(out, FA_VA_MARK, 3);
        } else {
            fabuf_append_n(out, toks[i].raw_start, raw_len);
        }

        int cur_injected = 0;
        if (i + 1 >= ntok || toks[i].is_en || *(toks[i].raw_end) != ' ') {
            prev_injected_ez = toks[i].has_ez;
            continue;
        }

        const char *w0 = toks[i].w;
        const char *w1 = toks[i + 1].w;
        uint8_t pm1 = (i > 0) ? cpos[i - 1] : 0u;
        uint8_t p0  = cpos[i];
        uint8_t p1  = cpos[i + 1];
        uint8_t p2  = (i + 2 < ntok) ? cpos[i + 2] : 0u;

        /* کسرهٔ اضافهٔ تاریخ و ساعت پس از عدد (چه عددی و چه حروفی):
         *  ۱) عدد روز ماه (۱..۳۱) پیش از نام ماه‌های شمسی/میلادی/قمری (۱۹ دی -> نوزدهِ دی، ۲۲ بهمن -> بیست و دویِ بهمن)
         *  ۲) عدد ساعت (۲..۱۲، یا ۱ در بافت ساعت) پیش از اوقات شبانه‌روز (۸ صبح، ۷ عصر، ۵ غروب، ۱۲ ظهر، ۳ بامداد)
         *  ۳) عدد ساعت پیش از «شب» فقط در بافت ساعت (ساعت ۱۰ شب، از ۹ تا ۱۱ شب؛ نه مدت مثل «سه شب در هتل» یا «سه روز») */
        if (!toks[i].has_ez && !toks[i + 1].is_en) {
            const char *day_nums   = fa_rules_kv(rules, "sp.ez_day_nums");
            const char *clk_nums   = fa_rules_kv(rules, "sp.ez_clock_nums");
            const char *mon_words  = fa_rules_kv(rules, "sp.ez_month_words");
            const char *time_words = fa_rules_kv(rules, "sp.ez_time_words");
            const char *clk_cues   = fa_rules_kv(rules, "sp.ez_clock_cues");
            int force_num_ez = 0;

            if (day_nums && *day_nums && fa_space_list_contains(day_nums, w0) &&
                !(fa_latin_letter_ipa(rules, w0, strlen(w0), NULL, NULL) &&
                  fa_latin_letter_ipa(rules, w1, strlen(w1), NULL, NULL))) {
                int is_big_num = (i >= 2 && toks[i - 1].w[0] == '\xD9' && toks[i - 1].w[1] == '\x88' && toks[i - 1].w[2] == '\0' &&
                                  fa_ez_is_num_word(rules, toks[i - 2].w) &&
                                  !fa_space_list_contains(day_nums, toks[i - 2].w));
                if (!is_big_num && mon_words && *mon_words && fa_space_list_contains(mon_words, w1)) {
                    int tir_blk = 0;
                    if (strcmp(w1, "\xD8\xAA\xDB\x8C\xD8\xB1") == 0 && i + 2 < ntok) {
                        const char *tb = fa_rules_kv(rules, "sp.ez_month_tir_block");
                        if (tb && *tb && fa_space_list_contains(tb, toks[i + 2].w)) tir_blk = 1;
                    }
                    if (!tir_blk) force_num_ez = 1;
                } else {
                    int is_one = (strcmp(w0, "\xDB\x8C\xDA\xA9") == 0);
                    int is_clk_n = (clk_nums && *clk_nums && fa_space_list_contains(clk_nums, w0));
                    int has_clk_ctx = 0;
                    if (clk_cues && *clk_cues) {
                        for (size_t k = (i > 4 ? i - 4 : 0); k < i; k++) {
                            if (fa_space_list_contains(clk_cues, toks[k].w)) { has_clk_ctx = 1; break; }
                        }
                    }
                    if (!has_clk_ctx && i >= 2 &&
                        strcmp(toks[i - 1].w, "\xD8\xAA\xD8\xA7") == 0 &&
                        ((clk_nums && fa_space_list_contains(clk_nums, toks[i - 2].w)) ||
                         strcmp(toks[i - 2].w, "\xDB\x8C\xDA\xA9") == 0)) {
                        has_clk_ctx = 1; /* الگوی بازهٔ ساعتی: «از ۹ تا ۱۱ شب» */
                    }
                    if (!is_big_num && time_words && *time_words && fa_space_list_contains(time_words, w1)) {
                        if (is_clk_n || (is_one && has_clk_ctx)) force_num_ez = 1;
                    } else if (!is_big_num && strcmp(w1, "\xD8\xB4\xD8\xA8") == 0 && (is_clk_n || is_one) && has_clk_ctx) {
                        force_num_ez = 1; /* شب فقط در بافت ساعت */
                    }
                }
            }
            if (force_num_ez) {
                fabuf_append_n(out, FA_EZAFE_MARK, 3);
                prev_injected_ez = 1;
                continue;
            }
        }

        const char *v0 = fa_dict_find(d, w0);
        int t0_ez = 0, t0_adj = 0;
        if (v0) fa_ipa_strip_tags(v0, &t0_ez, &t0_adj);

        int use_v2 = (ez && ez->loaded && ez->version >= 2u);
        int w0_blocked = toks[i].has_ez || (!use_v2 && t0_ez) || toks[i].letters < 2 ||
                         fa_starts_with_mi_zwnj(w0, sp_mi, mi_len, sp_nemi, nemi_len) ||
                         fa_ez_has_indef_or_poss_clitic(d, w0) ||
                         (use_v2 ? (
                             ((p0 & (FA_POS_CONJ | FA_POS_DET | FA_POS_VERB)) != 0u && (p0 & (FA_POS_NOUN | FA_POS_ADJ)) == 0u)
                         ) : (
                             (blk_prev && *blk_prev && fa_space_list_contains(blk_prev, w0)) ||
                             ((p0 & (FA_POS_CONJ | FA_POS_DET | FA_POS_PRON | FA_POS_ADV | FA_POS_PREP)) != 0u) ||
                             ((p0 & FA_POS_VERB) != 0u && (p0 & (FA_POS_NOUN | FA_POS_ADJ)) == 0u)
                         ));
        if (w0_blocked) { prev_injected_ez = toks[i].has_ez; continue; }

        int w1_is_en = toks[i + 1].is_en;
        if (!w1_is_en && toks[i + 1].letters < 2) { prev_injected_ez = 0; continue; }

        /* محافظ کدهای لاتین-عددی، مخفف‌های حروف لاتین (آی دی، سی دی، ال سی دی، دی وی دی، جی دی) و علامت منفی/مثبت */
        if (!w1_is_en) {
            if (fa_ez_is_num_word(rules, w1)) {
                const char *sign_w = fa_rules_kv(rules, "sp.num_sign_words");
                if ((sign_w && *sign_w && fa_space_list_contains(sign_w, w0)) ||
                    fa_latin_letter_ipa(rules, w0, strlen(w0), NULL, NULL)) {
                    prev_injected_ez = 0;
                    continue;
                }
            } else if (fa_latin_letter_ipa(rules, w0, strlen(w0), NULL, NULL) &&
                       fa_latin_letter_ipa(rules, w1, strlen(w1), NULL, NULL)) {
                prev_injected_ez = 0;
                continue;
            }
        }

        /* محافظ عبارات عربی «الـ + الـ» (مثل الحشد الشعبی، الشرق الاوسط): هیچ‌گاه کسرهٔ اضافهٔ فارسی نمی‌گیرند */
        if (!w1_is_en) {
            const char *ar_al = fa_rules_kv(rules, "sp.ar_al");
            size_t ar_al_l = ar_al ? strlen(ar_al) : 0u;
            if (ar_al_l > 0 && strlen(w0) >= ar_al_l + 4u && strlen(w1) >= ar_al_l + 4u &&
                memcmp(w0, ar_al, ar_al_l) == 0 && memcmp(w1, ar_al, ar_al_l) == 0) {
                prev_injected_ez = 0;
                continue;
            }
        }

        /* محافظ شمارنده‌ها و واحدهای اندازه‌گیری پس از عدد پیش از اسم (مثل سه عدد سیب، دو جلد کتاب، پنج نفر دانشجو) */
        if (!w1_is_en && i > 0 && (p1 & FA_POS_NOUN) != 0u && (p1 & FA_POS_ADJ) == 0u &&
            fa_ez_is_num_word(rules, toks[i - 1].w)) {
            const char *cls_w = fa_rules_kv(rules, "sp.ez_num_classifiers");
            if (cls_w && *cls_w && fa_space_list_contains(cls_w, w0)) {
                prev_injected_ez = 0;
                continue;
            }
        }

        const char *v1 = w1_is_en ? NULL : fa_dict_find(d, w1);
        int t1_ez = 0, t1_adj = 0;
        if (v1) fa_ipa_strip_tags(v1, &t1_ez, &t1_adj);

        int w1_blocked = (!w1_is_en) && (
            fa_starts_with_mi_zwnj(w1, sp_mi, mi_len, sp_nemi, nemi_len) ||
            fa_raw_has_tanvin(toks[i + 1].raw_start, toks[i + 1].raw_end) ||
            (use_v2 ? (
                ((p1 & (FA_POS_CONJ | FA_POS_VERB)) != 0u && (p1 & (FA_POS_NOUN | FA_POS_ADJ)) == 0u)
            ) : (
                (blk_next && *blk_next && fa_space_list_contains(blk_next, w1)) ||
                ((p1 & (FA_POS_CONJ | FA_POS_PREP | FA_POS_DET)) != 0u) ||
                ((p1 & FA_POS_VERB) != 0u && (p1 & (FA_POS_NOUN | FA_POS_ADJ)) == 0u) ||
                (!t1_adj && fa_ez_is_past_participle(d, rules, w1))
            ))
        );
        if (w1_blocked) { prev_injected_ez = 0; continue; }

        /* محافظ ۲: واژهٔ OOV (مثل اسامی خاص «ترامپ»، «دونالد»، «پوتین») قبل از اسم نباید کسره بگیرد (فقط در v1) */
        if (!use_v2 && !w1_is_en && v0 == NULL && (p1 & FA_POS_NOUN) && !t1_adj && !(p1 & (FA_POS_ADJ | FA_POS_PRON))) {
            prev_injected_ez = 0;
            continue;
        }

        /* محافظ ۱: اگر جفت «W0 W1» خودش هم‌آیند/بایگرام در دیکشنری است، در v1 کسره تزریق نمی‌شود؛
         * در v2 فقط اگر مدخل یک‌واژه‌ای/ادغام‌شده (بدون فاصله در IPA) باشد مسدود می‌شود تا بایگرام‌های هموگراف کسره بگیرند.
         * همچنین اگر شکل نیم‌فاصله‌دار یا چسبیدهٔ «W0‌W1 / W0W1» در دیکشنری ثبت شده (به‌جز پیشوندهای |ez)
         * یا جزء دوم جزو پسوندهای ترکیبی مقید (sp.ez_compound_tails مثل دیدگی، کننده، گذاری، سوزی، نوردی) باشد، کسره نمی‌گیرد. */
        int is_mw = 0;
        if (!w1_is_en) {
            size_t l0 = strlen(w0), l1 = strlen(w1);
            if (l0 + 4 + l1 < 128) {
                char pair[128];
                memcpy(pair, w0, l0);
                pair[l0] = ' ';
                memcpy(pair + l0 + 1, w1, l1 + 1);
                const char *mv = fa_dict_find(d, pair);
                if (mv != NULL) {
                    if (!use_v2) {
                        is_mw = 1;
                    } else {
                        size_t mv_len = fa_ipa_strip_ez(mv, NULL);
                        if (memchr(mv, ' ', mv_len) == NULL) is_mw = 1;
                    }
                }
                if (!is_mw && !t0_ez && (p0 & (FA_POS_PREP | FA_POS_CONJ | FA_POS_DET | FA_POS_PRON)) == 0u) {
                    char zw_pair[128], jn_pair[128];
                    memcpy(zw_pair, w0, l0);
                    zw_pair[l0] = '\xE2'; zw_pair[l0 + 1] = '\x80'; zw_pair[l0 + 2] = '\x8C';
                    memcpy(zw_pair + l0 + 3, w1, l1 + 1);
                    memcpy(jn_pair, w0, l0);
                    memcpy(jn_pair + l0, w1, l1 + 1);
                    if (fa_dict_find(d, zw_pair) != NULL || fa_dict_find(d, jn_pair) != NULL) {
                        is_mw = 1;
                    }
                }
            }
            if (!is_mw && !t0_ez && (p0 & (FA_POS_PREP | FA_POS_CONJ | FA_POS_DET | FA_POS_PRON)) == 0u) {
                const char *ctails = fa_rules_kv(rules, "sp.ez_compound_tails");
                if (ctails && *ctails && fa_space_list_contains(ctails, w1)) {
                    is_mw = 1;
                }
            }
        }
        if (is_mw) { prev_injected_ez = 0; continue; }

        const char *w2 = (i + 2 < ntok) ? toks[i + 2].w : "<EOS>";
        int w2_is_copula_block = 0;
        int w2_is_num_sign_block = 0;
        int w2_is_verb = (i + 2 < ntok && !toks[i + 2].is_en) &&
                         ((p2 & FA_POS_VERB) != 0u || fa_starts_with_mi_zwnj(w2, sp_mi, mi_len, sp_nemi, nemi_len));
        if (i + 2 < ntok && !toks[i + 2].is_en) {
            if (fa_starts_with_mi_zwnj(w2, sp_mi, mi_len, sp_nemi, nemi_len) ||
                (blk_w3 && *blk_w3 && fa_space_list_contains(blk_w3, w2))) {
                w2_is_copula_block = 1;
            } else if (!w1_is_en && fa_ez_is_num_word(rules, w2)) {
                const char *sign_w = fa_rules_kv(rules, "sp.num_sign_words");
                if (sign_w && *sign_w && fa_space_list_contains(sign_w, w1)) {
                    w2_is_num_sign_block = 1;
                }
            }
        }
        if (w2_is_num_sign_block) { prev_injected_ez = 0; continue; }

        /* محافظ صفت مفعولی + فعل کمکی (ماضی نقلی/بعید/مجهول مثل شکست خورده است، انجام شده بود، آغاز کرده است):
         * هیچ واژه‌ای پیش از فعل مرکب ماضی نقلی/مجهول کسرهٔ اضافه نمی‌گیرد */
        if (use_v2 && !w1_is_en && !t1_adj && (w2_is_copula_block || w2_is_verb) &&
            fa_ez_is_past_participle(d, rules, w1)) {
            prev_injected_ez = 0;
            continue;
        }

        /* محافظ ۳: پیش‌فعل فعل مرکب + فعل صرف‌شده (داده از sp.ez_lv_preverbs در fa_rules.bin)
         * در v2 برای جلوگیری از مسدودسازی «در حالِ حرکت است / روشِ زندگی کردن»، صرفاً وقتی فعلِ w2
         * غیرربطی (خارج از sp.ez_copula_simple) و غیرمصدر (مختوم به «دن/تن» نباشد) باشد اعمال می‌شود */
        if (!w1_is_en && i + 2 < ntok && !toks[i + 2].is_en && fa_ez_is_lv_preverb(rules, w1)) {
            uint8_t dpos2 = fa_dict_pos(d, w2);
            int w2_pure_v = ((dpos2 & FA_POS_VERB) != 0u && (dpos2 & (FA_POS_NOUN | FA_POS_ADJ)) == 0u);
            int w2_can_verb = w2_is_verb || w2_pure_v || ((!pos || !pos->loaded) && (dpos2 & FA_POS_VERB) != 0u);
            int apply_g3 = (!use_v2 && w2_is_verb);
            if (use_v2 && w2_can_verb && !t0_ez) {
                size_t w2l = strlen(w2);
                int w2_inf = (w2l >= 6u &&
                              (unsigned char)w2[w2l - 2] == 0xD9 && (unsigned char)w2[w2l - 1] == 0x86 &&
                              (unsigned char)w2[w2l - 4] == 0xD8 &&
                              ((unsigned char)w2[w2l - 3] == 0xAF || (unsigned char)w2[w2l - 3] == 0xAA));
                const char *cop_s = fa_rules_kv(rules, "sp.ez_copula_simple");
                int w2_cop = (cop_s && *cop_s && fa_space_list_contains(cop_s, w2));
                if (!w2_inf && !w2_cop) apply_g3 = 1;
            }
            if (apply_g3) {
                prev_injected_ez = 0;
                continue;
            }
        }

        /* محافظ ۴: جلوگیری از زنجیرهٔ بی‌رویهٔ اسم+اسم پس از گروه حرف‌اضافه (فقط در v1) */
        if (!use_v2 && !w1_is_en && prev_injected_ez && (p1 & FA_POS_NOUN) && !t1_adj && !(p1 & (FA_POS_ADJ | FA_POS_PRON)) &&
            i >= 2 && (cpos[i - 2] & FA_POS_PREP)) {
            prev_injected_ez = 0;
            continue;
        }

        int inject = 0;
        if (use_v2 && !w1_is_en) {
            /* محافظ صفت مسندی در آغاز بند: «[این/آن] اسم + صفت + است/نیست/بود/شد» (مثل این ماشین سریع است، زمین تخت نیست) */
            int w1_can_adj = ((p1 & FA_POS_ADJ) != 0u) || ((fa_dict_pos(d, w1) & FA_POS_ADJ) != 0u);
            int at_clause_subj = (i == 0) || (i == 1 && (pm1 & FA_POS_DET) != 0u);
            int cop_at_end = (i + 3 >= ntok) || ((cpos[i + 3] & FA_POS_CONJ) != 0u);
            int pred_adj_v2 = at_clause_subj && cop_at_end && w2_is_copula_block && w1_can_adj &&
                              !t0_ez && !fa_ez_has_indef_or_poss_clitic(d, w1);
            if (!pred_adj_v2) {
                const char *wm1_s = (i > 0) ? toks[i - 1].w : "<BOS>";
                inject = fa_ezafe_model_predict(ez, wm1_s, w0, w1, w2,
                                                pm1, p0, p1, p2,
                                                t0_ez, t0_adj, t1_ez, t1_adj,
                                                prev_injected_ez);
            }
        } else if (t1_adj && !w2_is_copula_block) {
            inject = 1;
        } else if (!w1_is_en && ez && ez->loaded) {
            int pred_adj_block = (((p1 & FA_POS_ADJ) != 0u) && ((p1 & FA_POS_NOUN) == 0u) && w2_is_copula_block);
            if (!pred_adj_block) {
                const char *wm1_s = (i > 0) ? toks[i - 1].w : "<BOS>";
                inject = fa_ezafe_model_predict(ez, wm1_s, w0, w1, w2,
                                                pm1, p0, p1, p2,
                                                t0_ez, t0_adj, t1_ez, t1_adj,
                                                prev_injected_ez);
            }
        } else if (!w1_is_en) {
            if ((p0 & FA_POS_NOUN) && (p1 & FA_POS_PRON)) inject = 1;
            else if ((pm1 & FA_POS_PREP) && (p0 & FA_POS_NOUN) && (p1 & FA_POS_NOUN) && !(p1 & FA_POS_VERB)) inject = 1;
            else if ((p0 & FA_POS_NOUN) && (p1 & FA_POS_ADJ) && !(p1 & FA_POS_NOUN) && !w2_is_copula_block) inject = 1;
        }
        if (inject) {
            fabuf_append_n(out, FA_EZAFE_MARK, 3);
            cur_injected = 1;
        }
        prev_injected_ez = cur_injected;
    }
}

static char *fa_inject_ezafe_ex(const char *marked, const FaDict *d,
                                const FaG2PRules *rules, const FaEzafeModel *ez,
                                const FaPosModel *pos) {
    if (!marked || !d || !rules || !rules->loaded) return xstrdup(marked ? marked : "");
    const char *blk_prev = fa_rules_kv(rules, "sp.ezafe_block_prev");
    const char *blk_next = fa_rules_kv(rules, "sp.ezafe_block_next");
    const char *blk_w3   = fa_rules_kv(rules, "sp.ezafe_adj_block_w3");
    const char *sp_mi    = fa_rules_kv(rules, "sp.mi");
    const char *sp_nemi  = fa_rules_kv(rules, "sp.nemi");
    size_t mi_len   = strlen(sp_mi);
    size_t nemi_len = strlen(sp_nemi);

    FaBuf out;
    fabuf_init(&out, strlen(marked) + 96);

    FaEzClauseTok toks[256];
    size_t ntok = 0;

    const char *p = marked;
    while (*p) {
        if (*p == ' ') {
            if (ntok == 0) fabuf_putc(&out, *p);
            p++;
            continue;
        }
        unsigned cur_cp = 0;
        const char *cur_nx = utf8_next(p, &cur_cp);
        if (fa_is_punct_cp(cur_cp) || is_piper_punct((char)*p)) {
            if (ntok > 0) {
                fa_ez_flush_clause(&out, toks, ntok, d, rules, ez, pos,
                                   blk_prev, blk_next, blk_w3, sp_mi, mi_len, sp_nemi, nemi_len);
                fabuf_append_n(&out, toks[ntok - 1].raw_end, (size_t)(p - toks[ntok - 1].raw_end));
                ntok = 0;
            }
            fabuf_append_n(&out, p, (size_t)(cur_nx - p));
            p = cur_nx;
            continue;
        }

        if (ntok >= 256) {
            fa_ez_flush_clause(&out, toks, ntok, d, rules, ez, pos,
                               blk_prev, blk_next, blk_w3, sp_mi, mi_len, sp_nemi, nemi_len);
            fabuf_append_n(&out, toks[ntok - 1].raw_end, (size_t)(p - toks[ntok - 1].raw_end));
            ntok = 0;
        }

        if (cur_cp == 0xE009u) {
            toks[ntok].raw_start = p;
            toks[ntok].raw_end   = cur_nx;
            strcpy(toks[ntok].w, "<EN>");
            toks[ntok].has_ez  = 0;
            toks[ntok].letters = 2;
            toks[ntok].is_en   = 1;
            ntok++;
            p = cur_nx;
            continue;
        }
        if (cur_cp == 0xE002u) {
            /* نشانگر عدد «۹» (نُه): به‌عنوان توکن «نه» در بافت حفظ شود تا ۹ دی / ۲۹ بهمن / ساعت ۹ شب / از ۹ تا ۱۱ شب کسره بگیرند */
            toks[ntok].raw_start = p;
            toks[ntok].raw_end   = cur_nx;
            strcpy(toks[ntok].w, "\xD9\x86\xD9\x87");
            toks[ntok].has_ez  = 0;
            toks[ntok].letters = 2;
            toks[ntok].is_en   = 0;
            ntok++;
            p = cur_nx;
            continue;
        }
        if (cur_cp == 0xE006u || cur_cp == 0xE001u) {
            /* نشانگر «و» عطفی (FA_VA_MARK / 0xE001): به‌عنوان توکن «و» (CONJ) در بافت حفظ شود */
            toks[ntok].raw_start = p;
            toks[ntok].raw_end   = cur_nx;
            strcpy(toks[ntok].w, "\xD9\x88");
            toks[ntok].has_ez  = 0;
            toks[ntok].letters = 1;
            toks[ntok].is_en   = 0;
            ntok++;
            p = cur_nx;
            continue;
        }

        char w0[64];
        const char *w0_end = NULL;
        int w0_has_ez = 0, w0_letters = 0;
        if (!fa_read_clean_token(p, w0, sizeof(w0), &w0_end, &w0_has_ez, &w0_letters)) {
            if (ntok > 0) {
                fa_ez_flush_clause(&out, toks, ntok, d, rules, ez, pos,
                                   blk_prev, blk_next, blk_w3, sp_mi, mi_len, sp_nemi, nemi_len);
                fabuf_append_n(&out, toks[ntok - 1].raw_end, (size_t)(p - toks[ntok - 1].raw_end));
                ntok = 0;
            }
            fabuf_append_n(&out, p, (size_t)(cur_nx - p));
            p = cur_nx;
            continue;
        }

        toks[ntok].raw_start = p;
        toks[ntok].raw_end   = w0_end;
        strcpy(toks[ntok].w, w0);
        toks[ntok].has_ez  = w0_has_ez;
        toks[ntok].letters = w0_letters;
        toks[ntok].is_en   = 0;
        ntok++;
        p = w0_end;
    }

    if (ntok > 0) {
        fa_ez_flush_clause(&out, toks, ntok, d, rules, ez, pos,
                           blk_prev, blk_next, blk_w3, sp_mi, mi_len, sp_nemi, nemi_len);
        fabuf_append_n(&out, toks[ntok - 1].raw_end, (size_t)(p - toks[ntok - 1].raw_end));
    }
    return out.data;
}

static inline char *fa_inject_adj_ezafe(const char *marked, const FaDict *d, const FaG2PRules *rules) {
    return fa_inject_ezafe_ex(marked, d, rules, NULL, NULL);
}

/* ============================================================================
 * Standard Language-Tagged G2P Stream API (FA / EN / PUNCT)
 * - Persian tokens -> Standard Persian IPA
 * - English tokens -> Standard US English IPA (via latin_dic.bin + abb A..Z + fa_en_rule_ipa)
 * - Model-specific adaptation (e.g. EN IPA -> Persian Piper phonemes) belongs in fa_tts.c
 * ============================================================================ */

#define FA_EN_MARK "\xEE\x80\x89" /* U+E009 placeholder for English spans */

typedef enum {
    FA_LANG_FA    = 0,
    FA_LANG_EN    = 1,
    FA_LANG_PUNCT = 2
} FaLangTag;

typedef void (*FaG2PEmitFn)(FaLangTag lang, const char *ipa, size_t len, void *user);

/* English G2P (en_g2p_token_to_ipa, en_g2p_rule_ipa, en_g2p_spell_ipa) is provided by en_g2p.h */

static inline int fa_span_has_persian_letter(const char *s, size_t len) {
    const char *p = s, *end = s + len;
    while (p < end) {
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx > end) break;
        if (fa_wf_is_letter(cp)) return 1;
        p = nx;
    }
    return 0;
}

static inline int fa_span_has_ascii_letter(const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (fa_ascii_alpha((unsigned char)s[i])) return 1;
    }
    return 0;
}

/* پیش‌پردازش هوشمند اعداد در بندهای کاملاً انگلیسی و حفظ توکن‌های فنی (C++, C#, F#, .NET) */
static inline char *fa_stream_pre_en_clauses(const char *raw_text) {
    size_t n = strlen(raw_text);
    FaBuf out;
    fabuf_init(&out, n * 2 + 32);
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        while (i < n && raw_text[i] != '\n' && raw_text[i] != '\r') i++;
        size_t len = i - start;
        if (len > 0) {
            int has_fa = fa_span_has_persian_letter(raw_text + start, len);
            int has_en = fa_span_has_ascii_letter(raw_text + start, len);
            if (!has_fa && has_en) {
                char *seg = (char *)xmalloc(len + 1);
                memcpy(seg, raw_text + start, len);
                seg[len] = '\0';
                char *exp = en_g2p_expand_text(seg);
                fabuf_append(&out, exp);
                free(exp);
                free(seg);
            } else {
                fabuf_append_n(&out, raw_text + start, len);
            }
        }
        while (i < n && (raw_text[i] == '\n' || raw_text[i] == '\r')) {
            fabuf_putc(&out, raw_text[i++]);
        }
    }
    return out.data;
}

static inline int fa_g2p_stream(const FaG2P *g2p, const char *raw_text, FaG2PEmitFn emit, void *user) {
    if (!g2p || !g2p->loaded || !raw_text || !emit) return -1;

    char *en_pre = fa_stream_pre_en_clauses(raw_text);

    /* حفاظت از توکن‌های فنی C++, C#, F#, .NET پیش از نمادزدایی فارسی */
    FaBuf shielded;
    fabuf_init(&shielded, strlen(en_pre) * 2 + 32);
    char **tech_toks = NULL;
    size_t n_tech = 0, cap_tech = 0;
    {
        const char *s = en_pre;
        size_t slen = strlen(s);
        for (size_t i = 0; i < slen; ) {
            const char *matched_tech = NULL;
            size_t mlen = 0;
            int prev_ok = (i == 0 || !fa_ascii_alpha((unsigned char)s[i - 1]));
            if (prev_ok && (s[i] == 'C' || s[i] == 'c') && i + 3 <= slen &&
                s[i + 1] == '+' && s[i + 2] == '+' &&
                (i + 3 == slen || !fa_ascii_alpha((unsigned char)s[i + 3]))) {
                matched_tech = "C++"; mlen = 3;
            } else if (prev_ok && (s[i] == 'C' || s[i] == 'c') && i + 2 <= slen &&
                       s[i + 1] == '#' &&
                       (i + 2 == slen || !fa_ascii_alpha((unsigned char)s[i + 2]))) {
                matched_tech = "C#"; mlen = 2;
            } else if (prev_ok && (s[i] == 'F' || s[i] == 'f') && i + 2 <= slen &&
                       s[i + 1] == '#' &&
                       (i + 2 == slen || !fa_ascii_alpha((unsigned char)s[i + 2]))) {
                matched_tech = "F#"; mlen = 2;
            } else if (prev_ok && s[i] == '.' && i + 4 <= slen &&
                       memcmp(s + i, ".NET", 4) == 0 &&
                       (i + 4 == slen || !fa_ascii_alpha((unsigned char)s[i + 4]))) {
                matched_tech = ".NET"; mlen = 4;
            }
            if (matched_tech) {
                if (n_tech >= cap_tech) {
                    cap_tech = cap_tech ? cap_tech * 2 : 8;
                    tech_toks = (char **)realloc(tech_toks, cap_tech * sizeof(char *));
                    if (!tech_toks) { fprintf(stderr, "OOM\n"); exit(1); }
                }
                tech_toks[n_tech++] = xstrdup(matched_tech);
                if (shielded.len > 0 && shielded.data[shielded.len - 1] != ' ') fabuf_putc(&shielded, ' ');
                fabuf_append_n(&shielded, "\xEE\x80\x8A", 3); /* U+E00A temporary tech placeholder */
                fabuf_putc(&shielded, ' ');
                i += mlen;
                continue;
            }
            fabuf_putc(&shielded, s[i++]);
        }
    }
    free(en_pre);

    FaBuf pre;
    fabuf_init(&pre, shielded.len * 2 + 32);
    fabuf_append(&pre, shielded.data);
    fabuf_free(&shielded);

    fa_clean_persian(&pre, &g2p->rules);
    fa_normalize_symbols(&pre, &g2p->rules);
    fa_transform_roman_numerals(&pre, &g2p->rules);
    fa_fold_latin(&pre);
    fa_replace_inplace(&pre, "\xE2\x80\x99", "'");

    char **en_tokens = NULL;
    uint32_t *en_span = NULL;
    size_t n_en = 0, cap_en = 0;
    uint32_t cur_span = 0;
    int saw_en_in_span = 0;
    size_t tech_idx = 0;
    FaBuf ph;
    fabuf_init(&ph, pre.len + 32);

    const char *s = pre.data;
    size_t slen = strlen(s);
    size_t i = 0;
    while (i < slen) {
        unsigned char c = (unsigned char)s[i];
        if (i + 3 <= slen && c == 0xEE && (unsigned char)s[i + 1] == 0x80 && (unsigned char)s[i + 2] == 0x8A) {
            if (tech_idx < n_tech) {
                if (n_en >= cap_en) {
                    cap_en = cap_en ? cap_en * 2 : 16;
                    en_tokens = (char **)realloc(en_tokens, cap_en * sizeof(char *));
                    en_span   = (uint32_t *)realloc(en_span, cap_en * sizeof(uint32_t));
                    if (!en_tokens || !en_span) { fprintf(stderr, "OOM\n"); exit(1); }
                }
                en_tokens[n_en] = tech_toks[tech_idx++];
                en_span[n_en++] = cur_span;
                saw_en_in_span = 1;
                if (ph.len > 0 && ph.data[ph.len - 1] != ' ') fabuf_putc(&ph, ' ');
                fabuf_append_n(&ph, FA_EN_MARK, 3);
                fabuf_putc(&ph, ' ');
            }
            i += 3;
            continue;
        }
        if (fa_ascii_alpha(c)) {
            size_t start = i;
            i++;
            while (i < slen && (fa_ascii_alpha((unsigned char)s[i]) ||
                   (s[i] == '\'' && i + 1 < slen && fa_ascii_alpha((unsigned char)s[i + 1])))) {
                i++;
            }
            size_t tlen = i - start;
            if (n_en >= cap_en) {
                cap_en = cap_en ? cap_en * 2 : 16;
                en_tokens = (char **)realloc(en_tokens, cap_en * sizeof(char *));
                en_span   = (uint32_t *)realloc(en_span, cap_en * sizeof(uint32_t));
                if (!en_tokens || !en_span) { fprintf(stderr, "OOM\n"); exit(1); }
            }
            char *tok = (char *)xmalloc(tlen + 1);
            memcpy(tok, s + start, tlen);
            tok[tlen] = '\0';
            en_tokens[n_en] = tok;
            en_span[n_en++] = cur_span;
            saw_en_in_span = 1;

            if (ph.len > 0 && ph.data[ph.len - 1] != ' ') fabuf_putc(&ph, ' ');
            fabuf_append_n(&ph, FA_EN_MARK, 3);
            fabuf_putc(&ph, ' ');
        } else {
            /* هرگاه میان واژه‌های انگلیسی حرف فارسی یا علامت سجاوندی آمد، بازهٔ بافت انگلیسی را جدا کن */
            unsigned cp = 0;
            const char *nx = utf8_next(s + i, &cp);
            size_t cl = (size_t)(nx - (s + i));
            if (saw_en_in_span && (fa_wf_is_letter(cp) || fa_is_punct_cp(cp) || is_piper_punct((char)c))) {
                cur_span++;
                saw_en_in_span = 0;
            }
            fabuf_append_n(&ph, s + i, cl);
            i += cl;
        }
    }
    while (tech_idx < n_tech) free(tech_toks[tech_idx++]);
    free(tech_toks);
    fabuf_free(&pre);

    /* دیگر fa_clean_persian/fa_normalize_symbols دوباره اجرا نمی‌شود (فقط نهایی‌سازی UTF-32) */
    char *norm_text = fa_normalize_finalize_u32(ph.data, &g2p->fa_dict, &g2p->rules);
    fabuf_free(&ph);
    const FaPosModel *use_pos = g2p->pos.loaded ? &g2p->pos : NULL;
    char *marked    = fa_mark_ezafe_kasra(norm_text);
    char *adj_mark  = fa_inject_ezafe_ex(marked, &g2p->fa_dict, &g2p->rules,
                                         g2p->ezafe.loaded ? &g2p->ezafe : NULL,
                                         use_pos);
    char *piper_ipa = text_to_ipa_piper_ex(adj_mark, &g2p->fa_dict, &g2p->rules, &g2p->homograph, use_pos);
    char *raw_ipa   = fa_resolve_ezafe_marks(piper_ipa);
    const char *va_s = fa_rules_kv(&g2p->rules, "sp.va_ipa");
    char *va_ipa    = replace_all(raw_ipa, FA_VA_MARK, (va_s && *va_s) ? va_s : "va");
    char *fa_ipa    = fa_apply_post_replacements(&g2p->rules, va_ipa);
    free(va_ipa);
    free(raw_ipa);
    free(piper_ipa);
    free(adj_mark);
    free(marked);
    free(norm_text);

    size_t en_idx = 0;
    const char *p = fa_ipa;
    const char *seg_start = p;
    while (*p) {
        if ((unsigned char)p[0] == 0xEE && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x89) {
            const char *a = seg_start, *b = p;
            while (a < b && *a == ' ') a++;
            while (b > a && b[-1] == ' ') b--;
            if (b > a) emit(FA_LANG_FA, a, (size_t)(b - a), user);

            if (en_idx < n_en) {
                /* محدودهٔ پیوستهٔ همین بازهٔ انگلیسی برای جلوگیری از نشت بافت بین جملات یا بین کلمات فارسی */
                uint32_t sp_id = en_span[en_idx];
                size_t sp_lo = en_idx, sp_hi = en_idx;
                while (sp_lo > 0 && en_span[sp_lo - 1] == sp_id) sp_lo--;
                while (sp_hi + 1 < n_en && en_span[sp_hi + 1] == sp_id) sp_hi++;
                size_t sp_len = sp_hi - sp_lo + 1;

                /* Check if next token is immediately another U+E009 in same span for English bigram */
                const char *look = p + 3;
                while (*look == ' ') look++;
                int next_is_en = ((unsigned char)look[0] == 0xEE && (unsigned char)look[1] == 0x80 && (unsigned char)look[2] == 0x89);
                const char *bg = (next_is_en && en_idx + 1 <= sp_hi)
                                 ? en_g2p_find_bigram(&g2p->en_g2p, en_tokens[en_idx], en_tokens[en_idx + 1])
                                 : NULL;
                if (bg) {
                    emit(FA_LANG_EN, bg, strlen(bg), user);
                    en_idx += 2;
                    p = look + 3;
                    seg_start = p;
                    continue;
                }
                char *en_ipa = en_g2p_token_to_ipa_ctx(&g2p->en_g2p, en_tokens[en_idx],
                                                       (const char *const *)(en_tokens + sp_lo),
                                                       sp_len, en_idx - sp_lo, 1);
                en_idx++;
                if (en_ipa && *en_ipa) {
                    emit(FA_LANG_EN, en_ipa, strlen(en_ipa), user);
                }
                free(en_ipa);
            }
            p += 3;
            seg_start = p;
        } else if (is_piper_punct(*p)) {
            const char *a = seg_start, *b = p;
            while (a < b && *a == ' ') a++;
            while (b > a && b[-1] == ' ') b--;
            if (b > a) emit(FA_LANG_FA, a, (size_t)(b - a), user);
            emit(FA_LANG_PUNCT, p, 1, user);
            p++;
            seg_start = p;
        } else {
            p++;
        }
    }
    if (seg_start < p) {
        const char *a = seg_start, *b = p;
        while (a < b && *a == ' ') a++;
        while (b > a && b[-1] == ' ') b--;
        if (b > a) emit(FA_LANG_FA, a, (size_t)(b - a), user);
    }

    free(fa_ipa);
    free(en_span);
    for (size_t k = 0; k < n_en; k++) free(en_tokens[k]);
    free(en_tokens);
    return 0;
}


static inline void fa_g2p_concat_cb(FaLangTag lang, const char *ipa, size_t len, void *user) {
    StrBuf *dst = (StrBuf *)user;
    if (lang == FA_LANG_PUNCT && len > 0) {
        sb_append_punct(dst, ipa[0]);
    } else if (len > 0) {
        char *tmp = (char *)xmalloc(len + 1);
        memcpy(tmp, ipa, len);
        tmp[len] = '\0';
        sb_append_clean_ipa(dst, tmp);
        free(tmp);
    }
}

static inline char *fa_g2p_text_to_ipa(const FaG2P *g2p, const char *raw_text) {
    if (!g2p || !g2p->loaded || !raw_text) return xstrdup("");
    StrBuf out;
    sb_init(&out, 256);
    fa_g2p_stream(g2p, raw_text, fa_g2p_concat_cb, &out);
    return out.data;
}
