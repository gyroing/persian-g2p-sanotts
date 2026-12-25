/* en_g2p.h -- Standalone Zero-Dependency Standard US English IPA G2P (Pure C99)
 * Symmetric 3-binary RAM-executable architecture (mirrors Persian fa_g2p.h):
 *   en_dic.bin       (LDIC v1: abb A..Z + exact acronyms + lower delta + merged bigrams)
 *   en_homograph.bin (EHOM v1: English heteronyms + PoS/semantic cue sets)
 *   en_rules.bin     (ERUL v1: data-driven initials, suffixes, multigraphs)
 *
 * Includes phonological morphological stemming (inflections/derivations/prefixes)
 * on top of en_dic.bin + context-aware English phonics engine reading ERUL v1.
 * Zero dependency on fa_g2p.h / fa_homograph.h.
 */
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Internal helpers ---- */

static inline uint32_t en_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint16_t en_rd_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline void *en_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "fatal: en_g2p malloc(%zu) failed\n", n);
        exit(1);
    }
    return p;
}

static inline char *en_xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)en_xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static inline int en_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static inline int en_is_vowel_ch(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

static inline int en_is_strict_vowel(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

static inline char *en_lower_dup(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)en_xmalloc(n + 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        out[i] = (char)((c >= 'A' && c <= 'Z') ? (c + 32) : c);
    }
    out[n] = '\0';
    return out;
}

static inline char *en_strip_apos(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)en_xmalloc(n + 1);
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] != '\'') out[k++] = s[i];
    }
    out[k] = '\0';
    return out;
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} EnBuf;

static inline void enbuf_init(EnBuf *b, size_t cap) {
    if (cap < 32) cap = 32;
    b->data = (char *)en_xmalloc(cap);
    b->data[0] = '\0';
    b->len = 0;
    b->cap = cap;
}

static inline void enbuf_grow(EnBuf *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return;
    while (b->len + add + 1 > b->cap) b->cap *= 2;
    b->data = (char *)realloc(b->data, b->cap);
    if (!b->data) {
        fprintf(stderr, "fatal: en_g2p realloc failed\n");
        exit(1);
    }
}

static inline void enbuf_putc(EnBuf *b, char c) {
    enbuf_grow(b, 1);
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

static inline void enbuf_append(EnBuf *b, const char *s) {
    if (!s || !*s) return;
    size_t n = strlen(s);
    enbuf_grow(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static inline void enbuf_free(EnBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

/* ---- Phonological helpers for English allomorphs (-ed, -s/-es) ---- */

static inline int en_ipa_ends_with_bytes(const char *ipa, size_t len, const char *suf, size_t slen) {
    return len >= slen && memcmp(ipa + len - slen, suf, slen) == 0;
}

static inline int en_ipa_ends_td(const char *ipa) {
    size_t n = strlen(ipa);
    if (n == 0) return 0;
    char c = ipa[n - 1];
    return c == 't' || c == 'd';
}

static inline int en_ipa_ends_sibilant(const char *ipa) {
    size_t n = strlen(ipa);
    if (n == 0) return 0;
    char c = ipa[n - 1];
    if (c == 's' || c == 'z') return 1;
    /* ʃ = CA 83, ʒ = CA 92 */
    if (en_ipa_ends_with_bytes(ipa, n, "\xCA\x83", 2)) return 1;
    if (en_ipa_ends_with_bytes(ipa, n, "\xCA\x92", 2)) return 1;
    return 0;
}

static inline int en_ipa_ends_voiceless(const char *ipa) {
    size_t n = strlen(ipa);
    if (n == 0) return 0;
    char c = ipa[n - 1];
    if (c == 'p' || c == 'k' || c == 'f' || c == 's' || c == 't') return 1;
    /* θ = CE B8, ʃ = CA 83 */
    if (en_ipa_ends_with_bytes(ipa, n, "\xCE\xB8", 2)) return 1;
    if (en_ipa_ends_with_bytes(ipa, n, "\xCA\x83", 2)) return 1;
    return 0;
}

static inline const char *en_ed_allomorph(const char *stem_ipa) {
    if (en_ipa_ends_td(stem_ipa)) return "\xC9\xAA" "d";      /* ɪd */
    if (en_ipa_ends_voiceless(stem_ipa)) return "t";
    return "d";
}

static inline const char *en_s_allomorph(const char *stem_ipa) {
    if (en_ipa_ends_sibilant(stem_ipa)) return "\xC9\xAA" "z"; /* ɪz */
    if (en_ipa_ends_voiceless(stem_ipa)) return "s";
    return "z";
}

/* Concatenate stem IPA + suffix IPA, deduplicating identical boundary consonant (e.g. ɫ+ɫ -> ɫ) */
static inline char *en_concat_ipa_dedup(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la >= 2 && lb >= 2 && (unsigned char)a[la - 2] == 0xC9 && (unsigned char)a[la - 1] == 0xAB &&
        (unsigned char)b[0] == 0xC9 && (unsigned char)b[1] == 0xAB) {
        b += 2; lb -= 2; /* ɫ + ɫ -> ɫ */
    } else if (la >= 1 && lb >= 1 && a[la - 1] == b[0] &&
               (b[0] == 's' || b[0] == 'z' || b[0] == 't' || b[0] == 'd' ||
                b[0] == 'n' || b[0] == 'm' || b[0] == 'k' || b[0] == 'p')) {
        b += 1; lb -= 1;
    }
    char *out = (char *)en_xmalloc(la + lb + 1);
    memcpy(out, a, la);
    memcpy(out + la, b, lb + 1);
    return out;
}

/* ---- 1. Pure English Dictionary (LDIC v1) ---- */

typedef struct {
    uint32_t       n_exact;
    uint32_t       n_lower;
    uint32_t       pool_size;
    const uint8_t *exact_tbl;
    const uint8_t *lower_tbl;
    const char    *pool;
    int            loaded;
} EnDict;

typedef EnDict FaLatinDict;

static inline int en_dict_init(EnDict *d, const uint8_t *buf, size_t sz) {
    memset(d, 0, sizeof(*d));
    if (!buf || sz < 20) return -1;
    if (memcmp(buf, "LDIC", 4) != 0) return -2;
    if (en_rd_u32_le(buf + 4) != 1u) return -3;

    d->n_exact   = en_rd_u32_le(buf + 8);
    d->n_lower   = en_rd_u32_le(buf + 12);
    d->pool_size = en_rd_u32_le(buf + 16);

    size_t ex_b = (size_t)d->n_exact * 8u;
    size_t lo_b = (size_t)d->n_lower * 8u;
    if (20u + ex_b + lo_b + (size_t)d->pool_size != sz) return -4;

    d->exact_tbl = buf + 20u;
    d->lower_tbl = d->exact_tbl + ex_b;
    d->pool      = (const char *)(d->lower_tbl + lo_b);
    d->loaded    = 1;
    return 0;
}

static inline const char *en_dict_bsearch(const EnDict *d, const uint8_t *tbl,
                                          uint32_t n, const char *key) {
    if (!d || !d->loaded || !tbl || n == 0 || !key) return NULL;
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t k_off = en_rd_u32_le(tbl + (size_t)mid * 8u);
        uint32_t v_off = en_rd_u32_le(tbl + (size_t)mid * 8u + 4u);
        if (k_off >= d->pool_size || v_off >= d->pool_size) break;
        int cmp = strcmp(d->pool + k_off, key);
        if (cmp == 0) return d->pool + v_off;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static inline const char *en_dict_find(const EnDict *d, const char *token) {
    if (!d || !d->loaded || !token || !*token) return NULL;

    const char *hit = en_dict_bsearch(d, d->exact_tbl, d->n_exact, token);
    if (hit) return hit;

    char *no_ap = en_strip_apos(token);
    if (strcmp(no_ap, token) != 0) {
        hit = en_dict_bsearch(d, d->exact_tbl, d->n_exact, no_ap);
        if (hit) { free(no_ap); return hit; }
    }

    char *w = en_lower_dup(token);
    hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, w);
    if (hit) { free(w); free(no_ap); return hit; }

    char *n_low = en_strip_apos(w);
    if (strcmp(n_low, w) != 0) {
        hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, n_low);
    }

    free(n_low);
    free(w);
    free(no_ap);
    return hit;
}

static inline int fa_latin_init(FaLatinDict *d, const uint8_t *buf, size_t sz) {
    return en_dict_init(d, buf, sz);
}

static inline const char *fa_latin_find(const FaLatinDict *d, const char *token) {
    return en_dict_find(d, token);
}

/* ---- 2. Pure English Rules (ERUL v1 heuristic OR ERUL v2 CMU-Flite CART LTS) ---- */

typedef struct {
    uint32_t       version;
    /* ERUL v1 fields */
    uint32_t       n_init;
    uint32_t       n_suf;
    uint32_t       n_mg;
    const uint8_t *init_tbl;
    const uint8_t *suf_tbl;
    const uint8_t *mg_tbl;
    /* ERUL v2 CART LTS fields */
    uint32_t       n_trees;
    uint32_t       n_nodes;
    uint32_t       n_syms;
    const uint8_t *roots_tbl;  /* 26 * u32 */
    const uint8_t *nodes_tbl;  /* n_nodes * 6 bytes (<BBHH) */
    const uint8_t *syms_tbl;   /* n_syms * u32 */
    /* Shared pool */
    uint32_t       pool_size;
    const char    *pool;
    int            loaded;
} EnRules;

static inline int en_rules_init(EnRules *r, const uint8_t *buf, size_t sz) {
    memset(r, 0, sizeof(*r));
    if (!buf || sz < 24) return -1;
    if (memcmp(buf, "ERUL", 4) != 0) return -2;
    uint32_t ver = en_rd_u32_le(buf + 4);
    r->version = ver;

    if (ver == 1u) {
        r->n_init    = en_rd_u32_le(buf + 8);
        r->n_suf     = en_rd_u32_le(buf + 12);
        r->n_mg      = en_rd_u32_le(buf + 16);
        r->pool_size = en_rd_u32_le(buf + 20);

        size_t in_b = (size_t)r->n_init * 8u;
        size_t su_b = (size_t)r->n_suf  * 8u;
        size_t mg_b = (size_t)r->n_mg   * 8u;
        if (24u + in_b + su_b + mg_b + (size_t)r->pool_size != sz) return -4;

        r->init_tbl = buf + 24u;
        r->suf_tbl  = r->init_tbl + in_b;
        r->mg_tbl   = r->suf_tbl  + su_b;
        r->pool     = (const char *)(r->mg_tbl + mg_b);
        r->loaded   = 1;
        return 0;
    } else if (ver == 2u) {
        r->n_trees   = en_rd_u32_le(buf + 8);
        r->n_nodes   = en_rd_u32_le(buf + 12);
        r->n_syms    = en_rd_u32_le(buf + 16);
        r->pool_size = en_rd_u32_le(buf + 20);
        if (r->n_trees != 26u) return -5;

        size_t rt_b = (size_t)r->n_trees * 4u;
        size_t nd_b = (size_t)r->n_nodes * 6u;
        size_t sy_b = (size_t)r->n_syms  * 4u;
        if (24u + rt_b + nd_b + sy_b + (size_t)r->pool_size != sz) return -4;

        r->roots_tbl = buf + 24u;
        r->nodes_tbl = r->roots_tbl + rt_b;
        r->syms_tbl  = r->nodes_tbl + nd_b;
        r->pool      = (const char *)(r->syms_tbl + sy_b);
        r->loaded    = 1;
        return 0;
    }
    return -3;
}

static inline char *en_g2p_cart_lts(const EnRules *r, const char *word) {
    if (!r || !r->loaded || r->version != 2u || !word || !*word) return NULL;
    char *w = en_lower_dup(word);
    size_t n = strlen(w);
    EnBuf out;
    enbuf_init(&out, n * 4 + 16);

    static const int offs[6] = { -3, -2, -1, 1, 2, 3 };
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)w[i];
        if (c < 'a' || c > 'z') continue;
        uint8_t ctx[6];
        for (int f = 0; f < 6; f++) {
            int idx = (int)i + offs[f];
            if (idx >= 0 && (size_t)idx < n && w[idx] >= 'a' && w[idx] <= 'z') {
                ctx[f] = (uint8_t)(w[idx] - 'a' + 1);
            } else {
                ctx[f] = 0;
            }
        }
        uint32_t node = en_rd_u32_le(r->roots_tbl + (size_t)(c - 'a') * 4u);
        int guard = 0;
        while (node < r->n_nodes && guard++ < 64) {
            const uint8_t *nd = r->nodes_tbl + (size_t)node * 6u;
            uint8_t feat = nd[0];
            uint8_t val  = nd[1];
            uint16_t y_i = en_rd_u16_le(nd + 2);
            uint16_t n_i = en_rd_u16_le(nd + 4);
            if (feat == 0xFFu) {
                if ((uint32_t)y_i < r->n_syms) {
                    uint32_t s_off = en_rd_u32_le(r->syms_tbl + (size_t)y_i * 4u);
                    if (s_off < r->pool_size) {
                        const char *sym = r->pool + s_off;
                        /* Prevent accidental geminate consonants (pp, tt, ss, ɫɫ, ɹɹ) from CART */
                        size_t sl = strlen(sym);
                        if (sl == 1 && out.len >= 1 && out.data[out.len - 1] == sym[0] &&
                            (sym[0] == 'p' || sym[0] == 'b' || sym[0] == 't' || sym[0] == 'd' ||
                             sym[0] == 'k' || sym[0] == 'f' || sym[0] == 'v' || sym[0] == 's' ||
                             sym[0] == 'z' || sym[0] == 'm' || sym[0] == 'n')) {
                            /* skip duplicate */
                        } else if (sl == 2 && out.len >= 2 &&
                                   out.data[out.len - 2] == sym[0] && out.data[out.len - 1] == sym[1] &&
                                   ((unsigned char)sym[0] == 0xC9 && ((unsigned char)sym[1] == 0xAB || (unsigned char)sym[1] == 0xB9 || (unsigned char)sym[1] == 0xA1))) {
                            /* skip duplicate ɫ/ɹ/ɡ */
                        } else {
                            enbuf_append(&out, sym);
                        }
                    }
                }
                break;
            }
            if (feat < 6u) {
                node = (ctx[feat] == val) ? (uint32_t)y_i : (uint32_t)n_i;
            } else {
                break;
            }
        }
    }
    free(w);
    return out.data;
}

/* ---- 3. English Homograph Resolver (EHOM v1 & v2: Directional SVO + Clause Window + Cap + Cues) ---- */

enum {
    EN_POS_SEM  = 0,
    EN_POS_NOUN = 1,
    EN_POS_VERB = 2,
    EN_POS_ADJ  = 3,
    EN_POS_PAST = 4,
    EN_POS_CAP  = 5
};
#define EN_HFLAG_CAP_PREF 0x01u

typedef struct {
    uint32_t       version;
    uint32_t       ent_stride; /* 32 for v1, 36 for v2 */
    uint32_t       n_entries;
    uint32_t       n_cues;
    uint32_t       pool_size;
    const uint8_t *ent_tbl;
    const uint8_t *cue_tbl;    /* 4 bytes per cue */
    const char    *pool;
    int            loaded;
} EnHomograph;

static inline int en_homograph_init(EnHomograph *h, const uint8_t *buf, size_t sz) {
    memset(h, 0, sizeof(*h));
    if (!buf || sz < 20) return -1;
    if (memcmp(buf, "EHOM", 4) != 0) return -2;
    uint32_t ver = en_rd_u32_le(buf + 4);
    if (ver != 1u && ver != 2u) return -3;

    h->version    = ver;
    h->ent_stride = (ver == 2u) ? 36u : 32u;
    h->n_entries  = en_rd_u32_le(buf + 8);
    h->n_cues     = en_rd_u32_le(buf + 12);
    h->pool_size  = en_rd_u32_le(buf + 16);

    size_t ent_b = (size_t)h->n_entries * (size_t)h->ent_stride;
    size_t cue_b = (size_t)h->n_cues    * 4u;
    if (20u + ent_b + cue_b + (size_t)h->pool_size != sz) return -4;

    h->ent_tbl = buf + 20u;
    h->cue_tbl = h->ent_tbl + ent_b;
    h->pool    = (const char *)(h->cue_tbl + cue_b);
    h->loaded  = 1;
    return 0;
}

static inline int en_cue_list_has(const char *cue_text, const char *word) {
    if (!cue_text || !*cue_text || !word || !*word) return 0;
    size_t wlen = strlen(word);
    const char *p = cue_text;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *ws = p;
        while (*p && *p != ' ') p++;
        if ((size_t)(p - ws) == wlen && memcmp(ws, word, wlen) == 0) return 1;
    }
    return 0;
}

static inline int en_is_punct_tok(const char *s) {
    if (!s || !s[0] || s[1] != '\0') return 0;
    char c = s[0];
    return (c == '.' || c == ',' || c == '?' || c == '!' || c == ';' || c == ':');
}

static inline int en_is_generic_pos_cue(uint32_t cid) {
    return (cid == 0u || cid == 1u || cid == 2u ||
            cid == 77u || cid == 78u || cid == 79u || cid == 80u || cid == 81u);
}

static inline int en_eq_lower(const char *tok, const char *lit_lower) {
    if (!tok || !lit_lower) return 0;
    while (*tok && *lit_lower) {
        unsigned char c = (unsigned char)*tok++;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        if ((char)c != *lit_lower++) return 0;
    }
    return (*tok == '\0' && *lit_lower == '\0');
}

static inline int en_in_word_set(const char *tok, const char *space_list) {
    if (!tok || !*tok || !space_list) return 0;
    char low[64];
    size_t n = 0;
    while (tok[n] && n + 1 < sizeof(low)) {
        unsigned char c = (unsigned char)tok[n];
        low[n] = (char)((c >= 'A' && c <= 'Z') ? (c + 32) : c);
        n++;
    }
    low[n] = '\0';
    return en_cue_list_has(space_list, low);
}

static inline const char *en_homograph_resolve(const EnHomograph *h,
                                               const char *token,
                                               const char *const *ctx_words,
                                               size_t n_ctx,
                                               size_t self_idx) {
    if (!h || !h->loaded || !token || !*token) return NULL;
    char *key = en_lower_dup(token);

    uint32_t lo = 0, hi = h->n_entries;
    const uint8_t *rec = NULL;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t *r = h->ent_tbl + (size_t)mid * (size_t)h->ent_stride;
        uint32_t k_off = en_rd_u32_le(r);
        if (k_off >= h->pool_size) break;
        int cmp = strcmp(h->pool + k_off, key);
        if (cmp == 0) { rec = r; break; }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (!rec) { free(key); return NULL; }

    uint16_t n_read    = en_rd_u16_le(rec + 4);
    uint16_t default_r = en_rd_u16_le(rec + 6);
    if (n_read == 0) { free(key); return NULL; }
    if (n_read > 3) n_read = 3;
    if (default_r >= n_read) default_r = 0;

    uint8_t ptag[3] = { 0, 0, 0 };
    uint8_t flags = 0;
    if (h->version == 2u) {
        ptag[0] = rec[32];
        ptag[1] = rec[33];
        ptag[2] = rec[34];
        flags   = rec[35];
    }

    int scores[3] = { 0, 0, 0 };
    int has_noun = 0, has_verb = 0, has_adj = 0, has_past = 0, has_cap = 0;
    for (uint16_t j = 0; j < n_read; j++) {
        if (ptag[j] == EN_POS_NOUN) has_noun = 1;
        else if (ptag[j] == EN_POS_VERB) has_verb = 1;
        else if (ptag[j] == EN_POS_ADJ)  has_adj  = 1;
        else if (ptag[j] == EN_POS_PAST) has_past = 1;
        else if (ptag[j] == EN_POS_CAP)  has_cap  = 1;
    }

    /* Clause + duplicate-homograph local window [win_lo, win_hi] */
    static const char *const CLAUSE_CONJ = "and but or while when before after then so yet because although";
    int is_tense_pair = (has_verb && has_past);
    size_t win_lo = 0, win_hi = (n_ctx > 0) ? (n_ctx - 1) : 0;
    if (ctx_words && n_ctx > 1 && self_idx < n_ctx) {
        for (size_t k = self_idx; k > 0; k--) {
            const char *w = ctx_words[k - 1];
            if (!w || en_is_punct_tok(w) || en_eq_lower(w, key) ||
                (is_tense_pair && en_in_word_set(w, CLAUSE_CONJ))) { win_lo = k; break; }
        }
        for (size_t k = self_idx + 1; k < n_ctx; k++) {
            const char *w = ctx_words[k];
            if (!w || en_is_punct_tok(w) || en_eq_lower(w, key) ||
                (is_tense_pair && en_in_word_set(w, CLAUSE_CONJ))) { win_hi = k - 1; break; }
        }

        const char *prev1 = (self_idx > win_lo)     ? ctx_words[self_idx - 1] : NULL;
        const char *prev2 = (self_idx > win_lo + 1) ? ctx_words[self_idx - 2] : NULL;
        const char *next1 = (self_idx < win_hi)     ? ctx_words[self_idx + 1] : NULL;

        /* Layer 2A: Mid-clause capitalization signal (Polish, August, Job, Mobile...) */
        if ((flags & EN_HFLAG_CAP_PREF) && has_cap && self_idx > win_lo &&
            token[0] >= 'A' && token[0] <= 'Z' && token[1] >= 'a' && token[1] <= 'z') {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_CAP) scores[j] += 7;
        }

        /* Layer 2B: Directional Left/Right English SVO syntactic rules */
        static const char *const DETS =
            "the a an this that these those my your his her its our their "
            "some any every each no one two three four five six such another several many few";
        static const char *const PREPS =
            "in on at of for from with without about into under over through between among by as";
        static const char *const VERB_AUX =
            "to will would can could should must may might do does did "
            "don't doesn't didn't won't can't wouldn't shouldn't couldn't let please cannot";
        static const char *const PERF_PASS = "has have had was were been being got get";
        static const char *const COP_DEG =
            "is are am be become became seem seems feel feels felt look looks looked "
            "very quite rather too so more most extremely fairly pretty really completely totally highly";
        static const char *const SUBJ_PRO = "i we you they he she it who which";
        static const char *const OBJ_RIGHT =
            "the a an this that these those my your his her its our their "
            "it them him her me us you up down out off away apart back";
        static const char *const NON_NOUN_NEXT =
            "is are was were be been being am have has had do does did will would can could "
            "should must may might in on at of to for from with by about into than that which who and or but";

        int prev1_det  = prev1 && en_in_word_set(prev1, DETS);
        int prev1_prep = prev1 && en_in_word_set(prev1, PREPS);
        int prev1_aux  = prev1 && en_in_word_set(prev1, VERB_AUX);
        int prev2_aux_adv = prev2 && en_in_word_set(prev2, VERB_AUX) && prev1 &&
            en_in_word_set(prev1, "not never always also just often really still");
        int prev1_perf = prev1 && en_in_word_set(prev1, PERF_PASS);
        int prev1_cop  = prev1 && en_in_word_set(prev1, COP_DEG);
        int prev1_subj = prev1 && en_in_word_set(prev1, SUBJ_PRO);
        int prev2_make_obj = prev2 && en_in_word_set(prev2, "make makes made keep keeps kept leave leaves left find finds found") &&
            prev1 && en_in_word_set(prev1, "me him her us them you it");

        if (prev1_det) {
            int next_looks_noun = next1 && !en_in_word_set(next1, NON_NOUN_NEXT);
            if (has_adj && next_looks_noun && (!has_noun || strcmp(key, "minute") == 0)) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_ADJ) scores[j] += 6;
            } else if (has_noun) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_NOUN) scores[j] += 6;
            } else if (has_adj) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_ADJ) scores[j] += 5;
            }
        }
        if (prev1_prep && has_noun) {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_NOUN) scores[j] += 3;
        }
        if ((prev1_aux || prev2_aux_adv) && has_verb) {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_VERB) scores[j] += 7;
        }
        if (prev1_perf) {
            int next_past_hint = next1 && en_in_word_set(next1, "around up down by in on at through into");
            if (has_past && (!has_adj || next_past_hint || en_in_word_set(prev1, "has have had"))) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_PAST) scores[j] += 6;
            } else if (has_adj) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_ADJ) scores[j] += 5;
            }
        }
        if ((prev1_cop || prev2_make_obj) && has_adj) {
            int skip_for_aged_num = (strcmp(key, "aged") == 0 && next1 &&
                en_in_word_set(next1, "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred"));
            if (!skip_for_aged_num) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_ADJ) scores[j] += 6;
            } else if (has_past) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_PAST) scores[j] += 6;
            }
        }
        if (prev1_subj) {
            if (has_verb && !has_past) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_VERB) scores[j] += 4;
            } else if (has_past && !has_verb) {
                for (uint16_t j = 0; j < n_read; j++)
                    if (ptag[j] == EN_POS_PAST) scores[j] += 5;
            }
        }
        if (next1 && !prev1_det && !prev1_prep && has_verb && !has_past && en_in_word_set(next1, OBJ_RIGHT)) {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_VERB) scores[j] += 4;
        }
        if (next1 && en_eq_lower(next1, "of") && has_noun) {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_NOUN) scores[j] += 4;
        }
        if (next1 && en_eq_lower(next1, "than") && has_adj) {
            for (uint16_t j = 0; j < n_read; j++)
                if (ptag[j] == EN_POS_ADJ) scores[j] += 5;
        }

        /* Layer 3: Weighted Cue Voting inside local window [win_lo, win_hi] */
        for (uint16_t j = 0; j < n_read; j++) {
            uint32_t cid = en_rd_u32_le(rec + 8 + (size_t)j * 8u + 4u);
            if (cid >= h->n_cues) continue;
            uint32_t c_off = en_rd_u32_le(h->cue_tbl + (size_t)cid * 4u);
            if (c_off >= h->pool_size) continue;
            const char *ctext = h->pool + c_off;
            int is_pos_cue = en_is_generic_pos_cue(cid);

            for (size_t k = win_lo; k <= win_hi; k++) {
                if (k == self_idx || !ctx_words[k]) continue;
                /* Generic PoS cues only vote on LEFT context so right-side 'the' never votes Noun */
                if (is_pos_cue && k > self_idx) continue;
                char *cw = en_lower_dup(ctx_words[k]);
                if (en_cue_list_has(ctext, cw)) {
                    int dist = (k > self_idx) ? (int)(k - self_idx) : (int)(self_idx - k);
                    if (is_pos_cue) {
                        scores[j] += (dist == 1) ? 2 : 1;
                    } else {
                        scores[j] += (dist == 1) ? 4 : (dist == 2 ? 3 : 2);
                    }
                }
                free(cw);
            }
        }
    }

    int best_r = (int)default_r;
    int best_score = scores[default_r];
    for (uint16_t j = 0; j < n_read; j++) {
        if (scores[j] > best_score) {
            best_score = scores[j];
            best_r = (int)j;
        }
    }

    free(key);
    uint32_t ipa_off = en_rd_u32_le(rec + 8 + (size_t)best_r * 8u);
    if (ipa_off >= h->pool_size) return NULL;
    return h->pool + ipa_off;
}

/* ---- Unified English G2P Handle ---- */

typedef struct {
    EnDict      dic;
    EnHomograph homo;
    EnRules     rules;
    int         loaded;
} EnG2P;

static inline int en_g2p_init(EnG2P *en,
                              const uint8_t *dic_buf, size_t dic_sz,
                              const uint8_t *homo_buf, size_t homo_sz,
                              const uint8_t *rules_buf, size_t rules_sz) {
    memset(en, 0, sizeof(*en));
    if (dic_buf && dic_sz > 0) {
        if (en_dict_init(&en->dic, dic_buf, dic_sz) != 0) return -1;
    }
    if (homo_buf && homo_sz > 0) {
        if (en_homograph_init(&en->homo, homo_buf, homo_sz) != 0) return -2;
    }
    if (rules_buf && rules_sz > 0) {
        if (en_rules_init(&en->rules, rules_buf, rules_sz) != 0) return -3;
    }
    en->loaded = 1;
    return 0;
}

/* ---- Layer 1: Morphological Stemming & Affix Lookup on en_dic.bin ---- */

static inline const char *en_dict_lookup_stem_variants(const EnDict *d, const char *base, size_t blen,
                                                       int allow_add_e, int allow_undouble, int allow_y) {
    if (!d || !d->loaded || blen < 2 || blen > 48) return NULL;
    char cand[64];

    /* 1. Direct stem */
    memcpy(cand, base, blen);
    cand[blen] = '\0';
    const char *hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, cand);
    if (hit) return hit;

    /* 2. Restore dropped silent 'e' (making -> make, coded -> code) */
    if (allow_add_e && blen >= 2 && !en_is_vowel_ch(base[blen - 1])) {
        cand[blen] = 'e';
        cand[blen + 1] = '\0';
        hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, cand);
        if (hit) return hit;
    }

    /* 3. Undouble final consonant (stopped -> stop, running -> run) */
    if (allow_undouble && blen >= 3 && base[blen - 1] == base[blen - 2] && !en_is_vowel_ch(base[blen - 1])) {
        memcpy(cand, base, blen - 1);
        cand[blen - 1] = '\0';
        hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, cand);
        if (hit) return hit;
    }

    /* 4. Restore 'i' -> 'y' (tried -> try, studies -> study, happily -> happy) */
    if (allow_y && blen >= 3 && base[blen - 1] == 'i') {
        memcpy(cand, base, blen - 1);
        cand[blen - 1] = 'y';
        cand[blen] = '\0';
        hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, cand);
        if (hit) return hit;
    }

    return NULL;
}

static inline char *en_dict_find_morph_inner(const EnDict *d, const char *w, size_t n, int allow_prefix) {
    if (!d || !d->loaded || n < 4 || n > 48) return NULL;
    const char *hit = NULL;

    /* 1. Inflectional: -ing */
    if (n >= 5 && memcmp(w + n - 3, "ing", 3) == 0) {
        hit = en_dict_lookup_stem_variants(d, w, n - 3, 1, 1, 0);
        if (hit) return en_concat_ipa_dedup(hit, "\xC9\xAA\xC5\x8B"); /* ɪŋ */
        if (n >= 5 && w[n - 4] == 'y') {
            /* dying -> die, lying -> lie */
            char cand[64];
            memcpy(cand, w, n - 4);
            cand[n - 4] = 'i'; cand[n - 3] = 'e'; cand[n - 2] = '\0';
            hit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, cand);
            if (hit) return en_concat_ipa_dedup(hit, "\xC9\xAA\xC5\x8B");
        }
    }

    /* 2. Inflectional: -ed / -d */
    if (n >= 5 && memcmp(w + n - 2, "ed", 2) == 0) {
        hit = en_dict_lookup_stem_variants(d, w, n - 2, 1, 1, 1);
        if (hit) return en_concat_ipa_dedup(hit, en_ed_allomorph(hit));
    }

    /* 3. Inflectional: -ies / -es / -s */
    if (n >= 5 && memcmp(w + n - 3, "ies", 3) == 0) {
        hit = en_dict_lookup_stem_variants(d, w, n - 2, 0, 0, 1);
        if (hit) return en_concat_ipa_dedup(hit, en_s_allomorph(hit));
    }
    if (n >= 4 && memcmp(w + n - 2, "es", 2) == 0) {
        hit = en_dict_lookup_stem_variants(d, w, n - 2, 1, 0, 0);
        if (hit) return en_concat_ipa_dedup(hit, en_s_allomorph(hit));
    }
    if (n >= 4 && w[n - 1] == 's' && w[n - 2] != 's') {
        hit = en_dict_lookup_stem_variants(d, w, n - 1, 0, 0, 0);
        if (hit) return en_concat_ipa_dedup(hit, en_s_allomorph(hit));
    }

    /* 4. Derivational suffixes (only when stem >= 3 chars is in en_dic.bin) */
    static const struct { const char *suf; size_t slen; const char *ipa; int add_e; int undbl; int y_ok; } DS[] = {
        { "ness", 4, "n\xC9\x99s",             0, 0, 1 },
        { "ment", 4, "m\xC9\x99nt",            1, 0, 0 },
        { "less", 4, "\xC9\xAB\xC9\x99s",      0, 0, 1 },
        { "able", 4, "\xC9\x99" "b\xC9\x99\xC9\xAB", 1, 1, 1 },
        { "ful",  3, "f\xC9\x99\xC9\xAB",      0, 0, 1 },
        { "est",  3, "\xC9\x99st",             1, 1, 1 },
        { "ish",  3, "\xC9\xAA\xCA\x83",       1, 1, 0 },
        { "ist",  3, "\xC9\xAAst",             1, 0, 0 },
        { "ism",  3, "\xC9\xAAz\xC9\x99m",     1, 0, 0 },
        { "ize",  3, "a\xC9\xAAz",             1, 0, 0 },
        { "ise",  3, "a\xC9\xAAz",             1, 0, 0 },
        { "er",   2, "\xC9\x9D",               1, 1, 1 },
        { "ly",   2, "\xC9\xABi",              0, 0, 1 }
    };
    for (size_t i = 0; i < sizeof(DS) / sizeof(DS[0]); i++) {
        if (n >= DS[i].slen + 3 && memcmp(w + n - DS[i].slen, DS[i].suf, DS[i].slen) == 0) {
            hit = en_dict_lookup_stem_variants(d, w, n - DS[i].slen, DS[i].add_e, DS[i].undbl, DS[i].y_ok);
            if (hit) return en_concat_ipa_dedup(hit, DS[i].ipa);
        }
    }

    /* 5. Common productive prefixes when remainder >= 3 chars is in en_dic.bin (or inflected) */
    if (allow_prefix && n >= 6) {
        static const struct { const char *pre; size_t plen; const char *ipa; } PS[] = {
            { "inter", 5, "\xC9\xAAnt\xC9\x9D" },
            { "super", 5, "sup\xC9\x9D" },
            { "under", 5, "\xC9\x99nd\xC9\x9D" },
            { "multi", 5, "m\xC9\x99\xC9\xABti" },
            { "micro", 5, "ma\xC9\xAAk\xC9\xB9o\xCA\x8A" },
            { "macro", 5, "m\xC3\xA6k\xC9\xB9o\xCA\x8A" },
            { "cyber", 5, "sa\xC9\xAA" "b\xC9\x9D" },
            { "hyper", 5, "ha\xC9\xAAp\xC9\x9D" },
            { "ultra", 5, "\xC9\x99\xC9\xABt\xC9\xB9\xC9\x99" },
            { "over",  4, "o\xCA\x8Av\xC9\x9D" },
            { "anti",  4, "\xC3\xA6nti" },
            { "auto",  4, "\xC9\x94to\xCA\x8A" },
            { "semi",  4, "s\xC9\x9Bmi" },
            { "dis",   3, "d\xC9\xAAs" },
            { "pre",   3, "p\xC9\xB9i" },
            { "non",   3, "n\xC9\x91n" },
            { "mis",   3, "m\xC9\xAAs" },
            { "out",   3, "a\xCA\x8At" },
            { "sub",   3, "s\xC9\x99" "b" },
            { "un",    2, "\xC9\x99n" },
            { "re",    2, "\xC9\xB9i" },
            { "de",    2, "di" }
        };
        for (size_t i = 0; i < sizeof(PS) / sizeof(PS[0]); i++) {
            if (n >= PS[i].plen + 3 && memcmp(w, PS[i].pre, PS[i].plen) == 0) {
                const char *rem = w + PS[i].plen;
                const char *rhit = en_dict_bsearch(d, d->lower_tbl, d->n_lower, rem);
                if (rhit) return en_concat_ipa_dedup(PS[i].ipa, rhit);
                char *rmorph = en_dict_find_morph_inner(d, rem, n - PS[i].plen, 0);
                if (rmorph) {
                    char *res = en_concat_ipa_dedup(PS[i].ipa, rmorph);
                    free(rmorph);
                    return res;
                }
            }
        }
    }

    return NULL;
}

/* ---- Layer 2 & 3: Data-Driven Rule Engine (reads ERUL v1 from EnRules) ---- */

static inline char *en_g2p_rule_ipa_inner(const EnRules *r, const char *word, int allow_inflect) {
    if (!word || !*word) return en_xstrdup("");
    char *w = en_lower_dup(word);
    size_t n = strlen(w);

    /* OOV Inflectional peel for -ed and -s/-es so voicing is accurate even for unknown words */
    if (allow_inflect && n >= 5) {
        if (memcmp(w + n - 3, "ies", 3) == 0) {
            char *stem = (char *)en_xmalloc(n - 1);
            memcpy(stem, w, n - 3);
            stem[n - 3] = 'y'; stem[n - 2] = '\0';
            char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
            free(stem); free(w);
            char *res = en_concat_ipa_dedup(s_ipa, en_s_allomorph(s_ipa));
            free(s_ipa);
            return res;
        }
        if (memcmp(w + n - 3, "ied", 3) == 0) {
            char *stem = (char *)en_xmalloc(n - 1);
            memcpy(stem, w, n - 3);
            stem[n - 3] = 'y'; stem[n - 2] = '\0';
            char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
            free(stem); free(w);
            char *res = en_concat_ipa_dedup(s_ipa, en_ed_allomorph(s_ipa));
            free(s_ipa);
            return res;
        }
        if (n >= 6 && memcmp(w + n - 3, "ing", 3) == 0 && !en_is_vowel_ch(w[n - 4])) {
            size_t slen = n - 3;
            char *stem = (char *)en_xmalloc(slen + 2);
            if (slen >= 3 && w[slen - 1] == w[slen - 2] && !en_is_vowel_ch(w[slen - 1]) &&
                w[slen - 1] != 's' && w[slen - 1] != 'l' && w[slen - 1] != 'f' && w[slen - 1] != 'z') {
                /* running -> run */
                memcpy(stem, w, slen - 1);
                stem[slen - 1] = '\0';
            } else if (slen >= 3 && en_is_strict_vowel(w[slen - 2]) && !en_is_vowel_ch(w[slen - 3]) &&
                       w[slen - 1] != 'r' && w[slen - 1] != 'w' && w[slen - 1] != 'x' && w[slen - 1] != 'y') {
                /* coding -> code, making -> make, hoping -> hope */
                memcpy(stem, w, slen);
                stem[slen] = 'e';
                stem[slen + 1] = '\0';
            } else {
                memcpy(stem, w, slen);
                stem[slen] = '\0';
            }
            char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
            free(stem); free(w);
            char *res = en_concat_ipa_dedup(s_ipa, "\xC9\xAA\xC5\x8B");
            free(s_ipa);
            return res;
        }
        if (memcmp(w + n - 2, "ed", 2) == 0 && !en_is_vowel_ch(w[n - 3])) {
            /* Keep stem without 'ed'; if C1!=C2 and single C after vowel, check magic-e? Keep simple & safe:
             * undouble CC (stopped -> stop), else keep stem (worked -> work, accepted -> accept) */
            size_t slen = n - 2;
            int has_v = 0;
            for (size_t k = 0; k < slen; k++) if (en_is_vowel_ch(w[k])) { has_v = 1; break; }
            if (has_v && slen >= 3) {
                char *stem = (char *)en_xmalloc(slen + 2);
                if (w[slen - 1] == w[slen - 2] && !en_is_vowel_ch(w[slen - 1]) &&
                    w[slen - 1] != 's' && w[slen - 1] != 'l' && w[slen - 1] != 'f' && w[slen - 1] != 'z') {
                    memcpy(stem, w, slen - 1);
                    stem[slen - 1] = '\0';
                } else if (slen >= 3 && en_is_strict_vowel(w[slen - 2]) && !en_is_vowel_ch(w[slen - 3]) &&
                           w[slen - 1] != 'r' && w[slen - 1] != 'w' && w[slen - 1] != 'x' && w[slen - 1] != 'y') {
                    memcpy(stem, w, slen);
                    stem[slen] = 'e';
                    stem[slen + 1] = '\0';
                } else {
                    memcpy(stem, w, slen);
                    stem[slen] = '\0';
                }
                char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
                free(stem); free(w);
                char *res = en_concat_ipa_dedup(s_ipa, en_ed_allomorph(s_ipa));
                free(s_ipa);
                return res;
            }
        }
        if (memcmp(w + n - 2, "ed", 2) == 0 && (w[n - 3] == 'y' || w[n - 3] == 'w')) {
            char *stem = (char *)en_xmalloc(n - 1);
            memcpy(stem, w, n - 2);
            stem[n - 2] = '\0';
            char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
            free(stem); free(w);
            char *res = en_concat_ipa_dedup(s_ipa, en_ed_allomorph(s_ipa));
            free(s_ipa);
            return res;
        }
        if (w[n - 1] == 's' && w[n - 2] != 's' && w[n - 2] != 'u' && w[n - 2] != 'i') {
            /* Exclude -ous, -is, -ss; handle -es after sibilants (boxes, watches, dishes) and regular -s */
            if (n >= 5 && w[n - 2] == 'e' &&
                (w[n - 3] == 'x' || w[n - 3] == 's' || w[n - 3] == 'z' ||
                 (n >= 6 && w[n - 3] == 'h' && (w[n - 4] == 'c' || w[n - 4] == 's')))) {
                char *stem = (char *)en_xmalloc(n - 1);
                memcpy(stem, w, n - 2);
                stem[n - 2] = '\0';
                char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
                free(stem); free(w);
                char *res = en_concat_ipa_dedup(s_ipa, "\xC9\xAA" "z");
                free(s_ipa);
                return res;
            }
            if (n >= 4 && w[n - 2] != 'e') {
                char *stem = (char *)en_xmalloc(n);
                memcpy(stem, w, n - 1);
                stem[n - 1] = '\0';
                char *s_ipa = en_g2p_rule_ipa_inner(r, stem, 0);
                free(stem); free(w);
                char *res = en_concat_ipa_dedup(s_ipa, en_s_allomorph(s_ipa));
                free(s_ipa);
                return res;
            }
        }
    }

    EnBuf out;
    enbuf_init(&out, n * 4 + 16);

    int silent_e = -1;
    int is_cle_end = (n >= 4 && w[n - 1] == 'e' && w[n - 2] == 'l' && !en_is_vowel_ch(w[n - 3]));
    if (n >= 3 && w[n - 1] == 'e' && !en_is_vowel_ch(w[n - 2]) && !is_cle_end) {
        for (size_t k = 0; k + 1 < n; k++) {
            if (en_is_vowel_ch(w[k])) { silent_e = (int)(n - 1); break; }
        }
    }

    /* Count vowels in word for monosyllable final-y rule (fly/try/my -> aɪ vs happy -> i) */
    int vowel_cnt = 0;
    for (size_t k = 0; k < n; k++) {
        if (en_is_strict_vowel(w[k])) vowel_cnt++;
    }

    size_t i = 0;
    if (r && r->loaded && r->init_tbl && n >= 3) {
        for (uint32_t k = 0; k < r->n_init; k++) {
            uint32_t k_off = en_rd_u32_le(r->init_tbl + (size_t)k * 8u);
            uint32_t v_off = en_rd_u32_le(r->init_tbl + (size_t)k * 8u + 4u);
            if (k_off >= r->pool_size || v_off >= r->pool_size) continue;
            const char *pat = r->pool + k_off;
            size_t plen = strlen(pat);
            if (plen > 0 && plen < n && memcmp(w, pat, plen) == 0) {
                enbuf_append(&out, r->pool + v_off);
                i = plen;
                break;
            }
        }
    }

    while (i < n) {
        if ((int)i == silent_e) { i++; continue; }

        /* Context-sensitive suffixes from en_rules.bin */
        if (i > 0 && r && r->loaded && r->suf_tbl) {
            const char *rem = w + i;
            int suf_hit = 0;
            for (uint32_t s = 0; s < r->n_suf; s++) {
                uint32_t k_off = en_rd_u32_le(r->suf_tbl + (size_t)s * 8u);
                uint32_t v_off = en_rd_u32_le(r->suf_tbl + (size_t)s * 8u + 4u);
                if (k_off >= r->pool_size || v_off >= r->pool_size) continue;
                const char *pat = r->pool + k_off;
                if (strcmp(rem, pat) == 0) {
                    if (strcmp(pat, "sion") == 0 && !en_is_vowel_ch(w[i - 1])) {
                        enbuf_append(&out, "\xCA\x83\xC9\x99n");
                    } else if (strcmp(pat, "sure") == 0 && !en_is_vowel_ch(w[i - 1])) {
                        enbuf_append(&out, "\xCA\x83\xC9\x9D");
                    } else {
                        enbuf_append(&out, r->pool + v_off);
                    }
                    i = n;
                    suf_hit = 1;
                    break;
                }
            }
            if (suf_hit) break;
        }

        /* Context-sensitive consonant clusters before multigraphs */
        /* cc before e/i/y -> ks (accept, access, success, accent, vaccine) */
        if (i + 2 < n && w[i] == 'c' && w[i + 1] == 'c' &&
            (w[i + 2] == 'e' || w[i + 2] == 'i' || w[i + 2] == 'y')) {
            enbuf_append(&out, "ks");
            i += 2;
            continue;
        }
        /* sc before e/i/y -> s (science, scene, muscle, fascinate) */
        if (i + 2 < n && w[i] == 's' && w[i + 1] == 'c' &&
            (w[i + 2] == 'e' || w[i + 2] == 'i' || w[i + 2] == 'y')) {
            enbuf_putc(&out, 's');
            i += 2;
            continue;
        }
        /* gu before e/i -> ɡ (guest, guide, guitar, guard) */
        if (i + 2 < n && w[i] == 'g' && w[i + 1] == 'u' &&
            (w[i + 2] == 'e' || w[i + 2] == 'i' || w[i + 2] == 'a')) {
            enbuf_append(&out, "\xC9\xA1");
            i += 2;
            continue;
        }
        /* th before final silent e -> ð (bathe, breathe, clothe, soothe) */
        if (i + 3 == n && w[i] == 't' && w[i + 1] == 'h' && w[i + 2] == 'e' && silent_e == (int)(n - 1)) {
            enbuf_append(&out, "\xC3\xB0");
            i += 2;
            continue;
        }
        /* war / wor + consonant (warm, war -> wɔɹ; work, word, world -> wɝ) */
        if (i + 3 <= n && w[i] == 'w' && w[i + 2] == 'r' && (i + 3 == n || !en_is_vowel_ch(w[i + 3]))) {
            if (w[i + 1] == 'a') { enbuf_append(&out, "w\xC9\x94\xC9\xB9"); i += 3; continue; }
            if (w[i + 1] == 'o') { enbuf_append(&out, "w\xC9\x9D"); i += 3; continue; }
        }

        /* Multigraphs from en_rules.bin */
        if (r && r->loaded && r->mg_tbl) {
            int mg_hit = 0;
            for (uint32_t m = 0; m < r->n_mg; m++) {
                uint32_t k_off = en_rd_u32_le(r->mg_tbl + (size_t)m * 8u);
                uint32_t v_off = en_rd_u32_le(r->mg_tbl + (size_t)m * 8u + 4u);
                if (k_off >= r->pool_size || v_off >= r->pool_size) continue;
                const char *pat = r->pool + k_off;
                size_t plen = strlen(pat);
                if (plen > 0 && i + plen <= n && memcmp(w + i, pat, plen) == 0) {
                    if (plen == 4 && memcmp(pat, "sion", 4) == 0 && (i == 0 || !en_is_vowel_ch(w[i - 1]))) {
                        enbuf_append(&out, "\xCA\x83\xC9\x99n");
                    } else {
                        enbuf_append(&out, r->pool + v_off);
                    }
                    i += plen;
                    mg_hit = 1;
                    break;
                }
            }
            if (mg_hit) continue;
        }

        if (i + 2 <= n) {
            if (w[i] == 'g' && w[i + 1] == 'h') {
                if (i == 0) enbuf_append(&out, "\xC9\xA1");
                i += 2;
                continue;
            }
            if (w[i + 1] == 'r' && (i + 2 == n || !en_is_vowel_ch(w[i + 2]))) {
                if (w[i] == 'a') { enbuf_append(&out, "\xC9\x91\xC9\xB9"); i += 2; continue; }
                if (w[i] == 'e' || w[i] == 'i' || w[i] == 'u') { enbuf_append(&out, "\xC9\x9D"); i += 2; continue; }
                if (w[i] == 'o') { enbuf_append(&out, "\xC9\x94\xC9\xB9"); i += 2; continue; }
            }
        }

        char c = w[i];
        char nxt = (i + 1 < n) ? w[i + 1] : '\0';
        if (i > 0 && c == w[i - 1] && !en_is_vowel_ch(c)) { i++; continue; }

        int magic = (silent_e == (int)(n - 1) && i + 3 == n &&
                     !en_is_vowel_ch(w[n - 2]) && w[n - 2] != 'r' && w[n - 2] != 'w' && w[n - 2] != 'x');
        /* Open syllable before single consonant + final -le (table, title, cycle, noble) */
        int cle_open = (is_cle_end && i + 4 == n && !en_is_vowel_ch(w[n - 3]) &&
                        (i == 0 || !en_is_vowel_ch(w[i - 1])));
        int is_long = magic || cle_open;

        if (c == 'a')      enbuf_append(&out, is_long ? "e\xC9\xAA" : "\xC3\xA6");
        else if (c == 'e') enbuf_append(&out, is_long ? "i" : "\xC9\x9B");
        else if (c == 'i') enbuf_append(&out, is_long ? "a\xC9\xAA" : "\xC9\xAA");
        else if (c == 'o') enbuf_append(&out, (is_long || i + 1 == n) ? "o\xCA\x8A" : "\xC9\x91");
        else if (c == 'u') enbuf_append(&out, is_long ? "ju" : "\xC9\x99");
        else if (c == 'y') {
            if (i == 0) enbuf_putc(&out, 'j');
            else if (cle_open || magic) enbuf_append(&out, "a\xC9\xAA");
            else if (i + 1 == n) enbuf_append(&out, (vowel_cnt == 0) ? "a\xC9\xAA" : "i");
            else enbuf_append(&out, "\xC9\xAA");
        }
        else if (c == 'c') enbuf_putc(&out, (nxt == 'e' || nxt == 'i' || nxt == 'y') ? 's' : 'k');
        else if (c == 'g') enbuf_append(&out, (nxt == 'e' || nxt == 'i' || nxt == 'y') ? "d\xCA\x92" : "\xC9\xA1");
        else if (c == 'x') enbuf_append(&out, "ks");
        else if (c == 'l') enbuf_append(&out, "\xC9\xAB");
        else if (c == 'r') enbuf_append(&out, "\xC9\xB9");
        else if (c == 'q') enbuf_putc(&out, 'k');
        else if (c == 'j') enbuf_append(&out, "d\xCA\x92");
        else if (c >= 'a' && c <= 'z') enbuf_putc(&out, c);
        i++;
    }

    free(w);
    return out.data;
}

static inline char *en_g2p_rule_ipa(const EnRules *r, const char *word) {
    if (r && r->loaded && r->version == 2u) {
        return en_g2p_cart_lts(r, word);
    }
    return en_g2p_rule_ipa_inner(r, word, 1);
}

static inline char *en_g2p_spell_ipa(const char *token, const EnDict *d) {
    EnBuf out;
    enbuf_init(&out, strlen(token) * 8 + 16);
    for (const char *p = token; *p; p++) {
        if (!en_ascii_alpha((unsigned char)*p)) continue;
        char up[2] = { (char)((*p >= 'a' && *p <= 'z') ? (*p - 32) : *p), '\0' };
        const char *hit = en_dict_bsearch(d, d ? d->exact_tbl : NULL, d ? d->n_exact : 0, up);
        if (out.len > 0) enbuf_putc(&out, ' ');
        if (hit && *hit) {
            enbuf_append(&out, hit);
        } else {
            char lo[2] = { (char)(up[0] + 32), '\0' };
            enbuf_append(&out, lo);
        }
    }
    return out.data;
}

static inline char *en_g2p_token_to_ipa_ctx(const EnG2P *en,
                                            const char *token,
                                            const char *const *ctx_words,
                                            size_t n_ctx,
                                            size_t self_idx,
                                            int allow_camel) {
    const EnDict *d = en ? &en->dic : NULL;
    const EnRules *r = en ? &en->rules : NULL;
    const EnHomograph *h = en ? &en->homo : NULL;

    /* 1. Exact case-sensitive match (acronyms, brands) */
    if (d && d->loaded) {
        const char *ex = en_dict_bsearch(d, d->exact_tbl, d->n_exact, token);
        if (ex) return en_xstrdup(ex);
    }

    /* 2. English homograph resolution (EHOM v1) with surrounding context */
    if (h && h->loaded) {
        const char *h_ipa = en_homograph_resolve(h, token, ctx_words, n_ctx, self_idx);
        if (h_ipa) return en_xstrdup(h_ipa);
    }

    /* 3. Lowercase dictionary delta lookup */
    const char *hit = en_dict_find(d, token);
    if (hit) return en_xstrdup(hit);

    /* 3b. Possessive 's (e.g. Python's, John's, cat's, Chris's) */
    size_t tlen0 = strlen(token);
    if (tlen0 >= 3 && token[tlen0 - 2] == '\'' && (token[tlen0 - 1] == 's' || token[tlen0 - 1] == 'S')) {
        char *stem = (char *)en_xmalloc(tlen0 - 1);
        memcpy(stem, token, tlen0 - 2);
        stem[tlen0 - 2] = '\0';
        char *s_ipa = en_g2p_token_to_ipa_ctx(en, stem, NULL, 0, 0, allow_camel);
        free(stem);
        if (s_ipa && *s_ipa) {
            char *res = en_concat_ipa_dedup(s_ipa, en_s_allomorph(s_ipa));
            free(s_ipa);
            return res;
        }
        free(s_ipa);
    }

    /* 4. Morphological stem/affix lookup on en_dic.bin (inflections + derivations + prefixes) */
    if (d && d->loaded) {
        char *wlow = en_lower_dup(token);
        char *morph = en_dict_find_morph_inner(d, wlow, strlen(wlow), 1);
        free(wlow);
        if (morph) return morph;
    }

    /* 5. CamelCase split */
    size_t n = strlen(token);
    if (allow_camel && n >= 2) {
        size_t splits[64];
        int nsplits = 0;
        size_t start = 0;
        for (size_t i = 1; i < n && nsplits + 2 < 64; i++) {
            int prev_lo = (token[i - 1] >= 'a' && token[i - 1] <= 'z');
            int curr_up = (token[i] >= 'A' && token[i] <= 'Z');
            int prev_up = (token[i - 1] >= 'A' && token[i - 1] <= 'Z');
            int next_lo = (i + 1 < n && token[i + 1] >= 'a' && token[i + 1] <= 'z');
            if ((prev_lo && curr_up) || (prev_up && curr_up && next_lo)) {
                splits[nsplits++] = start;
                start = i;
            }
        }
        if (nsplits > 0) {
            splits[nsplits++] = start;
            splits[nsplits]   = n;
            EnBuf comb;
            enbuf_init(&comb, n * 4 + 16);
            for (int k = 0; k < nsplits; ) {
                int matched_span = 0;
                int max_end = k + 4;
                if (max_end > nsplits) max_end = nsplits;
                for (int e = max_end; e > k + 1; e--) {
                    size_t a = splits[k], b = splits[e];
                    char *span = (char *)en_xmalloc(b - a + 1);
                    memcpy(span, token + a, b - a);
                    span[b - a] = '\0';
                    const char *sh = en_dict_find(d, span);
                    free(span);
                    if (sh) {
                        if (comb.len > 0) enbuf_putc(&comb, ' ');
                        enbuf_append(&comb, sh);
                        k = e;
                        matched_span = 1;
                        break;
                    }
                }
                if (matched_span) continue;

                size_t a = splits[k], b = splits[k + 1];
                char *sub = (char *)en_xmalloc(b - a + 1);
                memcpy(sub, token + a, b - a);
                sub[b - a] = '\0';
                char *rr = en_g2p_token_to_ipa_ctx(en, sub, NULL, 0, 0, 0);
                if (rr && *rr) {
                    if (comb.len > 0) enbuf_putc(&comb, ' ');
                    enbuf_append(&comb, rr);
                }
                free(rr);
                free(sub);
                k++;
            }
            if (comb.len > 0) return comb.data;
            enbuf_free(&comb);
        }
    }

    /* 6. All-caps or single-letter acronym spelling from abb */
    int allcaps = (n >= 2);
    for (size_t i = 0; i < n; i++) {
        if (!(token[i] >= 'A' && token[i] <= 'Z')) { allcaps = 0; break; }
    }
    if (n == 1 || allcaps ||
        (n == 2 && !en_is_vowel_ch((char)(token[0] | 32)) && !en_is_vowel_ch((char)(token[1] | 32)))) {
        return en_g2p_spell_ipa(token, d);
    }

    /* 7. Data-driven rule engine (en_rules.bin) */
    char *rr = en_g2p_rule_ipa(r, token);
    if (!rr || !*rr) {
        free(rr);
        return en_g2p_spell_ipa(token, d);
    }
    return rr;
}

/* Check 2-word English bigram in en_dic.bin (lower_tbl) */
static inline const char *en_g2p_find_bigram(const EnG2P *en, const char *w1, const char *w2) {
    if (!en || !en->dic.loaded || !w1 || !w2) return NULL;
    char *l1 = en_lower_dup(w1);
    char *l2 = en_lower_dup(w2);
    size_t n1 = strlen(l1), n2 = strlen(l2);
    char *bg = (char *)en_xmalloc(n1 + 1 + n2 + 1);
    memcpy(bg, l1, n1);
    bg[n1] = ' ';
    memcpy(bg + n1 + 1, l2, n2 + 1);
    const char *hit = en_dict_bsearch(&en->dic, en->dic.lower_tbl, en->dic.n_lower, bg);
    free(bg);
    free(l1);
    free(l2);
    return hit;
}

/* ---- English Number, Ordinal, Year, Decade, Currency & Alphanumeric Expander ---- */

static inline int en_is_digit_ch(unsigned char c) { return c >= '0' && c <= '9'; }

static inline void en_append_under1000(EnBuf *out, int n, int as_ordinal) {
    static const char *const ONES[20] = {
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    };
    static const char *const ORD_ONES[20] = {
        "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
        "seventeenth", "eighteenth", "nineteenth"
    };
    static const char *const TENS[10] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    static const char *const ORD_TENS[10] = {
        "", "", "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth"
    };
    if (n >= 100) {
        if (out->len > 0 && out->data[out->len - 1] != ' ') enbuf_putc(out, ' ');
        enbuf_append(out, ONES[n / 100]);
        enbuf_putc(out, ' ');
        n %= 100;
        enbuf_append(out, (as_ordinal && n == 0) ? "hundredth" : "hundred");
    }
    if (n >= 20) {
        if (out->len > 0 && out->data[out->len - 1] != ' ') enbuf_putc(out, ' ');
        int t = n / 10, o = n % 10;
        if (o == 0 && as_ordinal) {
            enbuf_append(out, ORD_TENS[t]);
        } else {
            enbuf_append(out, TENS[t]);
            if (o > 0) {
                enbuf_putc(out, ' ');
                enbuf_append(out, as_ordinal ? ORD_ONES[o] : ONES[o]);
            }
        }
    } else if (n > 0) {
        if (out->len > 0 && out->data[out->len - 1] != ' ') enbuf_putc(out, ' ');
        enbuf_append(out, as_ordinal ? ORD_ONES[n] : ONES[n]);
    }
}

static inline void en_append_number_words(EnBuf *out, long long val, int as_ordinal) {
    if (val == 0) {
        if (out->len > 0 && out->data[out->len - 1] != ' ') enbuf_putc(out, ' ');
        enbuf_append(out, "zero");
        return;
    }
    if (val < 0) {
        if (out->len > 0 && out->data[out->len - 1] != ' ') enbuf_putc(out, ' ');
        enbuf_append(out, "minus");
        val = -val;
    }
    static const long long SCALES[4] = { 1000000000000LL, 1000000000LL, 1000000LL, 1000LL };
    static const char *const SNAMES[4] = { "trillion", "billion", "million", "thousand" };
    for (int s = 0; s < 4; s++) {
        if (val >= SCALES[s]) {
            long long c = val / SCALES[s];
            val %= SCALES[s];
            en_append_under1000(out, (int)c, 0);
            enbuf_putc(out, ' ');
            enbuf_append(out, (as_ordinal && val == 0 && s == 3) ? "thousandth" : SNAMES[s]);
        }
    }
    if (val > 0) en_append_under1000(out, (int)val, as_ordinal);
}

static inline void en_append_year_words(EnBuf *out, int y, int is_decade) {
    static const char *const DEC_TENS[10] = {
        "", "", "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties"
    };
    int hi = y / 100, lo = y % 100;
    if (y >= 2000 && y <= 2009 && !is_decade) {
        en_append_number_words(out, y, 0);
        return;
    }
    en_append_under1000(out, hi, 0);
    if (lo == 0) {
        enbuf_append(out, " hundred");
    } else if (is_decade && (lo % 10 == 0) && lo >= 20) {
        enbuf_putc(out, ' ');
        enbuf_append(out, DEC_TENS[lo / 10]);
    } else if (lo < 10) {
        enbuf_append(out, " oh");
        en_append_under1000(out, lo, 0);
    } else {
        en_append_under1000(out, lo, 0);
    }
}

static inline char *en_g2p_expand_text(const char *text) {
    if (!text) return en_xstrdup("");
    size_t n = strlen(text);
    EnBuf out;
    enbuf_init(&out, n * 2 + 32);

    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)text[i];

        /* Currency before number ($25, $99.50, £10, €5) */
        const char *curr_sg = NULL, *curr_pl = NULL;
        size_t curr_len = 0;
        if (c == '$') { curr_sg = "dollar"; curr_pl = "dollars"; curr_len = 1; }
        else if (i + 1 < n && c == 0xC2 && (unsigned char)text[i + 1] == 0xA3) { curr_sg = "pound"; curr_pl = "pounds"; curr_len = 2; }
        else if (i + 2 < n && c == 0xE2 && (unsigned char)text[i + 1] == 0x82 && (unsigned char)text[i + 2] == 0xAC) { curr_sg = "euro"; curr_pl = "euros"; curr_len = 3; }

        if (curr_len > 0 && i + curr_len < n && en_is_digit_ch((unsigned char)text[i + curr_len])) {
            i += curr_len;
            char wbuf[32]; size_t wl = 0;
            while (i < n && (en_is_digit_ch((unsigned char)text[i]) || text[i] == ',')) {
                if (text[i] != ',' && wl + 1 < sizeof(wbuf)) wbuf[wl++] = text[i];
                i++;
            }
            wbuf[wl] = '\0';
            long long wv = strtoll(wbuf, NULL, 10);
            en_append_number_words(&out, wv, 0);
            enbuf_putc(&out, ' ');
            enbuf_append(&out, (wv == 1) ? curr_sg : curr_pl);
            if (i + 1 < n && text[i] == '.' && en_is_digit_ch((unsigned char)text[i + 1])) {
                i++;
                char fbuf[8]; size_t fl = 0;
                while (i < n && en_is_digit_ch((unsigned char)text[i])) {
                    if (fl + 1 < sizeof(fbuf)) fbuf[fl++] = text[i];
                    i++;
                }
                fbuf[fl] = '\0';
                long long fv = strtoll(fbuf, NULL, 10);
                if (fv > 0) {
                    enbuf_append(&out, " and");
                    en_append_number_words(&out, fv, 0);
                    enbuf_append(&out, (fv == 1) ? " cent" : " cents");
                }
            }
            enbuf_putc(&out, ' ');
            continue;
        }

        /* Numbers (cardinals, ordinals 1st/2nd/3rd/4th, years 1900..2099, decades 1990s, decimals, %, alphanum G2P/3D/MP3/H2O) */
        if (en_is_digit_ch(c)) {
            int glued_left = (i > 0 && en_ascii_alpha((unsigned char)text[i - 1]));
            size_t start = i;
            char wbuf[32]; size_t wl = 0;
            while (i < n && (en_is_digit_ch((unsigned char)text[i]) ||
                   (text[i] == ',' && i + 3 < n && en_is_digit_ch((unsigned char)text[i + 1]) &&
                    en_is_digit_ch((unsigned char)text[i + 2]) && en_is_digit_ch((unsigned char)text[i + 3])))) {
                if (text[i] != ',' && wl + 1 < sizeof(wbuf)) wbuf[wl++] = text[i];
                i++;
            }
            wbuf[wl] = '\0';
            long long val = strtoll(wbuf, NULL, 10);

            /* Check ordinal suffix (1st, 2nd, 3rd, 4th...) */
            int is_ord = 0;
            if (!glued_left && i + 2 <= n && (i + 2 == n || !en_ascii_alpha((unsigned char)text[i + 2]))) {
                char s0 = (char)(text[i] | 32), s1 = (char)(text[i + 1] | 32);
                if ((s0 == 's' && s1 == 't') || (s0 == 'n' && s1 == 'd') ||
                    (s0 == 'r' && s1 == 'd') || (s0 == 't' && s1 == 'h')) {
                    is_ord = 1;
                    i += 2;
                }
            }
            /* Check decade (1990s, 1980s) */
            int is_dec = 0;
            if (!glued_left && !is_ord && wl == 4 && val >= 1900 && val <= 2099 && (val % 10 == 0) &&
                i < n && (text[i] == 's' || text[i] == 'S') &&
                (i + 1 == n || !en_ascii_alpha((unsigned char)text[i + 1]))) {
                is_dec = 1;
                i++;
            }
            int next_is_dec_dot = (i + 1 < n && text[i] == '.' && en_is_digit_ch((unsigned char)text[i + 1]));
            int is_year = (!glued_left && !is_ord && wl == 4 && val >= 1900 && val <= 2099 &&
                           !next_is_dec_dot && !(i < n && text[i] == '%'));

            if (out.len > 0 && out.data[out.len - 1] != ' ') enbuf_putc(&out, ' ');
            if (is_dec || is_year) {
                en_append_year_words(&out, (int)val, is_dec);
            } else if (wl > 12 || (wl > 1 && wbuf[0] == '0')) {
                for (size_t d = 0; d < wl; d++) {
                    if (d > 0) enbuf_putc(&out, ' ');
                    en_append_number_words(&out, wbuf[d] - '0', 0);
                }
            } else {
                en_append_number_words(&out, val, is_ord);
            }

            /* Decimal part (3.14) */
            if (!is_ord && !is_dec && i + 1 < n && text[i] == '.' && en_is_digit_ch((unsigned char)text[i + 1])) {
                i++;
                enbuf_append(&out, " point");
                while (i < n && en_is_digit_ch((unsigned char)text[i])) {
                    en_append_number_words(&out, text[i] - '0', 0);
                    i++;
                }
            }
            /* Percent sign */
            if (i < n && text[i] == '%') {
                enbuf_append(&out, " percent");
                i++;
            }
            if (i < n && en_ascii_alpha((unsigned char)text[i])) enbuf_putc(&out, ' ');
            (void)start;
            continue;
        }

        enbuf_putc(&out, (char)c);
        i++;
    }
    return out.data;
}

/* Standalone English sentence G2P (with numbers + tech tokens + bigram + homograph + rules) */
static inline char *en_g2p_text_to_ipa(const EnG2P *en, const char *text) {
    if (!text) return en_xstrdup("");
    char *expanded = en_g2p_expand_text(text);
    size_t n = strlen(expanded);
    char **toks = NULL;
    uint8_t *is_p = NULL;
    size_t nt = 0, cap = 0;

    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)expanded[i];
        /* Special tech token: .NET */
        if (c == '.' && i + 4 <= n && memcmp(expanded + i, ".NET", 4) == 0 &&
            (i + 4 == n || !en_ascii_alpha((unsigned char)expanded[i + 4]))) {
            if (nt >= cap) {
                cap = cap ? cap * 2 : 32;
                toks = (char **)realloc(toks, cap * sizeof(char *));
                is_p = (uint8_t *)realloc(is_p, cap);
            }
            toks[nt] = en_xstrdup(".NET");
            is_p[nt++] = 0;
            i += 4;
            continue;
        }
        if (en_ascii_alpha(c)) {
            size_t start = i++;
            while (i < n && (en_ascii_alpha((unsigned char)expanded[i]) ||
                   (expanded[i] == '\'' && i + 1 < n && en_ascii_alpha((unsigned char)expanded[i + 1])))) {
                i++;
            }
            /* Preserve C++, C#, F# */
            if (i - start == 1 && (expanded[start] == 'C' || expanded[start] == 'c') &&
                i + 2 <= n && expanded[i] == '+' && expanded[i + 1] == '+') {
                i += 2;
            } else if (i - start == 1 &&
                       (expanded[start] == 'C' || expanded[start] == 'c' ||
                        expanded[start] == 'F' || expanded[start] == 'f') &&
                       i < n && expanded[i] == '#') {
                i += 1;
            }
            if (nt >= cap) {
                cap = cap ? cap * 2 : 32;
                toks = (char **)realloc(toks, cap * sizeof(char *));
                is_p = (uint8_t *)realloc(is_p, cap);
            }
            size_t tl = i - start;
            toks[nt] = (char *)en_xmalloc(tl + 1);
            memcpy(toks[nt], expanded + start, tl);
            toks[nt][tl] = '\0';
            is_p[nt++] = 0;
        } else if (c == '.' || c == ',' || c == '?' || c == '!' || c == ';' || c == ':') {
            if (nt >= cap) {
                cap = cap ? cap * 2 : 32;
                toks = (char **)realloc(toks, cap * sizeof(char *));
                is_p = (uint8_t *)realloc(is_p, cap);
            }
            toks[nt] = (char *)en_xmalloc(2);
            toks[nt][0] = (char)c;
            toks[nt][1] = '\0';
            is_p[nt++] = 1;
            i++;
        } else {
            i++;
        }
    }
    free(expanded);

    EnBuf out;
    enbuf_init(&out, n * 3 + 32);
    for (size_t k = 0; k < nt; ) {
        if (is_p[k]) {
            enbuf_putc(&out, toks[k][0]);
            k++;
            continue;
        }
        if (k + 1 < nt && !is_p[k + 1]) {
            const char *bg = en_g2p_find_bigram(en, toks[k], toks[k + 1]);
            if (bg) {
                if (out.len > 0 && out.data[out.len - 1] != ' ') enbuf_putc(&out, ' ');
                enbuf_append(&out, bg);
                k += 2;
                continue;
            }
        }
        char *ipa = en_g2p_token_to_ipa_ctx(en, toks[k], (const char *const *)toks, nt, k, 1);
        if (ipa && *ipa) {
            if (out.len > 0 && out.data[out.len - 1] != ' ') enbuf_putc(&out, ' ');
            enbuf_append(&out, ipa);
        }
        free(ipa);
        k++;
    }

    for (size_t k = 0; k < nt; k++) free(toks[k]);
    free(toks);
    free(is_p);
    return out.data;
}
