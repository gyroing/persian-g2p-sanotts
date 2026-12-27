/*
 * train_ezafe.c — Fast pure-C99 trainer for FEZF v2 Persian Ezafe Model
 *
 * Trains a 512 KB (or configurable power-of-2) int8 hashed Averaged Perceptron
 * with 30 contextual features (including prev_ez, word trigrams, and FPOS v1
 * Viterbi POS tags) matching fa_ezafe_model_predict() in include/fa_g2p.h
 * byte-for-byte.
 *
 * Automatically accepts both 3-column (WORD/POS/EZ, e.g. data/fa_corpus.tsv)
 * and 2-column (WORD/EZ, e.g. extracted from CC0 HomoRich) TSV corpora.
 *
 * Build:
 *   cc -O3 -std=c99 -Wall -Wextra -Wpedantic -Wvla -Werror -Iinclude \
 *      tools/train_ezafe.c -lm -o /tmp/train_ezafe
 *
 * Usage:
 *   # Standalone on data/fa_corpus.tsv:
 *   /tmp/train_ezafe --corpus data/fa_corpus.tsv --out dbmo/ezafe_model.bin
 *
 *   # Large-scale training (e.g. 533k CC0 clauses + data/fa_corpus.tsv):
 *   /tmp/train_ezafe --corpus ez_cc0.tsv --extra data/fa_corpus.tsv --buckets 524288 --out dbmo/ezafe_model.bin
 *
 * License: CC BY 4.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fa_g2p.h"

#define N_FEATS_V2 30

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

typedef struct {
    uint32_t fids[N_FEATS_V2];
    uint8_t  y;
    uint8_t  is_dev;
} EzEx;

static void compute_fids_v2(uint32_t mask,
                            const char *wm1, const char *w0, const char *w1, const char *w2,
                            uint8_t pm1, uint8_t p0, uint8_t p1, uint8_t p2,
                            int t0_ez, int t0_adj, int t1_ez, int t1_adj,
                            int prev_ez,
                            uint32_t out[N_FEATS_V2]) {
    char s0_2[24], s0_3[32], s1_2[24], s1_3[32];
    fa_ez_utf8_suffix(w0, 2, s0_2, sizeof(s0_2));
    fa_ez_utf8_suffix(w0, 3, s0_3, sizeof(s0_3));
    fa_ez_utf8_suffix(w1, 2, s1_2, sizeof(s1_2));
    fa_ez_utf8_suffix(w1, 3, s1_3, sizeof(s1_3));
    int is_bos = (wm1[0] == '<') ? 1 : 0;
    int is_eos = (w2[0] == '<') ? 1 : 0;
    char fb[256];
    int k = 0;
    snprintf(fb, sizeof(fb), "p0=%u", (unsigned)p0); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "p1=%u", (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "p01=%u_%u", (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "pm1_01=%u_%u_%u", (unsigned)pm1, (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "p01_2=%u_%u_%u", (unsigned)p0, (unsigned)p1, (unsigned)p2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "pm1_01_2=%u_%u_%u_%u", (unsigned)pm1, (unsigned)p0, (unsigned)p1, (unsigned)p2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "tags=%d%d_%d%d", t0_ez, t0_adj, t1_ez, t1_adj); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "s0_2=%s", s0_2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "s0_3=%s", s0_3); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "s1_2=%s", s1_2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "s1_3=%s", s1_3); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "s0_p1=%s_%u", s0_2, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "p0_s1=%u_%s", (unsigned)p0, s1_2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w0=%s", w0); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w1=%s", w1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w01=%s|%s", w0, w1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w0_p1=%s_%u", w0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "pm1_w0=%u_%s", (unsigned)pm1, w0); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w1_p2=%s_%u", w1, (unsigned)p2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "bos=%d_%u_%u", is_bos, (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "eos=%d_%u_%u", is_eos, (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "p0_w1=%u_%s", (unsigned)p0, w1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "wm1_w0=%s|%s", wm1, w0); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w1_w2=%s|%s", w1, w2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w0_w2=%s|%s", w0, w2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "wm1_01=%s|%s|%s", wm1, w0, w1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "w012=%s|%s|%s", w0, w1, w2); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "pez=%d_%u_%u", prev_ez, (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "pez_w0=%d_%s", prev_ez, w0); out[k++] = fa_ez_fnv1a(fb) & mask;
    snprintf(fb, sizeof(fb), "wm1_p01=%s_%u_%u", wm1, (unsigned)p0, (unsigned)p1); out[k++] = fa_ez_fnv1a(fb) & mask;
}

static EzEx  *g_ex  = NULL;
static size_t g_n   = 0;
static size_t g_cap = 0;

static void push_ex(const EzEx *e) {
    if (g_n == g_cap) {
        g_cap = g_cap ? g_cap * 2 : 65536u;
        g_ex = (EzEx *)realloc(g_ex, g_cap * sizeof(EzEx));
        if (!g_ex) { fprintf(stderr, "error: out of memory\n"); exit(1); }
    }
    g_ex[g_n++] = *e;
}

static void ingest_file(const FaG2P *g2p, const char *path, uint32_t mask, int repeat, int dev_mod) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "error: cannot open %s\n", path); exit(1); }
    char line[8192];
    int sent_idx = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0 || line[0] == '#') continue;

        const char *toks[128];
        uint8_t labs[128];
        int nt = 0;
        char *p = line;
        int ok = 1;
        while (*p && nt < 128) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            char *s = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
            char *sl1 = strchr(s, '/');
            if (!sl1) { ok = 0; break; }
            *sl1 = '\0';
            char *ystr = sl1 + 1;
            char *sl2 = strchr(ystr, '/');
            if (sl2) ystr = sl2 + 1; /* auto-handle both WORD/EZ and WORD/POS/EZ */
            if (ystr[0] != '0' && ystr[0] != '1') { ok = 0; break; }
            toks[nt] = s;
            labs[nt] = (uint8_t)(ystr[0] - '0');
            nt++;
        }
        if (!ok || nt < 2) continue;

        uint8_t cpos[128];
        fa_pos_tag_clause(&g2p->pos, &g2p->fa_dict, toks, (size_t)nt, cpos);

        int t_ez[128], t_adj[128];
        for (int i = 0; i < nt; i++) {
            t_ez[i] = 0;
            t_adj[i] = 0;
            const char *v = fa_dict_find(&g2p->fa_dict, toks[i]);
            if (v) fa_ipa_strip_tags(v, &t_ez[i], &t_adj[i]);
        }

        int is_dev = (dev_mod > 0 && (sent_idx % dev_mod == 0)) ? 1 : 0;
        sent_idx++;
        int reps = is_dev ? 1 : repeat;

        for (int i = 0; i < nt - 1; i++) {
            EzEx ex;
            const char *wm1 = (i > 0) ? toks[i - 1] : "<BOS>";
            const char *w0  = toks[i];
            const char *w1  = toks[i + 1];
            const char *w2  = (i + 2 < nt) ? toks[i + 2] : "<EOS>";
            uint8_t pm1 = (i > 0) ? cpos[i - 1] : 0u;
            uint8_t p0  = cpos[i];
            uint8_t p1  = cpos[i + 1];
            uint8_t p2  = (i + 2 < nt) ? cpos[i + 2] : 0u;
            int prev_ez = (i > 0) ? (int)labs[i - 1] : 0;
            compute_fids_v2(mask, wm1, w0, w1, w2, pm1, p0, p1, p2,
                            t_ez[i], t_adj[i], t_ez[i + 1], t_adj[i + 1], prev_ez, ex.fids);
            ex.y = labs[i];
            ex.is_dev = (uint8_t)is_dev;
            for (int r = 0; r < reps; r++) push_ex(&ex);
        }
    }
    fclose(f);
    fprintf(stderr, "Ingested %s: %d clauses (total examples=%zu)\n", path, sent_idx, g_n);
}

static uint64_t rng_state = 133713371337ULL;
static uint32_t rng_u32(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

int main(int argc, char **argv) {
    const char *corpus_path = "data/fa_corpus.tsv";
    const char *extra_path  = NULL;
    const char *dic_path    = "dbmo/dic_fa.bin";
    const char *homo_path   = "dbmo/homograph.bin";
    const char *rules_path  = "dbmo/fa_rules.bin";
    const char *pos_path    = "dbmo/pos_model.bin";
    const char *out_path    = "dbmo/ezafe_model.bin";
    uint32_t n_buckets      = 524288u;
    int epochs              = 6;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_path = argv[++i];
        else if (strcmp(argv[i], "--extra") == 0 && i + 1 < argc) extra_path = argv[++i];
        else if (strcmp(argv[i], "--dic") == 0 && i + 1 < argc) dic_path = argv[++i];
        else if (strcmp(argv[i], "--homograph") == 0 && i + 1 < argc) homo_path = argv[++i];
        else if (strcmp(argv[i], "--rules") == 0 && i + 1 < argc) rules_path = argv[++i];
        else if (strcmp(argv[i], "--pos") == 0 && i + 1 < argc) pos_path = argv[++i];
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) n_buckets = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
    }

    if (n_buckets == 0u || (n_buckets & (n_buckets - 1u)) != 0u) {
        fprintf(stderr, "error: --buckets must be a power of 2\n");
        return 1;
    }
    uint32_t mask = n_buckets - 1u;

    size_t d_sz = 0, h_sz = 0, r_sz = 0, pos_sz = 0;
    unsigned char *d   = load_bin_file(dic_path, &d_sz);
    unsigned char *h   = load_bin_file(homo_path, &h_sz);
    unsigned char *r   = load_bin_file(rules_path, &r_sz);
    unsigned char *pos = load_bin_file(pos_path, &pos_sz);

    FaG2P g2p;
    if (fa_g2p_init(&g2p, d, d_sz, NULL, 0, h, h_sz, r, r_sz) != 0) return 1;
    if (fa_g2p_init_pos(&g2p, pos, pos_sz) != 0) return 1;

    int dev_mod = extra_path ? 50 : 10;
    ingest_file(&g2p, corpus_path, mask, 1, dev_mod);
    if (extra_path && extra_path[0]) {
        ingest_file(&g2p, extra_path, mask, 15, 0);
    }

    size_t *tr_idx = (size_t *)malloc(g_n * sizeof(size_t));
    size_t *dv_idx = (size_t *)malloc(g_n * sizeof(size_t));
    if (!tr_idx || !dv_idx) { fprintf(stderr, "error: out of memory\n"); return 1; }
    size_t n_tr = 0, n_dv = 0;
    for (size_t i = 0; i < g_n; i++) {
        if (g_ex[i].is_dev) dv_idx[n_dv++] = i;
        else                tr_idx[n_tr++] = i;
    }
    if (n_tr == 0) { fprintf(stderr, "error: no training examples\n"); return 1; }

    double *w   = (double *)calloc(n_buckets, sizeof(double));
    double *acc = (double *)calloc(n_buckets, sizeof(double));
    if (!w || !acc) { fprintf(stderr, "error: out of memory\n"); return 1; }
    double bias = 0.0, acc_bias = 0.0, step = 1.0;

    for (int ep = 0; ep < epochs; ep++) {
        for (size_t i = n_tr - 1; i > 0; i--) {
            size_t j = (size_t)(rng_u32() % (uint32_t)(i + 1));
            size_t tmp = tr_idx[i]; tr_idx[i] = tr_idx[j]; tr_idx[j] = tmp;
        }
        for (size_t k = 0; k < n_tr; k++) {
            const EzEx *e = &g_ex[tr_idx[k]];
            double sc = bias;
            for (int f = 0; f < N_FEATS_V2; f++) sc += w[e->fids[f]];
            double y = e->y ? 1.0 : -1.0;
            double m = e->y ? 1.05 : 1.00;
            if (y * sc < m) {
                double delta = 0.08 * y;
                bias += delta;
                acc_bias += delta * step;
                for (int f = 0; f < N_FEATS_V2; f++) {
                    w[e->fids[f]] += delta;
                    acc[e->fids[f]] += delta * step;
                }
            }
            step += 1.0;
        }
    }

    double avg_bias = bias - acc_bias / step;
    double max_abs = 1e-6;
    for (uint32_t i = 0; i < n_buckets; i++) {
        w[i] = w[i] - acc[i] / step;
        if (fabs(w[i]) > max_abs) max_abs = fabs(w[i]);
    }
    float scale = (float)(max_abs / 127.0);
    int8_t *qw = (int8_t *)malloc(n_buckets);
    if (!qw) { fprintf(stderr, "error: out of memory\n"); return 1; }
    for (uint32_t i = 0; i < n_buckets; i++) {
        double v = w[i] / (double)scale;
        long q = (v >= 0.0) ? (long)(v + 0.5) : (long)(v - 0.5);
        if (q > 127L) q = 127L;
        if (q < -127L) q = -127L;
        qw[i] = (int8_t)q;
    }

    float best_th = 0.0f;
    double best_f1 = -1.0, best_p = 0.0, best_r = 0.0;
    for (int ti = -14; ti <= 14; ti++) {
        float th = (float)ti * 0.05f;
        size_t tp = 0, fp = 0, fn = 0;
        for (size_t k = 0; k < n_dv; k++) {
            const EzEx *e = &g_ex[dv_idx[k]];
            int32_t s = 0;
            for (int f = 0; f < N_FEATS_V2; f++) s += (int32_t)qw[e->fids[f]];
            float sc = (float)avg_bias + scale * (float)s;
            int pred = (sc >= th) ? 1 : 0;
            if (pred && e->y) tp++;
            else if (pred && !e->y) fp++;
            else if (!pred && e->y) fn++;
        }
        double pr = (tp + fp) ? (double)tp / (double)(tp + fp) : 0.0;
        double rc = (tp + fn) ? (double)tp / (double)(tp + fn) : 0.0;
        double f1 = (pr + rc > 0.0) ? 2.0 * pr * rc / (pr + rc) : 0.0;
        if (f1 > best_f1) { best_f1 = f1; best_p = pr; best_r = rc; best_th = th; }
    }

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "error: cannot write %s\n", out_path); return 1; }
    uint32_t ver = 2u;
    float fbias = (float)avg_bias;
    fwrite("FEZF", 1, 4, fo);
    fwrite(&ver, 4, 1, fo);
    fwrite(&n_buckets, 4, 1, fo);
    fwrite(&scale, 4, 1, fo);
    fwrite(&fbias, 4, 1, fo);
    fwrite(&best_th, 4, 1, fo);
    fwrite(qw, 1, n_buckets, fo);
    fclose(fo);

    printf("OK: %s (%.1f KB) | FEZF v2 | buckets=%u | train=%zu dev=%zu | P=%.2f%% R=%.2f%% F1=%.2f%% (th=%+.2f)\n",
           out_path, (24.0 + (double)n_buckets) / 1024.0, n_buckets, n_tr, n_dv,
           best_p * 100.0, best_r * 100.0, best_f1 * 100.0, best_th);

    free(qw); free(acc); free(w); free(dv_idx); free(tr_idx); free(g_ex);
    free(pos); free(r); free(h); free(d);
    return 0;
}
