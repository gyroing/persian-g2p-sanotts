/* fa_tts.c -- Zero-dependency standalone Persian sanoTTS (R7 int8) + Binary G2P
 * Compile-time headers:
 *   fa_g2p.h, cp_id_table.h, front_q8_meta.h, fsd_q8_meta.h
 * Runtime files:
 *   dic_fa.bin, homograph.bin, fa_rules.bin, pos_model.bin, ezafe_model.bin,
 *   en_dic.bin, en_homograph.bin, en_rules.bin, nano/front_q8.bin, nano/model_q8.bin
 *
 * Build:
 *   cc -O3 -std=c99 -Wall -Wextra -Iinclude fa_tts.c -lm -o fa_tts
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "fa_g2p.h"
#include "cp_id_table.h"
#include "front_q8_meta.h"
#include "fsd_q8_meta.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ID_PAD        0
#define ID_BOS        1
#define ID_EOS        2
#define CP_ID_COUNT   ((int)(sizeof(CP_ID) / sizeof(CP_ID[0])))

#define SAMPLE_RATE   22050
#define FSD_HOP       256
#define FSD_N_FFT     1024
#define FSD_BINS      (FSD_N_FFT / 2 + 1)
#define FSD_CODE_DIM  FRONT_AC_OUT
#define FSD_DIM       76
#define FSD_BLOCKS    5
#define FSD_FILM_RANK 12
#define FSD_HEAD_RANK 48
#define FSD_DW_KERNEL 7
#define FSD_PW_HIDDEN 304

#define HOP           FSD_HOP
#define NFFT          FSD_N_FFT
#define TILE          8
#define MAX_TOKENS       2048
#define MAX_CHUNK_TOKENS 300


/* ---- نگاشت IPA به phoneme_id های مدل Piper ---- */

static int cp_lookup(unsigned cp) {
    int lo = 0, hi = CP_ID_COUNT;
    while (lo < hi) {
        int m = lo + ((hi - lo) >> 1);
        if (CP_ID[m].cp < cp) lo = m + 1;
        else hi = m;
    }
    return (lo < CP_ID_COUNT && CP_ID[lo].cp == cp) ? (int)CP_ID[lo].id : -1;
}

/* ق در IPA استاندارد «q» است (G2P و دیکشنری عمداً استاندارد مانده‌اند)، اما مدل Piper
 * با خروجی espeak یعنی «q1» آموزش دیده. این جزئیات مخصوص مدل است، پس فقط همین‌جا و
 * هنگام تبدیل به شناسه، پس از هر q توکنِ «1» افزوده می‌شود. با --no-q1 خاموش می‌شود (برای A/B). */
static int g_q_suffix = 1;

static int cp_extra_id(unsigned cp) {
    if (!g_q_suffix || cp != 'q') return -1;
    return cp_lookup('1');
}

static int ipa_to_ids_ex(const char *ipa, int *out, int cap, int debug_warn) {
    if (cap < 4) return -1;
    int n = 0;
    out[n++] = ID_BOS;
    out[n++] = ID_PAD;

    const char *p = ipa;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;

    int prev_space = 1;
    while (*p) {
        unsigned cp = 0;
        p = utf8_next(p, &cp);
        if (cp == '\t' || cp == '\n' || cp == '\r') cp = ' ';
        if (cp == ' ') {
            if (prev_space) continue;
            prev_space = 1;
        } else {
            prev_space = 0;
        }
        int id = cp_lookup(cp);
        if (id >= 0) {
            int xid = cp_extra_id(cp);
            if (n + (xid >= 0 ? 4 : 2) < cap) {
                out[n++] = id;
                out[n++] = ID_PAD;
                if (xid >= 0) {
                    out[n++] = xid;
                    out[n++] = ID_PAD;
                }
            }
        } else if (debug_warn) {
            fprintf(stderr, "warning: unknown IPA codepoint U+%04X dropped\n", cp);
        }
    }

    int space_id = cp_lookup(' ');
    if (n >= 4 && out[n - 2] == space_id && out[n - 1] == ID_PAD) {
        n -= 2;
    }

    if (n < cap) out[n++] = ID_EOS;
    return n;
}

static int ipa_to_ids(const char *ipa, int *out, int cap) {
    return ipa_to_ids_ex(ipa, out, cap, 0);
}

static int count_ipa_tokens_n(const char *ipa, size_t len) {
    int n = 2; /* BOS + PAD */
    const char *p = ipa;
    const char *end = ipa + len;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    int prev_space = 1;
    int last_was_space = 0;
    while (p < end) {
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx > end) break;
        p = nx;
        if (cp == '\t' || cp == '\n' || cp == '\r') cp = ' ';
        if (cp == ' ') {
            if (prev_space) continue;
            prev_space = 1;
            if (cp_lookup(cp) >= 0) { n += 2; last_was_space = 1; }
        } else {
            prev_space = 0;
            if (cp_lookup(cp) >= 0) { n += 2 + (cp_extra_id(cp) >= 0 ? 2 : 0); last_was_space = 0; }
        }
    }
    if (last_was_space && n >= 4) n -= 2;
    return n + 1; /* EOS */
}



/* ---- نگاشت IPA استاندارد انگلیسی به ۳۱ واجِ مدل Piper فارسی (لایهٔ اختصاصی مدل در fa_tts) ---- */

static void fa_tts_sb_str(StrBuf *dst, const char *s) { while (*s) sb_putc(dst, *s++); }

static void fa_tts_map_en_ipa_to_fa(const char *en_ipa, size_t len, StrBuf *dst) {
    if (!en_ipa || len == 0) return;
    if (dst->len > 0 && dst->data[dst->len - 1] != ' ') sb_putc(dst, ' ');

    const char *p = en_ipa;
    const char *end = en_ipa + len;
    int prev_sp = 1;

    while (p < end) {
        unsigned cp = 0;
        const char *nx = utf8_next(p, &cp);
        if (nx > end) break;

        unsigned cp2 = 0;
        const char *nx2 = (nx < end) ? utf8_next(nx, &cp2) : nx;

        /* 2-codepoint diphthongs & affricates */
        if (cp == 'e' && cp2 == 0x026A) { fa_tts_sb_str(dst, "ej"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'a' && cp2 == 0x026A) { fa_tts_sb_str(dst, "\xC9\x91j"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'o' && cp2 == 0x028A) { sb_putc(dst, 'o'); p = nx2; prev_sp = 0; continue; }
        if (cp == 'a' && cp2 == 0x028A) { fa_tts_sb_str(dst, "\xC9\x91v"); p = nx2; prev_sp = 0; continue; }
        if (cp == 0x0254 && cp2 == 0x026A) { fa_tts_sb_str(dst, "oj"); p = nx2; prev_sp = 0; continue; }
        if (cp == 't' && cp2 == 0x0283) { fa_tts_sb_str(dst, "t\xCA\x83"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'd' && cp2 == 0x0292) { fa_tts_sb_str(dst, "d\xCA\x92"); p = nx2; prev_sp = 0; continue; }

        /* ŋ before k or ɡ -> n (avoids nɡk in think/bank and nɡɡ in finger/english) */
        if (cp == 0x014B && (cp2 == 'k' || cp2 == 0x0261 || cp2 == 'g')) {
            sb_putc(dst, 'n'); p = nx; prev_sp = 0; continue;
        }

        p = nx;
        if (cp == ' ') {
            if (!prev_sp) sb_putc(dst, ' ');
            prev_sp = 1;
            continue;
        }
        prev_sp = 0;

        switch (cp) {
            case 0x02C8: fa_tts_sb_str(dst, "\xCB\x88"); break;
            case 0x02CC: fa_tts_sb_str(dst, "\xCB\x8C"); break;
            case 0x02D0: break; /* i->iː and u->uː already emit ː; skip extra ː to prevent iːː / uːː / ɑː */
            case 0x00E6: sb_putc(dst, 'a'); break;
            case 0x0251: fa_tts_sb_str(dst, "\xC9\x91"); break;
            case 0x0254: sb_putc(dst, 'o'); break;
            case 0x0259: sb_putc(dst, 'a'); break; /* ə (schwa + ʌ in eng-us) -> a (according, about, love) */
            case 0x028C: sb_putc(dst, 'a'); break;
            case 0x025B: sb_putc(dst, 'e'); break;
            case 0x025D: fa_tts_sb_str(dst, "er"); break;
            case 0x026A: sb_putc(dst, 'i'); break;
            case 'i':    fa_tts_sb_str(dst, "i\xCB\x90"); break;
            case 0x028A: sb_putc(dst, 'u'); break;
            case 'u':    fa_tts_sb_str(dst, "u\xCB\x90"); break;
            case 0x026B: sb_putc(dst, 'l'); break;
            case 0x0279: sb_putc(dst, 'r'); break;
            case 0x014B: fa_tts_sb_str(dst, "n\xC9\xA1"); break;
            case 0x03B8: sb_putc(dst, 's'); break;
            case 0x00F0: sb_putc(dst, 'z'); break;
            case 'w':    sb_putc(dst, 'v'); break;
            case 'g':
            case 0x0261: fa_tts_sb_str(dst, "\xC9\xA1"); break;
            case 0x0283: fa_tts_sb_str(dst, "\xCA\x83"); break;
            case 0x0292: fa_tts_sb_str(dst, "\xCA\x92"); break;
            default:
                if (cp < 128) sb_putc(dst, (char)cp);
                break;
        }
    }
}

typedef struct {
    StrBuf piper_ipa;
    int    debug;
} FaTtsStreamCtx;

static void fa_tts_emit_cb(FaLangTag lang, const char *ipa, size_t len, void *user) {
    FaTtsStreamCtx *ctx = (FaTtsStreamCtx *)user;
    if (ctx->debug) {
        const char *tag = (lang == FA_LANG_FA) ? "FA" : (lang == FA_LANG_EN ? "EN" : "P");
        fprintf(stderr, "  [%s] %.*s\n", tag, (int)len, ipa);
    }
    if (lang == FA_LANG_PUNCT && len > 0) {
        sb_append_punct(&ctx->piper_ipa, ipa[0]);
    } else if (lang == FA_LANG_EN) {
        fa_tts_map_en_ipa_to_fa(ipa, len, &ctx->piper_ipa);
    } else if (lang == FA_LANG_FA && len > 0) {
        char *tmp = (char *)xmalloc(len + 1);
        memcpy(tmp, ipa, len);
        tmp[len] = '\0';
        sb_append_clean_ipa(&ctx->piper_ipa, tmp);
        free(tmp);
    }
}


/* ---- بارگذاری فایل ---- */

static unsigned char *load_file(const char *path, size_t *out_size) {
    FILE *fh = fopen(path, "rb");
    if (!fh) {
        fprintf(stderr, "error: cannot open '%s'\n", path);
        return NULL;
    }
    if (fseek(fh, 0, SEEK_END) != 0) { fclose(fh); return NULL; }
    long sz = ftell(fh);
    if (sz <= 0) { fclose(fh); return NULL; }
    rewind(fh);
    unsigned char *buf = (unsigned char *)xmalloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fh) != (size_t)sz) {
        free(buf);
        fclose(fh);
        return NULL;
    }
    fclose(fh);
    if (out_size) *out_size = (size_t)sz;
    return buf;
}


/* ---- بخش ۲: خروجی RAW بافری ---- */

typedef struct {
    FILE  *fp;
    int    as_f32;
    float  gain;
    int16_t s16_buf[1024];
    float   f32_buf[1024];
    int    count;
    size_t total_samples;
} RawOut;

static void raw_flush(RawOut *ro) {
    if (ro->count <= 0) return;
    if (ro->as_f32)
        fwrite(ro->f32_buf, sizeof(float), (size_t)ro->count, ro->fp);
    else
        fwrite(ro->s16_buf, sizeof(int16_t), (size_t)ro->count, ro->fp);
    ro->count = 0;
}

static void raw_push(RawOut *ro, float sample) {
    float v = sample * ro->gain;
    if (ro->as_f32) {
        ro->f32_buf[ro->count++] = v;
    } else {
        float s = v * 32767.0f;
        if (s > 32767.0f) s = 32767.0f;
        if (s < -32768.0f) s = -32768.0f;
        ro->s16_buf[ro->count++] = (int16_t)lrintf(s);
    }
    ro->total_samples++;
    if (ro->count >= 1024) raw_flush(ro);
}

static void raw_push_silence(RawOut *ro, float sec) {
    if (sec <= 0.0f) return;
    size_t n = (size_t)lrintf(sec * (float)SAMPLE_RATE);
    for (size_t i = 0; i < n; i++) raw_push(ro, 0.0f);
    raw_flush(ro);
}


/* ---- بخش ۳: موتور عصبی int8 (sanoTTS R7) ---- */

static const unsigned char *g_front = NULL;
static const unsigned char *g_dec   = NULL;

static inline const signed char *FQ(long o) { return (const signed char *)(g_front + o); }
static inline const float       *FF(long o) { return (const float *)(g_front + o); }
static inline const signed char *DQ(long o) { return (const signed char *)(g_dec + o); }
static inline const float       *DF(long o) { return (const float *)(g_dec + o); }

static inline int fast_round(float y) { return (int)(y + (y >= 0.0f ? 0.5f : -0.5f)); }
static inline float gelu(float x)     { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }
static inline float silu(float x)     { return x / (1.0f + expf(-x)); }

typedef struct {
    float       gather[320];
    signed char qbuf[320];
    int32_t     acc32[320];
} SnScratch;

static SnScratch g_scr;
static int32_t   g_acc_head[FSD_BINS * 3];

static inline int32_t dot_s8(const signed char *a, const signed char *b, int n) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8((const int8_t *)(a + i));
        int8x16_t vb = vld1q_s8((const int8_t *)(b + i));
        acc = vdotq_s32(acc, va, vb);
    }
    int32_t r = vaddvq_s32(acc);
    for (; i < n; i++) r += (int32_t)a[i] * (int32_t)b[i];
    return r;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8((const int8_t *)(a + i));
        int8x16_t vb = vld1q_s8((const int8_t *)(b + i));
        int16x8_t p0 = vmull_s8(vget_low_s8(va),  vget_low_s8(vb));
        int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, p0);
        acc = vpadalq_s16(acc, p1);
    }
    int32x2_t s2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    int32_t r = vget_lane_s32(vpadd_s32(s2, s2), 0);
    for (; i < n; i++) r += (int32_t)a[i] * (int32_t)b[i];
    return r;
#else
    int32_t r = 0;
    for (int i = 0; i < n; i++) r += (int32_t)a[i] * (int32_t)b[i];
    return r;
#endif
}

static void matvec_s8(SnScratch *S, const signed char *act, const signed char *w, int rows, int len) {
    for (int r = 0; r < rows; r++)
        S->acc32[r] = dot_s8(act, w + (size_t)r * (size_t)len, len);
}

static float quant_gather(SnScratch *S, int n, int pad) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = fabsf(S->gather[i]);
        if (v > m) m = v;
    }
    float s = (m > 0.0f) ? m / 127.0f : 1.0f;
    float inv = 1.0f / s;
    for (int i = 0; i < n; i++) S->qbuf[i] = (signed char)fast_round(S->gather[i] * inv);
    for (int i = n; i < pad; i++) S->qbuf[i] = 0;
    return s;
}

static void q1x1_col(const signed char *w8, const float *sc, const float *bi, int pad,
                     const float *x, int xT, int col, float *out, int out_stride,
                     int out_col, int in_ch, int out_ch) {
    SnScratch *S = &g_scr;
    for (int i = 0; i < in_ch; i++) S->gather[i] = x[(size_t)i * xT + col];
    float s_act = quant_gather(S, in_ch, pad);
    matvec_s8(S, S->qbuf, w8, out_ch, pad);
    for (int o = 0; o < out_ch; o++)
        out[(size_t)o * out_stride + out_col] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
}

static void q1x1_q8col(const signed char *w8, const float *sc, const float *bi, int pad,
                       const signed char *col8, float s_act,
                       float *out, int out_stride, int out_col, int out_ch) {
    SnScratch *S = &g_scr;
    matvec_s8(S, col8, w8, out_ch, pad);
    for (int o = 0; o < out_ch; o++)
        out[(size_t)o * out_stride + out_col] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
}

static void qkconv_col(const signed char *w8, const float *sc, const float *bi, int pad,
                       const float *x, int xT, int col, float *out, int out_stride,
                       int out_col, int in_ch, int out_ch, int K) {
    SnScratch *S = &g_scr;
    int half = K / 2;
    for (int i = 0; i < in_ch; i++) {
        for (int k = 0; k < K; k++) {
            int idx = col + k - half;
            S->gather[i * K + k] = (idx >= 0 && idx < xT) ? x[(size_t)i * xT + idx] : 0.0f;
        }
    }
    float s_act = quant_gather(S, in_ch * K, pad);
    matvec_s8(S, S->qbuf, w8, out_ch, pad);
    for (int o = 0; o < out_ch; o++)
        out[(size_t)o * out_stride + out_col] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
}

static void resblock(const signed char *c0w, const float *c0s, const float *c0b, int c0pad,
                     const signed char *c1w, const float *c1s, const float *c1b, int c1pad,
                     float bscale, float *x, float *tmp, int ch, int T, int K) {
    SnScratch *S = &g_scr;
    int half = K / 2;
    for (int t = 0; t < T; t++)
        qkconv_col(c0w, c0s, c0b, c0pad, x, T, t, tmp, T, t, ch, ch, K);
    for (int c = 0; c < ch; c++) {
        float *row = tmp + (size_t)c * T;
        for (int t = 0; t < T; t++) row[t] = silu(row[t]);
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < ch; i++) {
            for (int k = 0; k < K; k++) {
                int idx = t + k - half;
                S->gather[i * K + k] = (idx >= 0 && idx < T) ? tmp[(size_t)i * T + idx] : 0.0f;
            }
        }
        float s_act = quant_gather(S, ch * K, c1pad);
        matvec_s8(S, S->qbuf, c1w, ch, c1pad);
        for (int o = 0; o < ch; o++)
            x[(size_t)o * T + t] += bscale * (s_act * c1s[o] * (float)S->acc32[o] + c1b[o]);
    }
}

static void fft_inv(float *re, float *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / len;
        float wr = (float)cos(ang), wi = (float)sin(ang);
        for (int i = 0; i < n; i += len) {
            float cr = 1.0f, ci = 0.0f;
            for (int k = 0; k < len / 2; k++) {
                int a = i + k, b = i + k + len / 2;
                float xr = re[b] * cr - im[b] * ci;
                float xi = re[b] * ci + im[b] * cr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
                float ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
    }
    float s = 1.0f / (float)n;
    for (int i = 0; i < n; i++) { re[i] *= s; im[i] *= s; }
}

static int synthesize_ids(const int *ids, int n_tokens, float length_scale, RawOut *ro) {
    if (n_tokens <= 0 || n_tokens > MAX_TOKENS) return -1;
    SnScratch *S = &g_scr;

    /* 1. Duration */
    int H = FRONT_DUR_HIDDEN;
    const float *demb = FF(FOFF_DUR_EMB_F32);
    float *dh   = (float *)xmalloc((size_t)H * n_tokens * sizeof(float));
    float *dtmp = (float *)xmalloc((size_t)H * n_tokens * sizeof(float));

    for (int t = 0; t < n_tokens; t++) {
        int did = (ids[t] >= 0 && ids[t] < FRONT_DUR_VOCAB) ? ids[t] : 0;
        for (int h = 0; h < H; h++) S->gather[h] = demb[(size_t)did * H + h];
        S->gather[H]     = (n_tokens > 1) ? (float)t / (float)(n_tokens - 1) : 0.0f;
        S->gather[H + 1] = log1pf((float)n_tokens) / log1pf((float)FRONT_DUR_MAX_TOKENS);
        S->gather[H + 2] = 1.0f;
        float s_act = quant_gather(S, H + 3, FRONT_DUR_PROJ_N16);
        matvec_s8(S, S->qbuf, FQ(FOFF_DUR_PROJ_W8), H, FRONT_DUR_PROJ_N16);
        const float *sc = FF(FOFF_DUR_PROJ_SCALE);
        const float *bi = FF(FOFF_DUR_PROJ_BIAS);
        for (int o = 0; o < H; o++)
            dh[(size_t)o * n_tokens + t] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
    }

    long dur_off[3][7] = {
        {FOFF_DUR_B0_C0_W8, FOFF_DUR_B0_C0_SCALE, FOFF_DUR_B0_C0_BIAS, FOFF_DUR_B0_C1_W8, FOFF_DUR_B0_C1_SCALE, FOFF_DUR_B0_C1_BIAS, FOFF_DUR_B0_SCALE_F32},
        {FOFF_DUR_B1_C0_W8, FOFF_DUR_B1_C0_SCALE, FOFF_DUR_B1_C0_BIAS, FOFF_DUR_B1_C1_W8, FOFF_DUR_B1_C1_SCALE, FOFF_DUR_B1_C1_BIAS, FOFF_DUR_B1_SCALE_F32},
        {FOFF_DUR_B2_C0_W8, FOFF_DUR_B2_C0_SCALE, FOFF_DUR_B2_C0_BIAS, FOFF_DUR_B2_C1_W8, FOFF_DUR_B2_C1_SCALE, FOFF_DUR_B2_C1_BIAS, FOFF_DUR_B2_SCALE_F32},
    };
    for (int b = 0; b < FRONT_DUR_DEPTH; b++) {
        resblock(FQ(dur_off[b][0]), FF(dur_off[b][1]), FF(dur_off[b][2]), FRONT_DUR_B0_C0_N16,
                 FQ(dur_off[b][3]), FF(dur_off[b][4]), FF(dur_off[b][5]), FRONT_DUR_B0_C1_N16,
                 *FF(dur_off[b][6]), dh, dtmp, H, n_tokens, FRONT_DUR_KERNEL);
    }

    int durs[MAX_TOKENS];
    int T = 0;
    {
        const float *os = FF(FOFF_DUR_OUT_SCALE);
        const float *ob = FF(FOFF_DUR_OUT_BIAS);
        for (int t = 0; t < n_tokens; t++) {
            for (int i = 0; i < H; i++) S->gather[i] = dh[(size_t)i * n_tokens + t];
            float s_act = quant_gather(S, H, FRONT_DUR_OUT_N16);
            matvec_s8(S, S->qbuf, FQ(FOFF_DUR_OUT_W8), 1, FRONT_DUR_OUT_N16);
            float logd = s_act * os[0] * (float)S->acc32[0] + ob[0];
            float d = roundf(fmaxf(expf(logd), 1.0f) * length_scale);
            if (d < 1.0f) d = 1.0f;
            if (d > (float)FRONT_DUR_MAX_DURATION) d = (float)FRONT_DUR_MAX_DURATION;
            durs[t] = (int)d;
            T += durs[t];
        }
    }
    free(dh);
    free(dtmp);
    if (T <= 0) return -2;

    /* 2. Acoustic */
    int AH = FRONT_AC_HIDDEN;
    const float *aemb = FF(FOFF_AC_EMB_F32);
    float maxdur = 1.0f;
    for (int t = 0; t < n_tokens; t++)
        if ((float)durs[t] > maxdur) maxdur = (float)durs[t];

    float       *x      = (float *)xmalloc((size_t)FSD_DIM * T * sizeof(float));
    signed char *c8     = (signed char *)xmalloc((size_t)T * Q8_PRE_N16);
    float       *cscale = (float *)xmalloc((size_t)T * sizeof(float));
    float       *ax     = (float *)xmalloc((size_t)AH * T * sizeof(float));
    float       *th     = (float *)xmalloc((size_t)AH * n_tokens * sizeof(float));

    for (int t = 0; t < n_tokens; t++) {
        int aid = (ids[t] >= 0 && ids[t] < FRONT_AC_VOCAB) ? ids[t] : 0;
        for (int h = 0; h < AH; h++) S->gather[h] = aemb[(size_t)aid * AH + h];
        S->gather[AH]     = (n_tokens > 1) ? (float)t / (float)(n_tokens - 1) : 0.0f;
        S->gather[AH + 1] = log1pf((float)durs[t]) / log1pf(maxdur);
        float s_act = quant_gather(S, AH + 2, FRONT_AC_TPROJ_N16);
        matvec_s8(S, S->qbuf, FQ(FOFF_AC_TPROJ_W8), AH, FRONT_AC_TPROJ_N16);
        const float *sc = FF(FOFF_AC_TPROJ_SCALE);
        const float *bi = FF(FOFF_AC_TPROJ_BIAS);
        for (int o = 0; o < AH; o++)
            th[(size_t)o * n_tokens + t] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
    }

    long tb_off[3][7] = {
        {FOFF_AC_TB0_C0_W8, FOFF_AC_TB0_C0_SCALE, FOFF_AC_TB0_C0_BIAS, FOFF_AC_TB0_C1_W8, FOFF_AC_TB0_C1_SCALE, FOFF_AC_TB0_C1_BIAS, FOFF_AC_TB0_SCALE_F32},
        {FOFF_AC_TB1_C0_W8, FOFF_AC_TB1_C0_SCALE, FOFF_AC_TB1_C0_BIAS, FOFF_AC_TB1_C1_W8, FOFF_AC_TB1_C1_SCALE, FOFF_AC_TB1_C1_BIAS, FOFF_AC_TB1_SCALE_F32},
        {FOFF_AC_TB2_C0_W8, FOFF_AC_TB2_C0_SCALE, FOFF_AC_TB2_C0_BIAS, FOFF_AC_TB2_C1_W8, FOFF_AC_TB2_C1_SCALE, FOFF_AC_TB2_C1_BIAS, FOFF_AC_TB2_SCALE_F32},
    };
    for (int b = 0; b < FRONT_AC_TOKEN_DEPTH; b++) {
        resblock(FQ(tb_off[b][0]), FF(tb_off[b][1]), FF(tb_off[b][2]), FRONT_AC_TB0_C0_N16,
                 FQ(tb_off[b][3]), FF(tb_off[b][4]), FF(tb_off[b][5]), FRONT_AC_TB0_C1_N16,
                 *FF(tb_off[b][6]), th, ax, AH, n_tokens, FRONT_AC_KERNEL);
    }

    {
        const signed char *w8 = FQ(FOFF_AC_FPROJ_W8);
        const float *sc = FF(FOFF_AC_FPROJ_SCALE);
        const float *bi = FF(FOFF_AC_FPROJ_BIAS);
        int f = 0;
        for (int tok = 0; tok < n_tokens; tok++) {
            for (int d = 0; d < durs[tok]; d++, f++) {
                for (int h = 0; h < AH; h++) S->gather[h] = th[(size_t)h * n_tokens + tok];
                S->gather[AH]     = (T > 1) ? (float)f / (float)(T - 1) : 0.0f;
                S->gather[AH + 1] = (n_tokens > 1) ? (float)tok / (float)(n_tokens - 1) : 0.0f;
                S->gather[AH + 2] = (durs[tok] > 1) ? (float)d / (float)(durs[tok] - 1) : 0.0f;
                float s_act = quant_gather(S, AH + 3, FRONT_AC_FPROJ_N16);
                matvec_s8(S, S->qbuf, w8, AH, FRONT_AC_FPROJ_N16);
                for (int o = 0; o < AH; o++)
                    ax[(size_t)o * T + f] = s_act * sc[o] * (float)S->acc32[o] + bi[o];
            }
        }
    }

    long fb_off[5][7] = {
        {FOFF_AC_FB0_C0_W8, FOFF_AC_FB0_C0_SCALE, FOFF_AC_FB0_C0_BIAS, FOFF_AC_FB0_C1_W8, FOFF_AC_FB0_C1_SCALE, FOFF_AC_FB0_C1_BIAS, FOFF_AC_FB0_SCALE_F32},
        {FOFF_AC_FB1_C0_W8, FOFF_AC_FB1_C0_SCALE, FOFF_AC_FB1_C0_BIAS, FOFF_AC_FB1_C1_W8, FOFF_AC_FB1_C1_SCALE, FOFF_AC_FB1_C1_BIAS, FOFF_AC_FB1_SCALE_F32},
        {FOFF_AC_FB2_C0_W8, FOFF_AC_FB2_C0_SCALE, FOFF_AC_FB2_C0_BIAS, FOFF_AC_FB2_C1_W8, FOFF_AC_FB2_C1_SCALE, FOFF_AC_FB2_C1_BIAS, FOFF_AC_FB2_SCALE_F32},
        {FOFF_AC_FB3_C0_W8, FOFF_AC_FB3_C0_SCALE, FOFF_AC_FB3_C0_BIAS, FOFF_AC_FB3_C1_W8, FOFF_AC_FB3_C1_SCALE, FOFF_AC_FB3_C1_BIAS, FOFF_AC_FB3_SCALE_F32},
        {FOFF_AC_FB4_C0_W8, FOFF_AC_FB4_C0_SCALE, FOFF_AC_FB4_C0_BIAS, FOFF_AC_FB4_C1_W8, FOFF_AC_FB4_C1_SCALE, FOFF_AC_FB4_C1_BIAS, FOFF_AC_FB4_SCALE_F32},
    };
    for (int b = 0; b < FRONT_AC_DEPTH; b++) {
        resblock(FQ(fb_off[b][0]), FF(fb_off[b][1]), FF(fb_off[b][2]), FRONT_AC_FB0_C0_N16,
                 FQ(fb_off[b][3]), FF(fb_off[b][4]), FF(fb_off[b][5]), FRONT_AC_FB0_C1_N16,
                 *FF(fb_off[b][6]), ax, x, AH, T, FRONT_AC_KERNEL);
    }

    {
        const signed char *ow = FQ(FOFF_AC_OUT_W8);
        const float *os = FF(FOFF_AC_OUT_SCALE);
        const float *ob = FF(FOFF_AC_OUT_BIAS);
        float ccol[64];
        for (int t = 0; t < T; t++) {
            q1x1_col(ow, os, ob, FRONT_AC_OUT_N16, ax, T, t, ccol, 1, 0, AH, FSD_CODE_DIM);
            float m = 0.0f;
            for (int i = 0; i < FSD_CODE_DIM; i++) {
                float v = fabsf(ccol[i]);
                if (v > m) m = v;
            }
            float s = (m > 0.0f) ? m / 127.0f : 1.0f;
            float inv = 1.0f / s;
            signed char *dst = c8 + (size_t)t * Q8_PRE_N16;
            for (int i = 0; i < FSD_CODE_DIM; i++) dst[i] = (signed char)fast_round(ccol[i] * inv);
            for (int i = FSD_CODE_DIM; i < Q8_PRE_N16; i++) dst[i] = 0;
            cscale[t] = s;
        }
    }
    free(ax);
    free(th);

    /* 3. LRC / FSD Decoder */
    for (int t = 0; t < T; t++)
        q1x1_q8col(DQ(Q8OFF_PRE_W8), DF(Q8OFF_PRE_SCALE), DF(Q8OFF_PRE_BIAS), Q8_PRE_N16,
                   c8 + (size_t)t * Q8_PRE_N16, cscale[t], x, T, t, FSD_DIM);

    long q[5][11] = {
        {Q8OFF_B0_DW_W_F32, Q8OFF_B0_DW_B_F32, Q8OFF_B0_NORM_W_F32, Q8OFF_B0_NORM_B_F32, Q8OFF_B0_FILMR_W8, Q8OFF_B0_FILMR_SCALE, Q8OFF_B0_FILMR_BIAS, Q8OFF_B0_FILMO_W8, Q8OFF_B0_FILMO_SCALE, Q8OFF_B0_FILMO_BIAS, Q8OFF_B0_SCALE_F32},
        {Q8OFF_B1_DW_W_F32, Q8OFF_B1_DW_B_F32, Q8OFF_B1_NORM_W_F32, Q8OFF_B1_NORM_B_F32, Q8OFF_B1_FILMR_W8, Q8OFF_B1_FILMR_SCALE, Q8OFF_B1_FILMR_BIAS, Q8OFF_B1_FILMO_W8, Q8OFF_B1_FILMO_SCALE, Q8OFF_B1_FILMO_BIAS, Q8OFF_B1_SCALE_F32},
        {Q8OFF_B2_DW_W_F32, Q8OFF_B2_DW_B_F32, Q8OFF_B2_NORM_W_F32, Q8OFF_B2_NORM_B_F32, Q8OFF_B2_FILMR_W8, Q8OFF_B2_FILMR_SCALE, Q8OFF_B2_FILMR_BIAS, Q8OFF_B2_FILMO_W8, Q8OFF_B2_FILMO_SCALE, Q8OFF_B2_FILMO_BIAS, Q8OFF_B2_SCALE_F32},
        {Q8OFF_B3_DW_W_F32, Q8OFF_B3_DW_B_F32, Q8OFF_B3_NORM_W_F32, Q8OFF_B3_NORM_B_F32, Q8OFF_B3_FILMR_W8, Q8OFF_B3_FILMR_SCALE, Q8OFF_B3_FILMR_BIAS, Q8OFF_B3_FILMO_W8, Q8OFF_B3_FILMO_SCALE, Q8OFF_B3_FILMO_BIAS, Q8OFF_B3_SCALE_F32},
        {Q8OFF_B4_DW_W_F32, Q8OFF_B4_DW_B_F32, Q8OFF_B4_NORM_W_F32, Q8OFF_B4_NORM_B_F32, Q8OFF_B4_FILMR_W8, Q8OFF_B4_FILMR_SCALE, Q8OFF_B4_FILMR_BIAS, Q8OFF_B4_FILMO_W8, Q8OFF_B4_FILMO_SCALE, Q8OFF_B4_FILMO_BIAS, Q8OFF_B4_SCALE_F32},
    };
    long qpw[5][6] = {
        {Q8OFF_B0_PW0_W8, Q8OFF_B0_PW0_SCALE, Q8OFF_B0_PW0_BIAS, Q8OFF_B0_PW1_W8, Q8OFF_B0_PW1_SCALE, Q8OFF_B0_PW1_BIAS},
        {Q8OFF_B1_PW0_W8, Q8OFF_B1_PW0_SCALE, Q8OFF_B1_PW0_BIAS, Q8OFF_B1_PW1_W8, Q8OFF_B1_PW1_SCALE, Q8OFF_B1_PW1_BIAS},
        {Q8OFF_B2_PW0_W8, Q8OFF_B2_PW0_SCALE, Q8OFF_B2_PW0_BIAS, Q8OFF_B2_PW1_W8, Q8OFF_B2_PW1_SCALE, Q8OFF_B2_PW1_BIAS},
        {Q8OFF_B3_PW0_W8, Q8OFF_B3_PW0_SCALE, Q8OFF_B3_PW0_BIAS, Q8OFF_B3_PW1_W8, Q8OFF_B3_PW1_SCALE, Q8OFF_B3_PW1_BIAS},
        {Q8OFF_B4_PW0_W8, Q8OFF_B4_PW0_SCALE, Q8OFF_B4_PW0_BIAS, Q8OFF_B4_PW1_W8, Q8OFF_B4_PW1_SCALE, Q8OFF_B4_PW1_BIAS},
    };

    float tile_c[FSD_DIM * TILE];
    float tile_h2[FSD_PW_HIDDEN * TILE];
    float tile_f2[(FSD_FILM_RANK + 2 * FSD_DIM) * TILE];
    float halo[8][FSD_DIM];
    float halo_next[8][FSD_DIM];

    for (int bi = 0; bi < FSD_BLOCKS; bi++) {
        const float *dww = DF(q[bi][0]);
        const float *dwb = DF(q[bi][1]);
        const float *nw  = DF(q[bi][2]);
        const float *nb2 = DF(q[bi][3]);
        float bscale     = *DF(q[bi][10]);
        int half         = FSD_DW_KERNEL / 2;

        double mean_d = 0.0, sq_d = 0.0;
        for (int ch = 0; ch < FSD_DIM; ch++) {
            const float *wr = dww + (size_t)ch * FSD_DW_KERNEL;
            const float *xr = x + (size_t)ch * T;
            for (int t = 0; t < T; t++) {
                float a2 = dwb[ch];
                for (int k = 0; k < FSD_DW_KERNEL; k++) {
                    int idx = t + k - half;
                    if (idx >= 0 && idx < T) a2 += wr[k] * xr[idx];
                }
                mean_d += a2;
                sq_d   += (double)a2 * a2;
            }
        }
        size_t nel = (size_t)FSD_DIM * T;
        mean_d /= (double)nel;
        double var_d = sq_d / (double)nel - mean_d * mean_d;
        float mean = (float)mean_d;
        float ninv = (float)(1.0 / sqrt(var_d + 1e-5));

        const signed char *fr_w  = DQ(q[bi][4]);
        const float       *fr_s  = DF(q[bi][5]);
        const float       *fr_b  = DF(q[bi][6]);
        const signed char *fo_w  = DQ(q[bi][7]);
        const float       *fo_s  = DF(q[bi][8]);
        const float       *fo_b  = DF(q[bi][9]);
        const signed char *pw0_w = DQ(qpw[bi][0]);
        const float       *pw0_s = DF(qpw[bi][1]);
        const float       *pw0_b = DF(qpw[bi][2]);
        const signed char *pw1_w = DQ(qpw[bi][3]);
        const float       *pw1_s = DF(qpw[bi][4]);
        const float       *pw1_b = DF(qpw[bi][5]);

        for (int t0 = 0; t0 < T; t0 += TILE) {
            int TL = (t0 + TILE <= T) ? TILE : (T - t0);
            for (int k = 0; k < half; k++) {
                int col2 = t0 + TL - half + k;
                for (int ch = 0; ch < FSD_DIM; ch++)
                    halo_next[k][ch] = (col2 >= 0 && col2 < T) ? x[(size_t)ch * T + col2] : 0.0f;
            }

            for (int t = 0; t < TL; t++) {
                int col = t0 + t;
                for (int ch = 0; ch < FSD_DIM; ch++) {
                    const float *wr = dww + (size_t)ch * FSD_DW_KERNEL;
                    const float *xr = x + (size_t)ch * T;
                    float a2 = dwb[ch];
                    for (int k = 0; k < FSD_DW_KERNEL; k++) {
                        int idx = col + k - half;
                        if (idx < 0 || idx >= T) continue;
                        float v = xr[idx];
                        if (idx < t0) {
                            int h = idx - (t0 - half);
                            if (h >= 0) v = halo[h][ch];
                        }
                        a2 += wr[k] * v;
                    }
                    tile_c[(size_t)ch * TL + t] = (a2 - mean) * ninv * nw[ch] + nb2[ch];
                }
            }

            float *red = tile_f2;
            float *fo  = tile_f2 + (size_t)FSD_FILM_RANK * TL;
            for (int t = 0; t < TL; t++) {
                q1x1_q8col(fr_w, fr_s, fr_b, Q8_B0_FILMR_N16,
                           c8 + (size_t)(t0 + t) * Q8_PRE_N16, cscale[t0 + t],
                           red, TL, t, FSD_FILM_RANK);
                q1x1_col(fo_w, fo_s, fo_b, Q8_B0_FILMO_N16,
                         red, TL, t, fo, TL, t, FSD_FILM_RANK, 2 * FSD_DIM);
                for (int ch = 0; ch < FSD_DIM; ch++) {
                    size_t li = (size_t)ch * TL + t;
                    tile_c[li] = tile_c[li] * (1.0f + fo[li]) + fo[(size_t)(FSD_DIM + ch) * TL + t];
                }
                q1x1_col(pw0_w, pw0_s, pw0_b, Q8_B0_PW0_N16,
                         tile_c, TL, t, tile_h2, TL, t, FSD_DIM, FSD_PW_HIDDEN);
                for (int i = 0; i < FSD_PW_HIDDEN; i++) {
                    size_t li = (size_t)i * TL + t;
                    tile_h2[li] = gelu(tile_h2[li]);
                }
                for (int i = 0; i < FSD_PW_HIDDEN; i++) S->gather[i] = tile_h2[(size_t)i * TL + t];
                float s_act = quant_gather(S, FSD_PW_HIDDEN, Q8_B0_PW1_N16);
                matvec_s8(S, S->qbuf, pw1_w, FSD_DIM, Q8_B0_PW1_N16);
                for (int ch = 0; ch < FSD_DIM; ch++)
                    x[(size_t)ch * T + t0 + t] += bscale * (s_act * pw1_s[ch] * (float)S->acc32[ch] + pw1_b[ch]);
            }
            memcpy(halo, halo_next, sizeof(halo));
        }
    }

    /* 4. Head + Real-IFFT + Ring OLA */
    float win[NFFT], fre[NFFT], fim[NFFT], ring[NFFT];
    float cwre[NFFT / 2], cwim[NFFT / 2], zre[NFFT / 2], zim[NFFT / 2];
    float env_inv[HOP];
    float hhcol[FSD_HEAD_RANK], hp1[FSD_BINS * 3];

    for (int i = 0; i < NFFT; i++) {
        double v = sin(M_PI * i / NFFT);
        win[i] = (float)(v * v);
    }
    for (int k = 0; k < NFFT / 2; k++) {
        cwre[k] = (float)cos(2.0 * M_PI * k / NFFT);
        cwim[k] = (float)sin(2.0 * M_PI * k / NFFT);
    }
    for (int r = 0; r < HOP; r++) {
        float e = 0.0f;
        for (int j = 0; j < NFFT / HOP; j++) {
            float w2 = win[r + j * HOP];
            e += w2 * w2;
        }
        env_inv[r] = (e > 1e-11f) ? 1.0f / e : 0.0f;
    }
    memset(ring, 0, sizeof(ring));

    const signed char *hi_w = DQ(Q8OFF_HEAD_IN_W8);
    const float       *hi_s = DF(Q8OFF_HEAD_IN_SCALE);
    const float       *hi_b = DF(Q8OFF_HEAD_IN_BIAS);
    const signed char *ho_w = DQ(Q8OFF_HEAD_OUT_W8);
    const float       *ho_s = DF(Q8OFF_HEAD_OUT_SCALE);
    const float       *ho_b = DF(Q8OFF_HEAD_OUT_BIAS);

    for (int t = 0; t < T; t++) {
        for (int i = 0; i < FSD_DIM; i++) S->gather[i] = x[(size_t)i * T + t];
        float s_act = quant_gather(S, FSD_DIM, Q8_HEAD_IN_N16);
        matvec_s8(S, S->qbuf, hi_w, FSD_HEAD_RANK, Q8_HEAD_IN_N16);
        for (int o = 0; o < FSD_HEAD_RANK; o++)
            hhcol[o] = gelu(s_act * hi_s[o] * (float)S->acc32[o] + hi_b[o]);

        float m2 = 0.0f;
        for (int i = 0; i < FSD_HEAD_RANK; i++) {
            float v = fabsf(hhcol[i]);
            if (v > m2) m2 = v;
        }
        float s2 = (m2 > 0.0f) ? m2 / 127.0f : 1.0f;
        float inv2 = 1.0f / s2;
        for (int i = 0; i < FSD_HEAD_RANK; i++) S->qbuf[i] = (signed char)fast_round(hhcol[i] * inv2);
        for (int i = FSD_HEAD_RANK; i < Q8_HEAD_OUT_N16; i++) S->qbuf[i] = 0;

        for (int r = 0; r < FSD_BINS * 3; r++)
            g_acc_head[r] = dot_s8(S->qbuf, ho_w + (size_t)r * Q8_HEAD_OUT_N16, Q8_HEAD_OUT_N16);
        for (int o = 0; o < FSD_BINS * 3; o++)
            hp1[o] = s2 * ho_s[o] * (float)g_acc_head[o] + ho_b[o];

        for (int k = 0; k < FSD_BINS; k++) {
            float m = hp1[k];
            if (m < -12.0f) m = -12.0f;
            if (m > 8.0f)   m = 8.0f;
            m = expf(m);
            if (m < 1e-7f) m = 1e-7f;
            float pr = hp1[FSD_BINS + k], pi = hp1[2 * FSD_BINS + k];
            float nrm = sqrtf(pr * pr + pi * pi);
            if (nrm < 1e-6f) nrm = 1e-6f;
            fre[k] = m * pr / nrm;
            fim[k] = m * pi / nrm;
        }
        /* بخش موهومی DC و Nyquist در real-IFFT باید صفر باشد */
        fim[0] = 0.0f;
        fim[NFFT / 2] = 0.0f;

        for (int k = 0; k < NFFT / 2; k++) {
            float xr = fre[k], xi = fim[k];
            float mr = fre[NFFT / 2 - k], mi = fim[NFFT / 2 - k];
            float ar = 0.5f * (xr + mr), ai = 0.5f * (xi - mi);
            float dr = xr - mr, di = xi + mi;
            float br = 0.5f * (dr * cwre[k] - di * cwim[k]);
            float bi2 = 0.5f * (dr * cwim[k] + di * cwre[k]);
            zre[k] = ar - bi2;
            zim[k] = ai + br;
        }
        fft_inv(zre, zim, NFFT / 2);
        for (int n = 0; n < NFFT / 2; n++) {
            fre[2 * n]     = zre[n];
            fre[2 * n + 1] = zim[n];
        }

        int base = t * HOP;
        for (int i = 0; i < NFFT; i++) ring[(base + i) & (NFFT - 1)] += fre[i] * win[i];

        int emit_from = base, emit_to = base + HOP;
        if (t == T - 1) emit_to = T * HOP + NFFT / 2;
        int interior_from = NFFT - HOP;
        int interior_to   = (T - 1) * HOP + HOP;

        for (int s = emit_from; s < emit_to; s++) {
            int out_idx = s - NFFT / 2;
            if (out_idx >= 0 && out_idx < T * HOP) {
                float sample;
                if (s >= interior_from && s < interior_to) {
                    sample = ring[s & (NFFT - 1)] * env_inv[s & (HOP - 1)];
                } else {
                    float e = 0.0f;
                    int j0 = (s - NFFT + HOP) / HOP;
                    if (j0 < 0) j0 = 0;
                    for (int j = j0; j <= s / HOP && j < T; j++) {
                        float w2 = win[s - j * HOP];
                        e += w2 * w2;
                    }
                    sample = (e > 1e-11f) ? ring[s & (NFFT - 1)] / e : 0.0f;
                }
                raw_push(ro, sample);
            }
            ring[s & (NFFT - 1)] = 0.0f;
        }
    }

    raw_flush(ro);
    free(x);
    free(c8);
    free(cscale);
    return T;
}

static int has_more_ipa_content(const char *p) {
    while (*p) {
        if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') return 1;
        p++;
    }
    return 0;
}

static int synthesize_ipa_subclause(const char *seg, size_t len, float length_scale,
                                    float sentence_silence, RawOut *ro, int has_more_after) {
    int total_frames = 0;
    const char *cur = seg;
    const char *end = seg + len;

    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) cur++;
        if (cur >= end) break;

        size_t rem = (size_t)(end - cur);
        size_t take = rem;
        int split_on_comma = 0;

        if (count_ipa_tokens_n(cur, rem) > MAX_CHUNK_TOKENS) {
            /* پیدا کردن بهترین نقطهٔ برش زیر MAX_CHUNK_TOKENS (ابتدا کاما، سپس فاصله) */
            const char *best_comma = NULL;
            const char *best_space = NULL;
            const char *best_any   = NULL;

            int tok_cnt = 2; /* BOS + PAD */
            int prev_sp = 1;
            const char *q = cur;
            while (q < end) {
                unsigned cp = 0;
                const char *nx = utf8_next(q, &cp);
                if (nx > end) break;
                unsigned norm_cp = (cp == '\t' || cp == '\n' || cp == '\r') ? ' ' : cp;
                int add = 0;
                if (norm_cp == ' ') {
                    if (!prev_sp && cp_lookup(' ') >= 0) add = 2;
                    prev_sp = 1;
                } else {
                    prev_sp = 0;
                    if (cp_lookup(norm_cp) >= 0) add = 2 + (cp_extra_id(norm_cp) >= 0 ? 2 : 0);
                }
                if (tok_cnt + add + 1 > MAX_CHUNK_TOKENS) break;
                tok_cnt += add;
                q = nx;
                best_any = q;
                if (norm_cp == ',') best_comma = q;
                else if (norm_cp == ' ') best_space = q;
            }

            if (best_comma && best_comma > cur) {
                take = (size_t)(best_comma - cur);
                split_on_comma = 1;
            } else if (best_space && best_space > cur) {
                take = (size_t)(best_space - cur);
            } else if (best_any && best_any > cur) {
                take = (size_t)(best_any - cur);
            } else {
                unsigned dummy = 0;
                const char *nx = utf8_next(cur, &dummy);
                take = (nx > cur && nx <= end) ? (size_t)(nx - cur) : 1;
            }
        }

        char *sub = (char *)xmalloc(take + 1);
        memcpy(sub, cur, take);
        sub[take] = '\0';

        int c_ids[MAX_TOKENS];
        int n_c = ipa_to_ids(sub, c_ids, MAX_TOKENS);
        free(sub);

        if (n_c > 3) {
            int f = synthesize_ids(c_ids, n_c, length_scale, ro);
            if (f > 0) total_frames += f;
            int more_inside = (cur + take < end);
            if (split_on_comma && (more_inside || has_more_after)) {
                raw_push_silence(ro, sentence_silence * 0.35f);
            }
        }
        cur += take;
    }
    return total_frames;
}

static int synthesize_ipa_chunked(const char *ipa, float length_scale,
                                  float sentence_silence, RawOut *ro,
                                  int debug, int *total_ids_out) {
    int total_ids = count_ipa_tokens_n(ipa, strlen(ipa));
    if (total_ids_out) *total_ids_out = total_ids;

    if (debug) {
        int dbg_ids[MAX_TOKENS];
        int n_dbg = ipa_to_ids_ex(ipa, dbg_ids, MAX_TOKENS, 1);
        fprintf(stderr, "IPA: %s\nIDs (%d):", ipa, total_ids);
        for (int i = 0; i < n_dbg; i++) fprintf(stderr, " %d", dbg_ids[i]);
        if (total_ids > n_dbg) fprintf(stderr, " ... (total %d, chunked <= %d)", total_ids, MAX_CHUNK_TOKENS);
        fprintf(stderr, "\n");
    }

    if (total_ids <= 3) return -1;

    int total_frames = 0;
    const char *start = ipa;
    const char *p = ipa;
    while (1) {
        char c = *p;
        int at_end = (c == '\0');
        int is_brk = (!at_end && is_sentence_break_punct(c));
        if (at_end || is_brk) {
            const char *end = is_brk ? (p + 1) : p;
            size_t len = (size_t)(end - start);
            if (len > 0) {
                int more_after = is_brk && has_more_ipa_content(p + 1);
                int f = synthesize_ipa_subclause(start, len, length_scale, sentence_silence, ro, more_after);
                if (f > 0) {
                    total_frames += f;
                    if (more_after) {
                        float pause_sec = (c == ';' || c == ':')
                                          ? (sentence_silence * 0.55f)
                                          : sentence_silence;
                        raw_push_silence(ro, pause_sec);
                    }
                }
            }
            if (at_end) break;
            start = p + 1;
        }
        p++;
    }
    return total_frames > 0 ? total_frames : -1;
}


/* ---- بخش ۴: CLI ---- */

static char *read_stdin_all(void) {
    size_t cap = 4096, len = 0;
    char *buf = (char *)xmalloc(cap);
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
            if (!buf) exit(1);
        }
        size_t n = fread(buf + len, 1, 1024, stdin);
        len += n;
        if (n < 1024) break;
    }
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) len--;
    buf[len] = '\0';
    return buf;
}

static void join_dir_file(char *out, size_t out_sz, const char *dir, const char *name) {
    if (!dir || !*dir || strcmp(dir, ".") == 0) {
        snprintf(out, out_sz, "%s", name);
        return;
    }
    size_t dlen = strlen(dir);
    char last = dir[dlen - 1];
    if (last == '/' || last == '\\') {
        snprintf(out, out_sz, "%s%s", dir, name);
    } else {
        snprintf(out, out_sz, "%s/%s", dir, name);
    }
}

static const char *pick_path(const char *override_path, const char *base_dir,
                             const char *default_name, char *buf, size_t buf_sz) {
    if (override_path && *override_path) return override_path;
    join_dir_file(buf, buf_sz, base_dir, default_name);
    return buf;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options] [text]\n"
        "  -m <dir>    base model dir for G2P bins & nano/{front_q8,model_q8}.bin (default: .)\n"
        "  -d <file>   override dic_fa.bin path (default: <model_dir>/dic_fa.bin)\n"
        "  -H <file>   override homograph.bin path (default: <model_dir>/homograph.bin)\n"
        "  -r <file>   override fa_rules.bin path (default: <model_dir>/fa_rules.bin)\n"
        "  -P <file>   override pos_model.bin path (default: <model_dir>/pos_model.bin)\n"
        "  -Z <file>   override ezafe_model.bin path (default: <model_dir>/ezafe_model.bin)\n"
        "  -L <file>   override en_dic.bin path (default: <model_dir>/en_dic.bin)\n"
        "  -E <file>   override en_homograph.bin path (default: <model_dir>/en_homograph.bin)\n"
        "  -R <file>   override en_rules.bin path (default: <model_dir>/en_rules.bin)\n"
        "  -o <file>   output RAW PCM file (default: stdout)\n"
        "  -l <float>  length scale (default: 1.0)\n"
        "  -s <float>  sentence silence in seconds (default: 0.22)\n"
        "  -g <float>  output gain (default: 1.0)\n"
        "  --f32       output raw 32-bit float PCM instead of s16le\n"
        "  --no-q1     do not append the '1' token after 'q' (default: q -> q1, as in the Piper training data)\n"
        "  --debug     print IPA and IDs to stderr\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_dir  = ".";
    const char *dic_arg     = NULL;
    const char *ldic_arg    = NULL;
    const char *homo_arg    = NULL;
    const char *rules_arg   = NULL;
    const char *pos_arg     = NULL;
    const char *ez_arg      = NULL;
    const char *en_homo_arg = NULL;
    const char *en_rule_arg = NULL;
    const char *out_path   = "-";
    const char *text_arg   = NULL;
    float length_scale     = 1.0f;
    float sentence_sil     = 0.22f;
    float gain             = 1.0f;
    int as_f32             = 0;
    int debug              = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)      model_dir    = argv[++i];
        else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) dic_arg      = argv[++i];
        else if ((strcmp(argv[i], "-L") == 0 || strcmp(argv[i], "--en-dic") == 0) && i + 1 < argc) ldic_arg = argv[++i];
        else if ((strcmp(argv[i], "-E") == 0 || strcmp(argv[i], "--en-homo") == 0) && i + 1 < argc) en_homo_arg = argv[++i];
        else if ((strcmp(argv[i], "-R") == 0 || strcmp(argv[i], "--en-rules") == 0) && i + 1 < argc) en_rule_arg = argv[++i];
        else if (strcmp(argv[i], "-H") == 0 && i + 1 < argc) homo_arg     = argv[++i];
        else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) rules_arg    = argv[++i];
        else if (strcmp(argv[i], "-P") == 0 && i + 1 < argc) pos_arg      = argv[++i];
        else if (strcmp(argv[i], "-Z") == 0 && i + 1 < argc) ez_arg       = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path     = argv[++i];
        else if (strcmp(argv[i], "-l") == 0 && i + 1 < argc) length_scale = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) sentence_sil = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "-g") == 0 && i + 1 < argc) gain         = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--f32") == 0)              as_f32       = 1;
        else if (strcmp(argv[i], "--no-q1") == 0)            g_q_suffix   = 0;
        else if (strcmp(argv[i], "--debug") == 0)            debug        = 1;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else if (!text_arg) text_arg = argv[i];
        else { usage(argv[0]); return 1; }
    }

    char *stdin_text = NULL;
    const char *text = text_arg;
    if (!text) {
        stdin_text = read_stdin_all();
        text = stdin_text;
    }
    if (!text || !*text) {
        fprintf(stderr, "error: empty input text\n");
        free(stdin_text);
        return 1;
    }

    char front_path[512], dec_path[512];
    char dic_path_buf[512], ldic_path_buf[512], homo_path_buf[512], rules_path_buf[512], pos_path_buf[512], ez_path_buf[512];
    char en_homo_buf_path[512], en_rule_buf_path[512];

    join_dir_file(front_path, sizeof(front_path), model_dir, "nano/front_q8.bin");
    {
        FILE *probe = fopen(front_path, "rb");
        if (probe) fclose(probe);
        else join_dir_file(front_path, sizeof(front_path), model_dir, "front_q8.bin");
    }
    join_dir_file(dec_path, sizeof(dec_path), model_dir, "nano/model_q8.bin");
    {
        FILE *probe = fopen(dec_path, "rb");
        if (probe) fclose(probe);
        else join_dir_file(dec_path, sizeof(dec_path), model_dir, "model_q8.bin");
    }

    const char *use_dic     = pick_path(dic_arg,     model_dir, "dic_fa.bin",       dic_path_buf,     sizeof(dic_path_buf));
    const char *use_ldic    = pick_path(ldic_arg,    model_dir, "en_dic.bin",       ldic_path_buf,    sizeof(ldic_path_buf));
    const char *use_homo    = pick_path(homo_arg,    model_dir, "homograph.bin",    homo_path_buf,    sizeof(homo_path_buf));
    const char *use_rules   = pick_path(rules_arg,   model_dir, "fa_rules.bin",     rules_path_buf,   sizeof(rules_path_buf));
    const char *use_pos     = pick_path(pos_arg,     model_dir, "pos_model.bin",    pos_path_buf,     sizeof(pos_path_buf));
    const char *use_ez      = pick_path(ez_arg,      model_dir, "ezafe_model.bin",  ez_path_buf,      sizeof(ez_path_buf));
    const char *use_en_homo = pick_path(en_homo_arg, model_dir, "en_homograph.bin", en_homo_buf_path, sizeof(en_homo_buf_path));
    const char *use_en_rule = pick_path(en_rule_arg, model_dir, "en_rules.bin",     en_rule_buf_path, sizeof(en_rule_buf_path));

    size_t fsz = 0, dsz = 0, dict_sz = 0;
    unsigned char *front_buf = load_file(front_path, &fsz);
    unsigned char *dec_buf   = load_file(dec_path,   &dsz);
    unsigned char *dict_buf  = load_file(use_dic,    &dict_sz);
    if (!front_buf || !dec_buf || !dict_buf) return 1;

    if (fsz != FRONT_MODEL_BYTES || dsz != Q8_MODEL_BYTES) {
        fprintf(stderr, "error: bin size mismatch (front %zu vs %u, dec %zu vs %u)\n",
                fsz, (unsigned)FRONT_MODEL_BYTES, dsz, (unsigned)Q8_MODEL_BYTES);
        return 1;
    }
    g_front = front_buf;
    g_dec   = dec_buf;

    size_t ldic_sz = 0, en_homo_sz = 0, en_rule_sz = 0, homo_sz = 0, rules_sz = 0;
    unsigned char *ldic_buf    = NULL;
    unsigned char *en_homo_buf = NULL;
    unsigned char *en_rule_buf = NULL;

    if (ldic_arg && *ldic_arg) {
        ldic_buf = load_file(use_ldic, &ldic_sz);
        if (!ldic_buf) return 1;
    } else {
        FILE *probe = fopen(use_ldic, "rb");
        if (probe) {
            fclose(probe);
            ldic_buf = load_file(use_ldic, &ldic_sz);
        } else {
            char legacy_buf[512];
            join_dir_file(legacy_buf, sizeof(legacy_buf), model_dir, "latin_dic.bin");
            probe = fopen(legacy_buf, "rb");
            if (probe) {
                fclose(probe);
                ldic_buf = load_file(legacy_buf, &ldic_sz);
            }
        }
    }

    if (en_homo_arg && *en_homo_arg) {
        en_homo_buf = load_file(use_en_homo, &en_homo_sz);
        if (!en_homo_buf) return 1;
    } else {
        FILE *probe = fopen(use_en_homo, "rb");
        if (probe) {
            fclose(probe);
            en_homo_buf = load_file(use_en_homo, &en_homo_sz);
        }
    }

    if (en_rule_arg && *en_rule_arg) {
        en_rule_buf = load_file(use_en_rule, &en_rule_sz);
        if (!en_rule_buf) return 1;
    } else {
        FILE *probe = fopen(use_en_rule, "rb");
        if (probe) {
            fclose(probe);
            en_rule_buf = load_file(use_en_rule, &en_rule_sz);
        }
    }

    unsigned char *homo_buf  = load_file(use_homo,  &homo_sz);
    unsigned char *rules_buf = NULL;
    if (rules_arg && *rules_arg) {
        rules_buf = load_file(use_rules, &rules_sz);
    } else {
        FILE *probe = fopen(use_rules, "rb");
        if (probe) {
            fclose(probe);
            rules_buf = load_file(use_rules, &rules_sz);
        } else {
            char legacy_r[512];
            join_dir_file(legacy_r, sizeof(legacy_r), model_dir, "g2p_rules.bin");
            rules_buf = load_file(legacy_r, &rules_sz);
        }
    }
    if (!homo_buf || !rules_buf) return 1;

    size_t pos_sz = 0, ez_sz = 0;
    unsigned char *pos_buf = NULL, *ez_buf = NULL;
    if (pos_arg && *pos_arg) {
        pos_buf = load_file(use_pos, &pos_sz);
        if (!pos_buf) return 1;
    } else {
        FILE *probe = fopen(use_pos, "rb");
        if (probe) { fclose(probe); pos_buf = load_file(use_pos, &pos_sz); }
    }
    if (ez_arg && *ez_arg) {
        ez_buf = load_file(use_ez, &ez_sz);
        if (!ez_buf) return 1;
    } else {
        FILE *probe = fopen(use_ez, "rb");
        if (probe) { fclose(probe); ez_buf = load_file(use_ez, &ez_sz); }
    }

    FaG2P g2p;
    int g2p_rc = fa_g2p_init(&g2p,
                             dict_buf, dict_sz,
                             NULL, 0,
                             homo_buf, homo_sz,
                             rules_buf, rules_sz);
    if (g2p_rc != 0) {
        fprintf(stderr, "error: fa_g2p_init failed (code=%d)\n", g2p_rc);
        return 1;
    }
    if (pos_buf && fa_g2p_init_pos(&g2p, pos_buf, pos_sz) != 0) {
        fprintf(stderr, "error: fa_g2p_init_pos failed\n");
        return 1;
    }
    if (ez_buf && fa_g2p_init_ezafe(&g2p, ez_buf, ez_sz) != 0) {
        fprintf(stderr, "error: fa_g2p_init_ezafe failed\n");
        return 1;
    }
    if (ldic_buf || en_homo_buf || en_rule_buf) {
        int en_rc = fa_g2p_init_en(&g2p,
                                   ldic_buf, ldic_sz,
                                   en_homo_buf, en_homo_sz,
                                   en_rule_buf, en_rule_sz);
        if (en_rc != 0) {
            fprintf(stderr, "error: fa_g2p_init_en failed (code=%d)\n", en_rc);
            return 1;
        }
    }

    if (debug) {
        char *norm_dbg = fa_normalize_text_ex(text, &g2p.fa_dict, &g2p.latin_dict, &g2p.rules);
        char *dbg_t1   = replace_all(norm_dbg, "\xEE\x80\x81", "و");
        char *dbg_t2   = replace_all(dbg_t1,   "\xEE\x80\x82", "نه");
        char *dbg_norm = replace_all(dbg_t2,   "\xEE\x80\x83", "ً");
        free(dbg_t1);
        free(dbg_t2);
        fprintf(stderr, "NORM: %s\n", dbg_norm);
        free(dbg_norm);
        free(norm_dbg);
    }

    FaTtsStreamCtx sctx;
    sb_init(&sctx.piper_ipa, 256);
    sctx.debug = debug;
    if (debug) fprintf(stderr, "STREAM:\n");
    fa_g2p_stream(&g2p, text, fa_tts_emit_cb, &sctx);
    char *ipa = sctx.piper_ipa.data;

    FILE *out_fp = stdout;
    if (strcmp(out_path, "-") != 0) {
        out_fp = fopen(out_path, "wb");
        if (!out_fp) {
            fprintf(stderr, "error: cannot open output '%s'\n", out_path);
            return 1;
        }
    }

    RawOut ro;
    memset(&ro, 0, sizeof(ro));
    ro.fp     = out_fp;
    ro.as_f32 = as_f32;
    ro.gain   = gain;

    int n_ids = 0;
    int frames = synthesize_ipa_chunked(ipa, length_scale, sentence_sil, &ro, debug, &n_ids);
    if (out_fp != stdout) fclose(out_fp);

    if (n_ids <= 3) {
        fprintf(stderr, "error: G2P produced no phoneme IDs\n");
        return 1;
    }

    fprintf(stderr, "ok: ids=%d frames=%d samples=%zu (%.2fs @ %dHz %s)\n",
            n_ids, frames, ro.total_samples,
            (double)ro.total_samples / SAMPLE_RATE,
            SAMPLE_RATE, as_f32 ? "f32le" : "s16le");

    free(ipa);
    free(pos_buf);
    free(ez_buf);
    free(en_rule_buf);
    free(en_homo_buf);
    free(rules_buf);
    free(homo_buf);
    free(ldic_buf);
    free(dict_buf);
    free(front_buf);
    free(dec_buf);
    free(stdin_text);
    return frames > 0 ? 0 : 1;
}
