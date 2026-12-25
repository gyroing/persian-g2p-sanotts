/* snt_piperlite.c -- portable fp32 reference of the piperlite decoder
 * optimized with register-blocked ARM NEON conv/convtr, L1 tiling and OpenMP.
 */
#include "snt_piperlite.h"

#include <math.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define PL_HOP SNT_PIPERLITE_HOP

/* ---- meta.bin parsing ------------------------------------------------- */

static int32_t rd_i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                     ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

static float rd_f32(const unsigned char *p) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
          ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return v.f;
}

static long slot_floats(const snt_piperlite_model *m, int idx) {
    static const int bk[3] = {3, 5, 7};
    if (idx < 0) return -1;
    if (idx == 0) return (long)m->c0 * m->in_ch * 7;
    if (idx == 1) return m->c0;
    {
        static const int up_k[3] = {16, 16, 8};
        int in_c[3], out_c[3];
        int s, base = 2;
        in_c[0] = m->c0; out_c[0] = m->c1;
        in_c[1] = m->c1; out_c[1] = m->c2;
        in_c[2] = m->c2; out_c[2] = m->c3;
        for (s = 0; s < 3; s++) {
            if (idx == base) return (long)in_c[s] * out_c[s] * up_k[s];
            if (idx == base + 1) return out_c[s];
            if (idx < base + 14) {
                int r = idx - (base + 2);
                int branch = r / 4, part = r % 4;
                int ch = out_c[s];
                if (part == 0 || part == 2) return (long)ch * ch * bk[branch];
                return ch;
            }
            base += 14;
        }
        if (idx == base) return (long)m->c3 * 7;
        if (idx == base + 1) return 1;
        base += 2;
        if (m->pf_channels > 0) {
            int l;
            if (idx == base) return (long)m->pf_channels * m->pf_kernel;
            if (idx == base + 1) return m->pf_channels;
            base += 2;
            for (l = 0; l < m->pf_layers; l++) {
                if (idx == base) return 1;
                if (idx == base + 1 || idx == base + 3)
                    return (long)m->pf_channels * m->pf_channels * 3;
                if (idx == base + 2 || idx == base + 4) return m->pf_channels;
                base += 5;
            }
            if (idx == base) return (long)m->pf_channels * m->pf_kernel;
            if (idx == base + 1) return 1;
        }
    }
    return -1;
}

int snt_piperlite_init(snt_piperlite_model *m,
                       const void *meta, size_t meta_bytes,
                       const float *weights, size_t weight_floats) {
    const unsigned char *p = (const unsigned char *)meta;
    int i, expected_tensors;
    if (!m || !p || !weights) return -1;
    if (meta_bytes < 12 * 4) return -2;
    memset(m, 0, sizeof *m);
    if (rd_i32(p) != (int32_t)SNT_PIPERLITE_MAGIC) return -3;
    if (rd_i32(p + 4) != 1) return -4;
    m->in_ch = rd_i32(p + 8);
    m->c0 = rd_i32(p + 12);
    m->c1 = rd_i32(p + 16);
    m->c2 = rd_i32(p + 20);
    m->c3 = rd_i32(p + 24);
    m->pf_channels = rd_i32(p + 28);
    m->pf_layers = rd_i32(p + 32);
    m->pf_kernel = rd_i32(p + 36);
    m->pf_scale = rd_f32(p + 40);
    m->n_tensors = rd_i32(p + 44);
    if (m->in_ch <= 0 || m->c0 <= 0 || m->c1 <= 0 || m->c2 <= 0 || m->c3 <= 0)
        return -5;
    if (m->pf_channels < 0 || m->pf_layers < 0 ||
        (m->pf_channels == 0) != (m->pf_layers == 0))
        return -5;
    if (m->pf_channels > 0 && (m->pf_kernel <= 0 || m->pf_kernel % 2 == 0))
        return -5;
    expected_tensors =
        46 + (m->pf_channels > 0 ? 4 + 5 * m->pf_layers : 0);
    if (m->n_tensors != expected_tensors ||
        m->n_tensors > SNT_PIPERLITE_MAX_TENSORS)
        return -6;
    if (meta_bytes < (size_t)(12 + 2 * m->n_tensors) * 4) return -2;
    for (i = 0; i < m->n_tensors; i++) {
        long off = rd_i32(p + 48 + 8 * i);
        long size = rd_i32(p + 52 + 8 * i);
        long want = slot_floats(m, i);
        if (off < 0 || size <= 0 || want < 0) return -7;
        if (size != want) return -8;
        if ((size_t)off + (size_t)size > weight_floats) return -9;
        m->w[i] = weights + off;
    }
    return 0;
}

/* ---- kernels ----------------------------------------------------------- */

static void pl_leaky_copy(float *dst, const float *src, long n, float slope) {
    long i = 0;
#ifdef __ARM_NEON
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vslope = vdupq_n_f32(slope);
    for (; i + 16 <= n; i += 16) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        float32x4_t v2 = vld1q_f32(src + i + 8);
        float32x4_t v3 = vld1q_f32(src + i + 12);
        vst1q_f32(dst + i,      vbslq_f32(vcgtq_f32(v0, vzero), v0, vmulq_f32(v0, vslope)));
        vst1q_f32(dst + i + 4,  vbslq_f32(vcgtq_f32(v1, vzero), v1, vmulq_f32(v1, vslope)));
        vst1q_f32(dst + i + 8,  vbslq_f32(vcgtq_f32(v2, vzero), v2, vmulq_f32(v2, vslope)));
        vst1q_f32(dst + i + 12, vbslq_f32(vcgtq_f32(v3, vzero), v3, vmulq_f32(v3, vslope)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v0 = vld1q_f32(src + i);
        vst1q_f32(dst + i, vbslq_f32(vcgtq_f32(v0, vzero), v0, vmulq_f32(v0, vslope)));
    }
#endif
    for (; i < n; i++) {
        float v = src[i];
        dst[i] = v > 0.0f ? v : slope * v;
    }
}

static inline void pl_axpy_f32(float *dst, const float *src, float wv, int n) {
    int t = 0;
#ifdef __ARM_NEON
    for (; t + 16 <= n; t += 16) {
        float32x4_t d0 = vld1q_f32(dst + t);
        float32x4_t d1 = vld1q_f32(dst + t + 4);
        float32x4_t d2 = vld1q_f32(dst + t + 8);
        float32x4_t d3 = vld1q_f32(dst + t + 12);
        d0 = vmlaq_n_f32(d0, vld1q_f32(src + t), wv);
        d1 = vmlaq_n_f32(d1, vld1q_f32(src + t + 4), wv);
        d2 = vmlaq_n_f32(d2, vld1q_f32(src + t + 8), wv);
        d3 = vmlaq_n_f32(d3, vld1q_f32(src + t + 12), wv);
        vst1q_f32(dst + t, d0);
        vst1q_f32(dst + t + 4, d1);
        vst1q_f32(dst + t + 8, d2);
        vst1q_f32(dst + t + 12, d3);
    }
    for (; t + 4 <= n; t += 4) {
        float32x4_t d0 = vld1q_f32(dst + t);
        d0 = vmlaq_n_f32(d0, vld1q_f32(src + t), wv);
        vst1q_f32(dst + t, d0);
    }
#endif
    for (; t < n; t++) dst[t] += wv * src[t];
}

/* Generic (old) tiled conv: used for tiny T and non-NEON builds. */
static void pl_conv1d_old(float *out, const float *x, const float *w,
                          const float *b, int in_ch, int out_ch, int T,
                          int K, int dil, int accumulate) {
    const int TILE = 512;
    int pad = dil * (K / 2);
    int oc;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (out_ch >= 4 && T >= 256)
#endif
    for (oc = 0; oc < out_ch; oc++) {
        float *orow = out + (long)oc * T;
        float bias = b[oc];
        int t0;
        for (t0 = 0; t0 < T; t0 += TILE) {
            int t1 = t0 + TILE < T ? t0 + TILE : T;
            int t, ic, k;
            if (accumulate)
                for (t = t0; t < t1; t++) orow[t] += bias;
            else
                for (t = t0; t < t1; t++) orow[t] = bias;

            for (ic = 0; ic < in_ch; ic++) {
                const float *xrow = x + (long)ic * T;
                const float *wrow = w + ((long)oc * in_ch + ic) * K;
                for (k = 0; k < K; k++) {
                    float wv = wrow[k];
                    if (wv == 0.0f) continue;
                    int off = k * dil - pad;
                    int lo = t0;
                    int hi = t1;
                    if (lo + off < 0) lo = -off;
                    if (hi + off > T) hi = T - off;
                    if (lo < hi)
                        pl_axpy_f32(orow + lo, xrow + lo + off, wv, hi - lo);
                }
            }
        }
    }
}

#ifdef __ARM_NEON
/* Edge handling for one output row over [ta, tb). w points at this oc's
 * weights: [in_ch][K]. */
static void pl_conv_edge(float *orow, const float *x, const float *w,
                         float bias, int in_ch, int T, int K, int dil,
                         int pad, int accumulate, int ta, int tb) {
    int t, ic, k;
    if (ta >= tb) return;
    if (accumulate)
        for (t = ta; t < tb; t++) orow[t] += bias;
    else
        for (t = ta; t < tb; t++) orow[t] = bias;
    for (ic = 0; ic < in_ch; ic++) {
        const float *xrow = x + (long)ic * T;
        const float *wrow = w + (long)ic * K;
        for (k = 0; k < K; k++) {
            float wv = wrow[k];
            int off = k * dil - pad, lo = ta, hi = tb;
            if (lo + off < 0) lo = -off;
            if (hi + off > T) hi = T - off;
            if (lo < hi) pl_axpy_f32(orow + lo, xrow + lo + off, wv, hi - lo);
        }
    }
}
#endif

/* Register-blocked conv: 2 output channels x 8 time steps kept in
 * accumulators across the whole (ic, k) loop; one store per block. */
static void pl_conv1d(float *out, const float *x, const float *w,
                      const float *b, int in_ch, int out_ch, int T,
                      int K, int dil, int accumulate) {
#ifndef __ARM_NEON
    pl_conv1d_old(out, x, w, b, in_ch, out_ch, T, K, dil, accumulate);
#else
    int pad = dil * (K / 2);
    int lo_i = pad, hi_i = T - pad;
    int npair = (out_ch + 1) / 2, p, tend;
    if (hi_i < lo_i + 8) {
        pl_conv1d_old(out, x, w, b, in_ch, out_ch, T, K, dil, accumulate);
        return;
    }
    tend = lo_i + ((hi_i - lo_i) / 8) * 8;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (npair >= 2 && T >= 1024)
#endif
    for (p = 0; p < npair; p++) {
        int oc0 = 2 * p;
        int has1 = oc0 + 1 < out_ch;
        int oc1 = has1 ? oc0 + 1 : oc0;
        float *o0 = out + (long)oc0 * T;
        float *o1 = out + (long)oc1 * T;
        float b0 = b[oc0], b1 = b[oc1];
        int t, ic, k;
        for (t = lo_i; t < tend; t += 8) {
            float32x4_t a00, a01, a10, a11;
            if (accumulate) {
                a00 = vaddq_f32(vld1q_f32(o0 + t), vdupq_n_f32(b0));
                a01 = vaddq_f32(vld1q_f32(o0 + t + 4), vdupq_n_f32(b0));
                a10 = vaddq_f32(vld1q_f32(o1 + t), vdupq_n_f32(b1));
                a11 = vaddq_f32(vld1q_f32(o1 + t + 4), vdupq_n_f32(b1));
            } else {
                a00 = a01 = vdupq_n_f32(b0);
                a10 = a11 = vdupq_n_f32(b1);
            }
            for (ic = 0; ic < in_ch; ic++) {
                const float *xr = x + (long)ic * T + t - pad;
                const float *w0 = w + ((long)oc0 * in_ch + ic) * K;
                const float *w1 = w + ((long)oc1 * in_ch + ic) * K;
                for (k = 0; k < K; k++) {
                    const float *xs = xr + k * dil;
                    float32x4_t x0 = vld1q_f32(xs);
                    float32x4_t x1 = vld1q_f32(xs + 4);
                    float wa = w0[k], wb = w1[k];
                    a00 = vmlaq_n_f32(a00, x0, wa);
                    a01 = vmlaq_n_f32(a01, x1, wa);
                    a10 = vmlaq_n_f32(a10, x0, wb);
                    a11 = vmlaq_n_f32(a11, x1, wb);
                }
            }
            vst1q_f32(o0 + t, a00);
            vst1q_f32(o0 + t + 4, a01);
            if (has1) {
                vst1q_f32(o1 + t, a10);
                vst1q_f32(o1 + t + 4, a11);
            }
        }
        pl_conv_edge(o0, x, w + (long)oc0 * in_ch * K, b0, in_ch, T, K, dil,
                     pad, accumulate, 0, lo_i);
        pl_conv_edge(o0, x, w + (long)oc0 * in_ch * K, b0, in_ch, T, K, dil,
                     pad, accumulate, tend, T);
        if (has1) {
            pl_conv_edge(o1, x, w + (long)oc1 * in_ch * K, b1, in_ch, T, K,
                         dil, pad, accumulate, 0, lo_i);
            pl_conv_edge(o1, x, w + (long)oc1 * in_ch * K, b1, in_ch, T, K,
                         dil, pad, accumulate, tend, T);
        }
    }
#endif
}

static void pl_convtr1d(float *out, const float *x, const float *w,
                        const float *b, int in_ch, int out_ch, int T,
                        int K, int stride, int pad) {
    int L = (T - 1) * stride - 2 * pad + K;
    int oc;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (out_ch >= 4)
#endif
    for (oc = 0; oc < out_ch; oc++) {
        float *orow = out + (long)oc * L;
        float bias = b[oc];
        int j, t, ic, k;
        for (j = 0; j < L; j++) orow[j] = bias;

        for (t = 0; t < T; t++) {
            long base = (long)t * stride - pad;
            if (base >= 0 && base + K <= L) {
                float *od = orow + base;
#ifdef __ARM_NEON
                if (K == 16) {
                    float32x4_t a0 = vld1q_f32(od + 0);
                    float32x4_t a1 = vld1q_f32(od + 4);
                    float32x4_t a2 = vld1q_f32(od + 8);
                    float32x4_t a3 = vld1q_f32(od + 12);
                    for (ic = 0; ic < in_ch; ic++) {
                        float xv = x[(long)ic * T + t];
                        const float *wr = w + ((long)ic * out_ch + oc) * 16;
                        a0 = vmlaq_n_f32(a0, vld1q_f32(wr + 0), xv);
                        a1 = vmlaq_n_f32(a1, vld1q_f32(wr + 4), xv);
                        a2 = vmlaq_n_f32(a2, vld1q_f32(wr + 8), xv);
                        a3 = vmlaq_n_f32(a3, vld1q_f32(wr + 12), xv);
                    }
                    vst1q_f32(od + 0, a0);
                    vst1q_f32(od + 4, a1);
                    vst1q_f32(od + 8, a2);
                    vst1q_f32(od + 12, a3);
                    continue;
                } else if (K == 8) {
                    float32x4_t a0 = vld1q_f32(od + 0);
                    float32x4_t a1 = vld1q_f32(od + 4);
                    for (ic = 0; ic < in_ch; ic++) {
                        float xv = x[(long)ic * T + t];
                        const float *wr = w + ((long)ic * out_ch + oc) * 8;
                        a0 = vmlaq_n_f32(a0, vld1q_f32(wr + 0), xv);
                        a1 = vmlaq_n_f32(a1, vld1q_f32(wr + 4), xv);
                    }
                    vst1q_f32(od + 0, a0);
                    vst1q_f32(od + 4, a1);
                    continue;
                }
#endif
                for (ic = 0; ic < in_ch; ic++) {
                    float xv = x[(long)ic * T + t];
                    const float *wr = w + ((long)ic * out_ch + oc) * K;
                    pl_axpy_f32(od, wr, xv, K);
                }
            } else {
                int k_lo = base < 0 ? (int)(-base) : 0;
                int k_hi = base + K > L ? (int)(L - base) : K;
                if (k_lo < k_hi) {
                    for (ic = 0; ic < in_ch; ic++) {
                        float xv = x[(long)ic * T + t];
                        const float *wr = w + ((long)ic * out_ch + oc) * K;
                        for (k = k_lo; k < k_hi; k++)
                            orow[base + k] += xv * wr[k];
                    }
                }
            }
        }
    }
}

static void pl_res_bank(float *out, const float *x, const float *const *ws,
                        int ch, int T, float *sum, float *t, float *u) {
    static const int bk[3] = {3, 5, 7};
    static const int bd1[3] = {1, 2, 3};
    static const int bd2[3] = {2, 6, 12};
    long n = (long)ch * T;
    long i;
    int br;
    memset(sum, 0, (size_t)n * sizeof(float));
    for (br = 0; br < 3; br++) {
        const float *w1 = ws[br * 4 + 0], *b1 = ws[br * 4 + 1];
        const float *w2 = ws[br * 4 + 2], *b2 = ws[br * 4 + 3];
        pl_leaky_copy(t, x, n, 0.1f);
        pl_conv1d(u, t, w1, b1, ch, ch, T, bk[br], bd1[br], 0);
        for (i = 0; i < n; i++) u[i] += x[i];
        pl_leaky_copy(t, u, n, 0.1f);
        pl_conv1d(sum, t, w2, b2, ch, ch, T, bk[br], bd2[br], 1);
        for (i = 0; i < n; i++) sum[i] += u[i];
    }
    for (i = 0; i < n; i++) out[i] = sum[i] * (1.0f / 3.0f);
}

/* ---- arena sizing ------------------------------------------------------ */

static long pl_lane_floats(const snt_piperlite_model *m, int frames) {
    long s = (long)m->c0 * frames;
    long v = (long)m->c1 * 8 * frames;
    if (v > s) s = v;
    v = (long)m->c2 * 64 * frames;
    if (v > s) s = v;
    v = (long)m->c3 * PL_HOP * frames;
    if (v > s) s = v;
    v = (long)(m->pf_channels > 0 ? m->pf_channels : 1) * PL_HOP * frames;
    if (v > s) s = v;
    return s;
}

size_t snt_piperlite_arena_floats(const snt_piperlite_model *m, int frames) {
    if (!m || frames <= 0) return 0;
    return (size_t)(4 * pl_lane_floats(m, frames));
}

/* ---- forward ------------------------------------------------------------ */

static void pl_tap(const snt_piperlite_model *m, const char *name,
                   const float *data, int ch, long len) {
    if (m->stage_cb) m->stage_cb(name, data, ch, (int)len, m->stage_user);
}

int snt_piperlite_synthesize(const snt_piperlite_model *m,
                             const float *z, int frames,
                             float *audio_out,
                             float *arena, size_t arena_floats) {
    long lane, n_samples;
    float *ln[4];
    float *x;
    int cur, s, i;
    long j;
    static const int up_k[3] = {16, 16, 8};
    static const int up_s[3] = {8, 8, 4};
    static const int up_p[3] = {4, 4, 2};
    static const char *up_name[3] = {"up0", "up1", "up2"};
    static const char *mix_name[3] = {"stage0_mix", "stage1_mix", "stage2_mix"};

    if (!m || !z || frames <= 0 || !audio_out || !arena) return -1;
    if (arena_floats < snt_piperlite_arena_floats(m, frames)) return -2;
    lane = pl_lane_floats(m, frames);
    for (i = 0; i < 4; i++) ln[i] = arena + (long)i * lane;
    n_samples = (long)frames * PL_HOP;

    pl_conv1d(ln[0], z, m->w[0], m->w[1], m->in_ch, m->c0, frames, 7, 1, 0);
    pl_tap(m, "pre", ln[0], m->c0, frames);
    x = ln[0];
    cur = 0;

    {
        int T = frames;
        int in_c[3], out_c[3];
        in_c[0] = m->c0; out_c[0] = m->c1;
        in_c[1] = m->c1; out_c[1] = m->c2;
        in_c[2] = m->c2; out_c[2] = m->c3;
        for (s = 0; s < 3; s++) {
            int base = 2 + s * 14;
            int nxt = (cur + 1) % 4;
            int b_sum = (cur + 2) % 4, b_t = (cur + 3) % 4, b_u = cur;
            int L = (T - 1) * up_s[s] - 2 * up_p[s] + up_k[s];
            pl_leaky_copy(x, x, (long)in_c[s] * T, 0.1f);
            pl_convtr1d(ln[nxt], x, m->w[base], m->w[base + 1],
                        in_c[s], out_c[s], T, up_k[s], up_s[s], up_p[s]);
            pl_tap(m, up_name[s], ln[nxt], out_c[s], L);
            pl_res_bank(ln[b_sum], ln[nxt], &m->w[base + 2], out_c[s], L,
                        ln[b_sum], ln[b_t], ln[b_u]);
            pl_tap(m, mix_name[s], ln[b_sum], out_c[s], L);
            x = ln[b_sum];
            cur = b_sum;
            T = L;
        }
        pl_leaky_copy(x, x, (long)m->c3 * T, 0.01f);
        pl_conv1d(audio_out, x, m->w[44], m->w[45], m->c3, 1, T, 7, 1, 0);
        pl_tap(m, "pre_tanh", audio_out, 1, T);
        for (j = 0; j < n_samples; j++) audio_out[j] = tanhf(audio_out[j]);
        pl_tap(m, "audio_pre_filter", audio_out, 1, T);
    }

    if (m->pf_channels > 0) {
        int pf = m->pf_channels, K = m->pf_kernel;
        long n = (long)pf * n_samples;
        float *r = ln[0], *t = ln[1], *u = ln[2], *v = ln[3];
        int base = 46, l;
        pl_conv1d(r, audio_out, m->w[base], m->w[base + 1], 1, pf,
                  (int)n_samples, K, 1, 0);
        base += 2;
        for (l = 0; l < m->pf_layers; l++) {
            float scale = m->w[base][0];
            pl_leaky_copy(t, r, n, 0.1f);
            pl_conv1d(u, t, m->w[base + 1], m->w[base + 2], pf, pf,
                      (int)n_samples, 3, 1 + l, 0);
            pl_leaky_copy(t, u, n, 0.1f);
            pl_conv1d(v, t, m->w[base + 3], m->w[base + 4], pf, pf,
                      (int)n_samples, 3, 1, 0);
            for (j = 0; j < n; j++) r[j] += scale * v[j];
            base += 5;
        }
        pl_conv1d(t, r, m->w[base], m->w[base + 1], pf, 1,
                  (int)n_samples, K, 1, 0);
        for (j = 0; j < n_samples; j++)
            audio_out[j] = tanhf(audio_out[j] + m->pf_scale * t[j]);
    }
    pl_tap(m, "audio", audio_out, 1, n_samples);
    return 0;
}

