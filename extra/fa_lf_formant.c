/*
 * fa_lf_formant.c - C99 Persian + English IPA formant synthesizer, "LF-Klatt"
 * Only standard C99 + libm.  No heap except the frame array.
 *
 * Anti-eSpeak & Persian upgrades over base LF-Klatt:
 *   - Mixed excitation: gentle spectral tilt LP on LF derivative (-t) paired
 *     with subtle pitch-synchronous HF glottal airiness (>2.6 kHz).
 *   - 4-stage frequency-calibrated All-pass phase dispersion on the voiced
 *     branch to break zero-phase pulse "buzz" and lower crest factor.
 *   - Clean headroom before tanhf() and slightly warmer formant bandwidths
 *     to prevent metallic ringing and clipping rasp.
 *   - Persian contextual rules: intervocalic /ɢ/ -> [ʁ], coda/pre-consonantal
 *     stop aspiration suppression, pre-close-vowel VOT lengthening, /r/ before
 *     alveolars -> [ɹ], geminated /rː/ -> trill, and L+H* prosody.
 *
 * Build:  cc -std=c99 -O2 -Wall -Wextra fa_lf_formant.c -lm -o fa_lf_formant
 * Use:    ./fa_lf_formant [-f hz] [-s speed] [-r rate] [-n noise] [-b breath] [-t tilt] "IPA" [out.wav]
 *         echo "IPA" | ./fa_lf_formant | pacat --rate=16000 --format=s16le --channels=1
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_FRAMES   8192
#define STREAM_CHUNK 512
#define NRD          12
#define LF_N         512
#define RD_MIN       0.3f
#define RD_MAX       2.5f

#define VOICE_GAIN   0.38f     /* clean headroom before tanhf (no clip rasp) */
#define ASP_GAIN     0.0072f   /* aspiration noise into the cascade          */
#define FRIC_GAIN    0.0235f   /* parallel frication branch                  */
#define OUT_SCALE    30000.0f

static float SR       = 16000.0f;
static float g_noise  = 1.0f;  /* internal noise scale; CLI -n is divided by 0.40 */
static float g_sib    = 0.40f; /* -S : extra gain for s z sh zh and affricates    */
static float g_hf     = 0.60f; /* -H : damping of high-frequency noise (0..1)     */
static float g_breath = 0.0f;  /* -b : added to Rd (positive = breathier)         */
static float g_tilt   = 0.35f; /* -t : glottal warmth/tilt (0 = bright, 1 = soft) */
static float g_disp   = 1.0f;  /* -D : all-pass phase dispersion (0 = off, 1 = on)*/

/* ------------------------------------------------------------------ */
/* parameter vector                                                    */
/* ------------------------------------------------------------------ */
enum { F1, F2, F3, F4, F5, B1, B2, B3, B4, B5,
       AV, AH, AF,
       FF1, FB1, FG1, FF2, FB2, FG2,
       NZ, RD, NP };

enum {
    FL_VOWEL     = 1u << 0,
    FL_SIL       = 1u << 1,
    FL_BURST     = 1u << 2,
    FL_TAP       = 1u << 3,
    FL_CLOSURE   = 1u << 4,
    FL_VLESS     = 1u << 5,
    FL_VOICEDOBS = 1u << 6,
    FL_COPYNEXT  = 1u << 7,
    FL_ASPMID    = 1u << 8,
    FL_VELAR     = 1u << 9,
    FL_SIB       = 1u << 10,
    FL_DECAY     = 1u << 11,
    FL_UVULAR    = 1u << 12,
    FL_TRILL     = 1u << 13,
    FL_ALV       = 1u << 14,
    FL_STRESSED  = 1u << 15
};

typedef struct {
    float p[NP];
    float dur, trans, f0m, lk;
    unsigned fl;
} Frame;

static float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float smooth01(float x) { x = clampf(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }

/* ------------------------------------------------------------------ */
/* filters                                                             */
/* ------------------------------------------------------------------ */
typedef struct { float a, b, c, y1, y2; } Res;
typedef struct { float a, b, c, x1, x2; } Anti;
typedef struct { float b0, a1, a2, x1, x2, y1, y2; } Band;
typedef struct { float a, x1, y1; } Allpass;

static void res_coef(float f, float bw, float *a, float *b, float *c) {
    f = clampf(f, 50.0f, SR * 0.46f);
    if (bw < 30.0f) bw = 30.0f;
    float r = expf(-(float)M_PI * bw / SR);
    *c = -r * r;
    *b = 2.0f * r * cosf(2.0f * (float)M_PI * f / SR);
    *a = 1.0f - *b - *c;
}
static void res_set(Res *r, float f, float bw) { res_coef(f, bw, &r->a, &r->b, &r->c); }
static void anti_set(Anti *z, float f, float bw) {
    float a, b, c;
    res_coef(f, bw, &a, &b, &c);
    z->a = 1.0f / a; z->b = -b / a; z->c = -c / a;
}
static inline float res_tick(Res *r, float x) {
    float y = r->a * x + r->b * r->y1 + r->c * r->y2;
    r->y2 = r->y1; r->y1 = y; return y;
}
static inline float anti_tick(Anti *z, float x) {
    float y = z->a * x + z->b * z->x1 + z->c * z->x2;
    z->x2 = z->x1; z->x1 = x; return y;
}
/* peak-normalised band-pass (noise shaping) */
static void band_set(Band *q, float f, float bw) {
    f = clampf(f, 200.0f, SR * 0.45f);
    if (bw < 100.0f) bw = 100.0f;
    float r = expf(-(float)M_PI * bw / SR);
    q->b0 = 1.0f - r;
    q->a1 = -2.0f * r * cosf(2.0f * (float)M_PI * f / SR);
    q->a2 = r * r;
}
static inline float band_tick(Band *q, float x) {
    float y = q->b0 * (x - q->x2) - q->a1 * q->y1 - q->a2 * q->y2;
    q->x2 = q->x1; q->x1 = x; q->y2 = q->y1; q->y1 = y; return y;
}
/* 1st-order all-pass for glottal phase dispersion (unity magnitude) */
static void ap_set(Allpass *ap, float fc) {
    fc = clampf(fc, 100.0f, SR * 0.45f);
    float t = tanf((float)M_PI * fc / SR);
    ap->a = (t - 1.0f) / (t + 1.0f);
    ap->x1 = ap->y1 = 0.0f;
}
static inline float ap_tick(Allpass *ap, float x) {
    float y = ap->a * x + ap->x1 - ap->a * ap->y1;
    ap->x1 = x; ap->y1 = y; return y;
}

static uint32_t rng_state = 0x2545F491u;
static inline float rnd(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return ((float)(x >> 8) / 8388607.5f) - 1.0f;
}

/* ------------------------------------------------------------------ */
/* LF glottal source tables (period normalised to T = 1)               */
/* ------------------------------------------------------------------ */
static float lf_d[NRD][LF_N + 1];   /* flow derivative, min = -1  */
static float lf_u[NRD][LF_N + 1];   /* flow, max = 1              */

static void lf_make(double Rd, float *d, float *u) {
    double Ra = (-1.0 + 4.8 * Rd) / 100.0;
    double Rk = (22.4 + 11.8 * Rd) / 100.0;
    double Rg = Rk / (4.0 * (0.11 * Rd / (0.5 + 1.2 * Rk) - Ra));
    double tp = 1.0 / (2.0 * Rg), te = tp * (1.0 + Rk), ta = Ra, tb = 1.0 - te;
    double wg = M_PI / tp;
    double lo = 0.01, hi = 4.0 / ta;
    for (int i = 0; i < 90; i++) {
        double m = 0.5 * (lo + hi);
        if (m * ta - 1.0 + exp(-m * tb) > 0.0) hi = m; else lo = m;
    }
    double eps = 0.5 * (lo + hi);

    /* alpha from zero net flow; scan for the sign change, then bisect */
    double alpha = 2.0 / te, prev_a = 0.01, prev_g = 0.0;
    for (int i = 0; i <= 600; i++) {
        double a = 0.01 * pow(40000.0, (double)i / 600.0);
        double e0 = -1.0 / (exp(a * te) * sin(wg * te));
        double ao = e0 / (a * a + wg * wg) * (exp(a * te) * (a * sin(wg * te) - wg * cos(wg * te)) + wg);
        double ar = -1.0 / (eps * eps * ta) * (1.0 - exp(-eps * tb) * (1.0 + eps * tb));
        double g = ao + ar;
        if (i > 0 && ((g > 0.0) != (prev_g > 0.0))) {
            double l = prev_a, h = a, gl = prev_g;
            for (int k = 0; k < 80; k++) {
                double m = 0.5 * (l + h);
                double e0m = -1.0 / (exp(m * te) * sin(wg * te));
                double aom = e0m / (m * m + wg * wg) * (exp(m * te) * (m * sin(wg * te) - wg * cos(wg * te)) + wg);
                double gm = aom + ar;
                if ((gm > 0.0) == (gl > 0.0)) { l = m; gl = gm; } else h = m;
            }
            alpha = 0.5 * (l + h);
            break;
        }
        prev_a = a; prev_g = g;
    }
    double e0 = -1.0 / (exp(alpha * te) * sin(wg * te));
    double mean = 0.0;
    for (int i = 0; i <= LF_N; i++) {
        double t = (double)i / LF_N, v;
        if (t <= te) v = e0 * exp(alpha * t) * sin(wg * t);
        else v = -1.0 / (eps * ta) * (exp(-eps * (t - te)) - exp(-eps * tb));
        d[i] = (float)v;
        if (i < LF_N) mean += v;
    }
    mean /= LF_N;
    double acc = 0.0, umax = 1e-9;
    for (int i = 0; i <= LF_N; i++) {
        d[i] -= (float)mean;
        u[i] = (float)acc;
        acc += d[i] / LF_N;
        if (u[i] > umax) umax = u[i];
    }
    for (int i = 0; i <= LF_N; i++) { u[i] /= (float)umax; if (u[i] < 0.0f) u[i] = 0.0f; }
}
static void lf_init(void) {
    for (int k = 0; k < NRD; k++)
        lf_make(RD_MIN + (RD_MAX - RD_MIN) * (double)k / (NRD - 1), lf_d[k], lf_u[k]);
}

/* ------------------------------------------------------------------ */
/* UTF-8                                                               */
/* ------------------------------------------------------------------ */
static uint32_t utf8_next(const char **p) {
    const unsigned char *s = (const unsigned char *)*p;
    uint32_t cp;
    if (*s == 0) return 0;
    if (*s < 0x80) { cp = *s++; }
    else if ((*s & 0xE0) == 0xC0 && s[1]) { cp = ((*s & 0x1Fu) << 6) | (s[1] & 0x3Fu); s += 2; }
    else if ((*s & 0xF0) == 0xE0 && s[1] && s[2]) { cp = ((*s & 0x0Fu) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu); s += 3; }
    else if ((*s & 0xF8) == 0xF0 && s[1] && s[2] && s[3]) { cp = ((*s & 0x07u) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu); s += 4; }
    else { cp = *s++; }
    *p = (const char *)s;
    return cp;
}
static uint32_t peek1(const char *p) { const char *t = p; return utf8_next(&t); }
static uint32_t peek2(const char *p) { const char *t = p; if (!utf8_next(&t)) return 0; return utf8_next(&t); }

/* ------------------------------------------------------------------ */
/* phone constructors                                                  */
/* ------------------------------------------------------------------ */
static Frame base(float dur) {
    static const float F[5] = {500, 1500, 2500, 3500, 4500};
    static const float B[5] = {75, 110, 175, 240, 300};
    Frame f;
    memset(&f, 0, sizeof f);
    for (int i = 0; i < 5; i++) { f.p[F1 + i] = F[i]; f.p[B1 + i] = B[i]; }
    f.p[FF1] = 3000; f.p[FB1] = 1500; f.p[FF2] = 5000; f.p[FB2] = 2000;
    f.p[NZ] = 270; f.p[RD] = 1.15f;
    f.dur = dur; f.trans = 25; f.f0m = 1.0f;
    return f;
}
static Frame sil(float dur) {
    Frame f = base(dur);
    f.fl = FL_SIL; f.trans = 15;
    return f;
}
static Frame vow(float f1, float f2, float f3, float dur) {
    Frame f = base(dur);
    f.p[F1] = f1; f.p[F2] = f2; f.p[F3] = f3;
    f.p[F4] = 3300.0f + 0.08f * f3; f.p[F5] = 4500.0f;
    /* slightly wider/damped bandwidths than textbook Klatt to avoid metallic buzz */
    f.p[B1] = 56.0f + 0.048f * f1;
    f.p[B2] = 75.0f + 0.035f * f2;
    f.p[B3] = 115.0f + 0.036f * f3;
    f.p[B4] = 230.0f; f.p[B5] = 300.0f;
    f.p[AV] = 1.0f; f.p[RD] = 1.08f;
    f.trans = 40; f.fl = FL_VOWEL;
    return f;
}
static Frame son(float f1, float f2, float f3, float dur, float av) {
    Frame f = vow(f1, f2, f3, dur);
    f.p[AV] = av; f.p[B1] *= 1.35f; f.p[B2] *= 1.25f; f.p[RD] = 1.20f;
    f.trans = 30; f.fl = 0; f.lk = 0.5f;
    return f;
}
static Frame nas(float zero, float f2, float f3, float dur, unsigned xfl) {
    Frame f = base(dur);
    f.p[F1] = 250; f.p[F2] = f2; f.p[F3] = f3;
    f.p[B1] = 105; f.p[B2] = 260; f.p[B3] = 320;
    f.p[AV] = 0.38f; f.p[NZ] = zero; f.p[RD] = 1.25f;
    f.trans = 28; f.lk = 0.35f; f.fl = xfl;
    return f;
}
static Frame fri(float av, float af, float ff1, float fb1, float fg1,
                 float ff2, float fb2, float fg2, float f2L, float f3L, float dur) {
    Frame f = base(dur);
    f.p[F1] = 320; f.p[F2] = f2L; f.p[F3] = f3L;
    f.p[B1] = 115; f.p[B2] = 190; f.p[B3] = 250;
    f.p[AV] = av; f.p[AF] = af; f.p[RD] = 1.5f;
    f.p[FF1] = ff1; f.p[FB1] = fb1; f.p[FG1] = fg1;
    f.p[FF2] = ff2; f.p[FB2] = fb2; f.p[FG2] = fg2;
    f.trans = 20; f.lk = 0.3f;
    f.fl = av > 0.0f ? FL_VOICEDOBS : FL_VLESS;
    f.f0m = av > 0.0f ? 0.97f : 1.06f;
    return f;
}
/* stop: closure (+voice bar) / burst / aspiration. returns frame count */
static int mkstop(Frame *o, int voiced, float L2, float L3, float lk,
                  float clos, float bdur, float adur,
                  float bf1, float bb1, float bg1, float bf2, float bb2, float bg2,
                  float baf, unsigned xfl) {
    Frame c = base(clos);
    c.p[F1] = voiced ? 220.0f : 250.0f; c.p[F2] = L2; c.p[F3] = L3;
    c.p[B1] = voiced ? 90.0f : 120.0f; c.p[B2] = 180; c.p[B3] = 250;
    c.p[AV] = voiced ? 0.10f : 0.0f; c.p[RD] = 1.4f;
    c.trans = 16; c.lk = lk;
    c.fl = FL_CLOSURE | xfl | (voiced ? FL_VOICEDOBS : FL_VLESS);
    c.f0m = voiced ? 0.97f : 1.06f;
    o[0] = c;

    Frame b = c;
    b.dur = bdur; b.trans = 6.0f;
    b.p[F1] = 340; b.p[B1] = 140;
    b.p[AV] = voiced ? 0.30f : 0.0f;
    b.p[AF] = baf * (voiced ? 0.7f : 1.0f);
    b.p[FF1] = bf1; b.p[FB1] = bb1; b.p[FG1] = bg1;
    b.p[FF2] = bf2; b.p[FB2] = bb2; b.p[FG2] = bg2;
    b.fl = FL_BURST | xfl | (voiced ? FL_VOICEDOBS : FL_VLESS);
    o[1] = b;
    if (voiced) return 2;

    Frame a = c;
    a.dur = adur; a.trans = 8;
    a.p[F1] = 420; a.p[B1] = 160; a.p[AV] = 0.0f; a.p[AH] = 0.24f;
    a.p[FF1] = bf1; a.p[FB1] = bb1; a.p[FG1] = bg1;
    a.p[FF2] = bf2; a.p[FB2] = bb2; a.p[FG2] = bg2;
    a.p[AF] = baf * 0.135f;
    a.fl = FL_ASPMID | FL_VLESS | FL_DECAY | (xfl & (FL_VELAR | FL_ALV | FL_UVULAR));
    o[2] = a;
    return 3;
}

/* returns number of frames written to o (0 = unknown symbol) */
static int phone(uint32_t cp, uint32_t n1, uint32_t n2, int *used, Frame *o) {
    *used = 1;
    /* affricates (optional tie bar U+0361) */
    if ((cp == 't' || cp == 'd') && (n1 == 0x0283 || n1 == 0x0292 ||
        (n1 == 0x0361 && (n2 == 0x0283 || n2 == 0x0292)))) {
        int voiced = (cp == 'd');
        *used = (n1 == 0x0361) ? 3 : 2;
        int k = mkstop(o, voiced, 1700, 2600, 0.55f, 42, 6, 0, 4300, 3800, 1.0f, 6000, 3500, 0.6f,
                       0.55f, FL_ALV);
        if (k == 3) k = 2;
        o[k++] = fri(voiced ? 0.45f : 0.0f, voiced ? 0.5f : 0.8f, 2700, 850, 1.0f, 4400, 1700, 0.5f,
                     1950, 2600, 68);
        o[k - 1].trans = 6;
        o[k - 1].fl |= FL_SIB | FL_ALV;
        return k;
    }
    /* diphthongs */
    if (cp == 'e' && n1 == 0x026A) { *used = 2; o[0] = vow(450, 1950, 2650, 72); o[1] = vow(300, 2220, 2900, 58); return 2; }
    if (cp == 'a' && n1 == 0x026A) { *used = 2; o[0] = vow(720, 1300, 2500, 82); o[1] = vow(300, 2200, 2900, 62); return 2; }
    if (cp == 0x0254 && n1 == 0x026A) { *used = 2; o[0] = vow(560, 920, 2450, 78); o[1] = vow(300, 2200, 2900, 62); return 2; }
    if (cp == 'a' && n1 == 0x028A) { *used = 2; o[0] = vow(720, 1320, 2500, 82); o[1] = vow(320, 800, 2400, 62); return 2; }
    if (cp == 'o' && n1 == 0x028A) { *used = 2; o[0] = vow(460, 920, 2500, 72); o[1] = vow(310, 760, 2400, 62); return 2; }
    /* r-coloured vowels */
    if ((cp == 0x025C || cp == 0x025D) && n1 == 0x02D0 && n2 == 'r') { *used = 3; o[0] = vow(500, 1350, 1720, 125); return 1; }
    if ((cp == 0x025C || cp == 0x025D || cp == 0x0259) && n1 == 'r') { *used = 2; o[0] = vow(495, 1350, 1740, 95); return 1; }

    switch (cp) {
    /* vowels */
    case 'i':    o[0] = vow(290, 2250, 3000, 90); return 1;
    case 0x026A: o[0] = vow(400, 1950, 2550, 70); return 1;
    case 'e':    o[0] = vow(440, 2000, 2650, 86); return 1;
    case 0x025B: o[0] = vow(560, 1800, 2550, 86); return 1;
    case 0x00E6: o[0] = vow(720, 1650, 2550, 95); return 1;
    case 'a':    o[0] = vow(730, 1400, 2500, 88); return 1;
    case 0x0251: o[0] = vow(660, 1080, 2500, 110); return 1;
    case 0x0252: o[0] = vow(620, 1000, 2450, 100); return 1;
    case 0x0254: o[0] = vow(560, 920, 2450, 105); return 1;
    case 'o':    o[0] = vow(450, 880, 2500, 86); return 1;
    case 0x028A: o[0] = vow(420, 1020, 2400, 75); return 1;
    case 'u':    o[0] = vow(320, 780, 2400, 95); return 1;
    case 0x028C: o[0] = vow(640, 1230, 2500, 80); return 1;
    case 0x0259: o[0] = vow(490, 1420, 2500, 60); return 1;
    case 0x025C: case 0x025D: o[0] = vow(510, 1400, 1900, 95); return 1;
    case 0x025A: o[0] = vow(490, 1350, 1750, 80); return 1;
    /* glides, liquids */
    case 'j': o[0] = son(270, 2300, 3000, 55, 0.78f); return 1;
    case 'w': case 0x028B: o[0] = son(290, 740, 2350, 60, 0.78f); return 1;
    case 'l': { Frame f = son(370, 1350, 2750, 66, 0.62f); f.fl |= FL_ALV; o[0] = f; return 1; }
    case 'r': case 0x027E: {
        Frame f = son(380, 1400, 1850, 40, 0.85f);
        f.fl = FL_TAP | FL_ALV; f.trans = 14; f.lk = 0.3f; o[0] = f; return 1; }
    case 0x0279: o[0] = son(410, 1280, 1700, 65, 0.86f); return 1;
    /* nasals */
    case 'm': o[0] = nas(1000, 1100, 2300, 70, 0); return 1;
    case 'n': o[0] = nas(1650, 1550, 2550, 66, FL_ALV); return 1;
    case 0x014B: o[0] = nas(2150, 1950, 2600, 70, 0); return 1;
    /* fricatives: noise pair (f,bw,gain) x2 */
    case 'f': { Frame f = fri(0, 0.40f, 4800, 5000, 1.0f, 1700, 2500, 0.45f, 1200, 2400, 85); f.fl |= FL_SIB; o[0] = f; return 1; }
    case 'v': { Frame f = fri(0.72f, 0.11f, 4800, 5000, 1.0f, 1700, 2500, 0.45f, 1000, 2350, 62); o[0] = f; return 1; }
    case 's': { Frame f = fri(0, 0.30f, 6300, 1700, 1.0f, 5200, 1500, 0.30f, 1700, 2600, 95); f.fl |= FL_SIB | FL_ALV; o[0] = f; return 1; }
    case 'z': { Frame f = fri(0.26f, 0.16f, 6300, 1700, 1.0f, 5200, 1500, 0.30f, 1700, 2600, 80); f.fl |= FL_SIB | FL_ALV; o[0] = f; return 1; }
    case 0x0283: { Frame f = fri(0, 0.44f, 2700, 1000, 1.0f, 4200, 1500, 0.28f, 1950, 2600, 95); f.trans = 26; f.fl |= FL_SIB | FL_ALV; o[0] = f; return 1; }
    case 0x0292: { Frame f = fri(0.26f, 0.24f, 2700, 1000, 1.0f, 4200, 1500, 0.28f, 1950, 2600, 80); f.trans = 24; f.fl |= FL_SIB | FL_ALV; o[0] = f; return 1; }
    case 'x': case 0x03C7: {
        Frame f = fri(0, 0.44f, 1800, 1950, 1.0f, 3450, 2550, 0.48f, 1050, 2400, 90);
        f.fl |= FL_VELAR | FL_UVULAR | FL_SIB; f.trans = 26; o[0] = f; return 1; }
    case 0x0263: case 0x0281: { /* voiced velar/uvular fricative [ɣ / ʁ] */
        Frame f = fri(0.58f, 0.24f, 1650, 1800, 1.0f, 3250, 2450, 0.45f, 1050, 2400, 66);
        f.fl |= FL_UVULAR | FL_SIB; f.trans = 22; o[0] = f; return 1; }
    case 0x03B8: o[0] = fri(0, 0.5f, 5200, 4500, 1.0f, 1800, 2500, 0.35f, 1550, 2550, 85); return 1;
    case 0x00F0: o[0] = fri(0.55f, 0.25f, 5200, 4500, 1.0f, 1800, 2500, 0.35f, 1500, 2550, 68); return 1;
    case 'h': {
        Frame f = base(70);
        f.p[AH] = 0.6f; f.p[RD] = 1.6f; f.trans = 20;
        f.fl = FL_COPYNEXT | FL_VLESS; f.f0m = 1.04f;
        o[0] = f; return 1; }
    /* stops: L2 L3 lk clos burst asp | burst noise pair | burst gain */
    case 'p': return mkstop(o, 0, 900, 2200, 0.72f, 50, 12, 30, 1400, 3500, 0.7f, 3200, 4000, 0.4f, 0.38f, 0);
    case 'b': return mkstop(o, 1, 900, 2200, 0.72f, 40, 9, 0, 1400, 3500, 0.7f, 3200, 4000, 0.4f, 0.42f, 0);
    case 't': return mkstop(o, 0, 1700, 2650, 0.55f, 45, 14, 34, 4300, 3800, 1.0f, 6000, 3500, 0.6f, 0.50f, FL_ALV);
    case 'd': return mkstop(o, 1, 1700, 2650, 0.55f, 38, 10, 0, 4300, 3800, 1.0f, 6000, 3500, 0.6f, 0.52f, FL_ALV);
    case 'k': return mkstop(o, 0, 1800, 2650, 0.9f, 50, 20, 42, 2200, 2600, 1.0f, 3600, 3600, 0.5f, 0.62f, FL_VELAR);
    case 0x0261: case 'g': return mkstop(o, 1, 1800, 2650, 0.9f, 40, 14, 0, 2200, 2600, 1.0f, 3600, 3600, 0.5f, 0.65f, FL_VELAR);
    case 'q': return mkstop(o, 0, 1000, 2350, 0.5f, 50, 16, 28, 1100, 2200, 1.0f, 2200, 3500, 0.4f, 0.65f, FL_UVULAR);
    case 0x0262: return mkstop(o, 1, 1000, 2350, 0.5f, 40, 12, 0, 1100, 2200, 1.0f, 2200, 3500, 0.4f, 0.65f, FL_UVULAR);
    case 0x0294: {
        Frame f = base(30);
        f.fl = FL_CLOSURE | FL_VLESS; f.trans = 8; f.p[RD] = 0.65f; f.f0m = 0.92f;
        o[0] = f; return 1; }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* IPA -> frames                                                       */
/* ------------------------------------------------------------------ */
static void apply_contour(Frame *fr, int a, int b, char kind) {
    if (b <= a) return;
    float tot = 0.0f;
    int last_str = -1;
    float t_nuc = 0.0f;
    for (int i = a; i < b; i++) {
        if (fr[i].fl & FL_STRESSED) { last_str = i; t_nuc = tot + fr[i].dur; }
        tot += fr[i].dur;
    }
    if (tot < 1.0f) tot = 1.0f;
    float t = 0.0f;
    for (int i = a; i < b; i++) {
        float mid = t + 0.5f * fr[i].dur;
        float frac = mid / tot;
        float m = 1.06f - 0.14f * frac;
        if (kind == '?') {
            m = 1.04f - 0.10f * frac + 0.30f * smooth01((frac - 0.72f) / 0.28f);
        } else if (kind == ',') {
            m += 0.05f * smooth01((frac - 0.75f) / 0.25f);
        } else {
            m -= 0.05f * smooth01((frac - 0.80f) / 0.20f);
            /* gentle post-nuclear deaccenting after final L+H* peak */
            if (last_str >= a && i > last_str && tot > t_nuc + 1.0f) {
                float pfrac = (mid - t_nuc) / (tot - t_nuc);
                m -= 0.06f * smooth01(pfrac);
            }
        }
        fr[i].f0m *= m;
        t += fr[i].dur;
    }
    /* phrase-final lengthening + breathier last vowel */
    for (int i = b - 1; i >= a; i--) {
        if (fr[i].fl & FL_VOWEL) {
            fr[i].dur *= (kind == '?') ? 1.12f : 1.25f;
            if (kind != '?') fr[i].p[RD] = 1.5f;
            break;
        }
    }
}

static int next_vowel(const Frame *fr, int i, int n) {
    for (int j = i + 1; j < n && j <= i + 8; j++) {
        if (fr[j].fl & FL_SIL) return -1;
        if (fr[j].fl & FL_VOWEL) return j;
    }
    return -1;
}

static int parse_ipa(const char *ipa, Frame *fr, int maxf, float speed) {
    int n = 0, stress = 0, ph_start;
    fr[n++] = sil(30);
    ph_start = n;
    const char *p = ipa;
    while (*p && n < maxf - 12) {
        uint32_t cp = utf8_next(&p);
        if (cp == 0x02C8) { stress = 2; continue; }
        if (cp == 0x02CC) { stress = 1; continue; }
        if (cp == 0x02D0 || cp == ':') {
            if (n > 1 && !(fr[n - 1].fl & FL_SIL)) {
                fr[n - 1].dur *= 1.45f;
                if (fr[n - 1].fl & FL_TAP) {
                    fr[n - 1].fl = (fr[n - 1].fl & ~FL_TAP) | FL_TRILL;
                    fr[n - 1].dur = 78.0f;
                }
            }
            continue;
        }
        if (cp == 0x0361) continue;
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            if (!(fr[n - 1].fl & FL_SIL)) fr[n++] = sil(22);
            continue;
        }
        if (cp == ',' || cp == ';' || cp == '.' || cp == '!' || cp == '?') {
            char kind = (cp == ',' || cp == ';') ? ',' : (cp == '?' ? '?' : '.');
            apply_contour(fr, ph_start, n, kind);
            if (fr[n - 1].fl & FL_SIL) fr[n - 1].dur = (kind == ',') ? 150.0f : 250.0f;
            else fr[n++] = sil(kind == ',' ? 150.0f : 250.0f);
            ph_start = n;
            continue;
        }
        Frame o[4];
        int used = 1;
        int k = phone(cp, peek1(p), peek2(p), &used, o);
        if (!k) continue;
        for (int u = 1; u < used && *p; u++) utf8_next(&p);
        if ((o[0].fl & FL_VOWEL) && stress) {
            o[0].f0m *= (stress == 2) ? 1.14f : 1.06f;
            o[0].dur *= (stress == 2) ? 1.15f : 1.05f;
            if (stress == 2) {
                o[0].p[AV] *= 1.06f;
                o[0].p[RD] *= 0.88f;
                o[0].fl |= FL_STRESSED;
                /* Persian L+H*: slight L valley on immediately preceding onset */
                if (n > ph_start && !(fr[n - 1].fl & FL_SIL))
                    fr[n - 1].f0m *= 0.94f;
            }
            stress = 0;
        }
        for (int i = 0; i < k; i++) fr[n++] = o[i];
    }
    apply_contour(fr, ph_start, n, '.');
    fr[n++] = sil(90);

    /* second pass: Persian contextual rules + locus equations */
    for (int i = 0; i < n; i++) {
        Frame *f = &fr[i];

        /* 1. Intervocalic Persian /ɢ/ lenition -> voiced uvular fricative [ʁ] */
        if ((f->fl & FL_CLOSURE) && (f->fl & FL_VOICEDOBS) && (f->fl & FL_UVULAR)) {
            int prev_v = (i > 0 && (fr[i - 1].fl & FL_VOWEL));
            int next_v = (i + 2 < n && (fr[i + 1].fl & FL_BURST) && (fr[i + 2].fl & FL_VOWEL));
            if (prev_v && next_v) {
                f->fl = FL_VOICEDOBS | FL_UVULAR | FL_SIB;
                f->p[F1] = 340.0f; f->p[B1] = 135.0f;
                f->p[AV] = 0.62f; f->p[AF] = 0.20f;
                f->p[FF1] = 1550.0f; f->p[FB1] = 1650.0f; f->p[FG1] = 1.0f;
                f->p[FF2] = 3100.0f; f->p[FB2] = 2200.0f; f->p[FG2] = 0.4f;
                f->dur = 52.0f; f->trans = 22.0f;
                fr[i + 1].dur = 4.0f;
                fr[i + 1].p[AF] = 0.0f;
                fr[i + 1].p[AV] = 0.62f;
                fr[i + 1].fl = FL_VOICEDOBS;
            }
        }

        /* 2. Persian /r/ before alveolar consonant -> soft approximant [ɹ] */
        if ((f->fl & FL_TAP) && i + 1 < n && (fr[i + 1].fl & FL_ALV)) {
            f->fl &= ~FL_TAP;
            f->p[F3] = 1750.0f;
            f->dur = 52.0f;
            f->trans = 22.0f;
        }

        /* 3. Context-dependent VOT (aspiration) for voiceless stops */
        if (f->fl & FL_ASPMID) {
            int imm_v = (i + 1 < n && (fr[i + 1].fl & FL_VOWEL));
            if (!imm_v) {
                f->dur *= 0.25f;
                f->p[AH] *= 0.20f;
                f->p[AF] *= 0.30f;
            } else if (fr[i + 1].p[F1] < 360.0f) {
                f->dur *= 1.22f;
            }
        }

        /* 4. Locus equations, /h/ copy, aspiration mid-point, velar burst */
        if (!(f->fl & (FL_COPYNEXT | FL_ASPMID | FL_VELAR)) && f->lk <= 0.0f) continue;
        int j = next_vowel(fr, i, n);
        if (j < 0) continue;
        const float *v = fr[j].p;
        if (f->lk > 0.0f) {
            f->p[F2] += f->lk * (v[F2] - f->p[F2]);
            f->p[F3] += 0.5f * f->lk * (v[F3] - f->p[F3]);
        }
        if (f->fl & FL_COPYNEXT) {
            for (int k = 0; k < 5; k++) { f->p[F1 + k] = v[F1 + k]; f->p[B1 + k] = v[B1 + k] * 1.6f; }
        }
        if (f->fl & FL_ASPMID) {
            for (int k = 0; k < 3; k++) {
                f->p[F1 + k] = 0.5f * (f->p[F1 + k] + v[F1 + k]);
                f->p[B1 + k] = 0.5f * (f->p[B1 + k] + v[B1 + k]) * 1.3f;
            }
        }
        if ((f->fl & FL_VELAR) && (f->p[AF] > 0.0f)) {
            f->p[FF1] = clampf(v[F2] + 350.0f, 1300.0f, 3400.0f);
        }
    }

    for (int i = 0; i < n; i++) {
        fr[i].dur /= speed;
        fr[i].trans = fr[i].trans / speed;
        if (fr[i].trans < 1.0f) fr[i].trans = 1.0f;
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* synthesis                                                           */
/* ------------------------------------------------------------------ */
static void write_wav_header(FILE *fp, uint32_t num_samples) {
    uint32_t data_bytes = num_samples * 2u, riff = 36u + data_bytes;
    uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    uint32_t sr = (uint32_t)SR, brate = sr * 2u, fsz = 16;
    fwrite("RIFF", 1, 4, fp); fwrite(&riff, 4, 1, fp);
    fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp); fwrite(&fsz, 4, 1, fp);
    fwrite(&fmt, 2, 1, fp); fwrite(&ch, 2, 1, fp);
    fwrite(&sr, 4, 1, fp); fwrite(&brate, 4, 1, fp);
    fwrite(&align, 2, 1, fp); fwrite(&bits, 2, 1, fp);
    fwrite("data", 1, 4, fp); fwrite(&data_bytes, 4, 1, fp);
}

static uint32_t synth(const Frame *fr, int n, float base_f0, FILE *fp, int wav) {
    uint32_t total = 0;
    for (int i = 0; i < n; i++) total += (uint32_t)(fr[i].dur * SR / 1000.0f);
    if (wav) write_wav_header(fp, total);

    Res rf[5], rnp;
    Anti anz;
    Band bp1, bp2;
    Allpass ap[4];
    memset(rf, 0, sizeof rf); memset(&rnp, 0, sizeof rnp);
    memset(&anz, 0, sizeof anz); memset(&bp1, 0, sizeof bp1); memset(&bp2, 0, sizeof bp2);
    res_set(&rnp, 270.0f, 100.0f);
    /* 4-stage phase dispersion (breaks zero-phase eSpeak buzz) */
    ap_set(&ap[0],  550.0f);
    ap_set(&ap[1], 1200.0f);
    ap_set(&ap[2], 2300.0f);
    ap_set(&ap[3], 3700.0f);

    /* Mixed-excitation spectral tilt LP & HF airiness HP coefficients */
    float tilt = clampf(g_tilt, 0.0f, 1.0f);
    float tilt_fc = 4600.0f - 3300.0f * tilt;
    float tilt_a  = (tilt > 1e-3f) ? expf(-2.0f * (float)M_PI * tilt_fc / SR) : 0.0f;
    float hp_a    = expf(-2.0f * (float)M_PI * 2600.0f / SR);

    float cur[NP], start[NP], tgt[NP];
    memcpy(cur, fr[0].p, sizeof cur);
    float cur_f0m = fr[0].f0m;

    float phase = 0.0f, jit = 0.0f, shim = 1.0f, drift = 0.0f;
    float sm_av = 0.0f, sm_af = 0.0f, sm_ah = 0.0f;
    float dc_x = 0.0f, dc_y = 0.0f, n_prev = 0.0f, sib_lp = 0.0f, n_hf = 0.0f;
    float tilt_y = 0.0f, hp_x1 = 0.0f, hp_y = 0.0f;
    float cosw1 = 1.0f, t_sec = 0.0f;
    int16_t chunk[STREAM_CHUNK];
    int cp = 0;
    uint32_t written = 0;

#define EMIT(v) do { chunk[cp++] = (int16_t)(v); \
    if (cp == STREAM_CHUNK) { fwrite(chunk, 2, STREAM_CHUNK, fp); written += STREAM_CHUNK; cp = 0; } } while (0)

    for (int fi = 0; fi < n; fi++) {
        const Frame *T = &fr[fi];
        if (getenv("FA_DEBUG"))
            fprintf(stderr, "frame %3d t=%7.1fms dur=%5.1f fl=%4x AV=%.2f AF=%.2f AH=%.2f\n",
                    fi, 1000.0f * (float)(written + (uint32_t)cp) / SR,
                    T->dur, T->fl, T->p[AV], T->p[AF], T->p[AH]);
        memcpy(start, cur, sizeof start);
        memcpy(tgt, T->p, sizeof tgt);
        int is_sil = (T->fl & FL_SIL) != 0;
        if (is_sil) {                       /* keep articulators, only fade amplitudes */
            memcpy(tgt, cur, sizeof tgt);
            tgt[AV] = tgt[AH] = tgt[AF] = 0.0f;
        }
        float start_f0m = cur_f0m, tgt_f0m = T->f0m;
        uint32_t nsamp = (uint32_t)(T->dur * SR / 1000.0f);
        uint32_t ntr = (uint32_t)(T->trans * SR / 1000.0f);
        if (ntr > nsamp) ntr = nsamp;
        if (ntr < 1) ntr = 1;
        float amp_ms = is_sil ? 14.0f : clampf(0.4f * T->trans, 1.0f, 16.0f);
        uint32_t nta = (uint32_t)(amp_ms * SR / 1000.0f);
        if (nta < 1) nta = 1;

        for (uint32_t s = 0; s < nsamp; s++) {
            if ((s & 7u) == 0u) {
                float al = smooth01((float)s / (float)ntr);
                float aa = smooth01((float)s / (float)nta);
                for (int k = 0; k < NP; k++) {
                    float a = (k == AV || k == AH || k == AF) ? aa : al;
                    cur[k] = start[k] + (tgt[k] - start[k]) * a;
                }
                cur_f0m = start_f0m + (tgt_f0m - start_f0m) * al;
                res_set(&rf[0], cur[F1], cur[B1]);
                cosw1 = cosf(2.0f * (float)M_PI * clampf(cur[F1], 50.0f, SR * 0.46f) / SR);
                res_set(&rf[1], cur[F2], cur[B2]);
                res_set(&rf[2], cur[F3], cur[B3]);
                res_set(&rf[3], cur[F4], cur[B4]);
                res_set(&rf[4], cur[F5], cur[B5]);
                anti_set(&anz, cur[NZ], 100.0f);
                band_set(&bp1, cur[FF1], cur[FB1]);
                band_set(&bp2, cur[FF2], cur[FB2]);
            }
            sm_av += (cur[AV] - sm_av) * 0.08f;
            sm_af += (cur[AF] - sm_af) * 0.08f;
            sm_ah += (cur[AH] - sm_ah) * 0.08f;

            if (is_sil && sm_av < 1e-3f && sm_af < 1e-3f && sm_ah < 1e-3f) {
                memset(rf, 0, sizeof rf); rnp.y1 = rnp.y2 = 0.0f;
                anz.x1 = anz.x2 = 0.0f;
                bp1.x1 = bp1.x2 = bp1.y1 = bp1.y2 = 0.0f;
                bp2.x1 = bp2.x2 = bp2.y1 = bp2.y2 = 0.0f;
                for (int k = 0; k < 4; k++) ap[k].x1 = ap[k].y1 = 0.0f;
                dc_x = dc_y = 0.0f; sm_av = sm_af = sm_ah = 0.0f;
                sib_lp = 0.0f; tilt_y = 0.0f; hp_x1 = hp_y = 0.0f;
                EMIT(0);
                continue;
            }

            /* F0: smooth original contour * micro-drift * gentle jitter */
            t_sec += 1.0f / SR;
            drift += (rnd() * 0.0006f - drift) * 0.0008f;
            float wob = 0.0025f * sinf(2.0f * (float)M_PI * 4.6f * t_sec)
                      + 0.0012f * sinf(2.0f * (float)M_PI * 1.3f * t_sec + 0.8f);
            float f0 = base_f0 * cur_f0m * (1.0f + wob + drift + jit);
            phase += f0 / SR;
            if (phase >= 1.0f) {
                phase -= 1.0f;
                jit = rnd() * 0.005f;
                shim = 1.0f + rnd() * 0.03f;
            }

            /* LF source */
            float q = clampf((cur[RD] + g_breath - RD_MIN) / (RD_MAX - RD_MIN), 0.0f, 1.0f) * (float)(NRD - 1);
            int r0 = (int)q; if (r0 >= NRD - 1) r0 = NRD - 2;
            float rw = q - (float)r0;
            float pp = phase * (float)LF_N;
            int k = (int)pp; if (k >= LF_N) k = LF_N - 1;
            float pf = pp - (float)k;
            float d0 = lf_d[r0][k] + (lf_d[r0][k + 1] - lf_d[r0][k]) * pf;
            float d1 = lf_d[r0 + 1][k] + (lf_d[r0 + 1][k + 1] - lf_d[r0 + 1][k]) * pf;
            float u0 = lf_u[r0][k] + (lf_u[r0][k + 1] - lf_u[r0][k]) * pf;
            float u1 = lf_u[r0 + 1][k] + (lf_u[r0 + 1][k + 1] - lf_u[r0 + 1][k]) * pf;
            float dv = d0 + (d1 - d0) * rw;
            float uf = u0 + (u1 - u0) * rw;      /* 0..1 glottal opening */
            float av1 = sm_av > 1.2f ? 1.2f : sm_av;

            /* Mixed excitation: gentle LP tilt on periodic LF + subtle HF open-phase air */
            if (tilt_a > 0.0f) {
                tilt_y = (1.0f - tilt_a) * dv + tilt_a * tilt_y;
                dv = tilt_y;
            }

            float tap = 1.0f;
            if (T->fl & FL_TAP) {
                float u = (float)s / (float)(nsamp ? nsamp : 1);
                if (u > 0.25f && u < 0.75f)
                    tap = 1.0f - 0.85f * (0.5f - 0.5f * cosf(2.0f * (float)M_PI * (u - 0.25f) / 0.5f));
            } else if (T->fl & FL_TRILL) {
                float u = (float)s / (float)(nsamp ? nsamp : 1);
                if (u > 0.12f && u < 0.88f)
                    tap = 1.0f - 0.80f * (0.5f - 0.5f * cosf(4.0f * (float)M_PI * (u - 0.12f) / 0.76f));
            }

            float noise = rnd();
            hp_y = hp_a * (hp_y + noise - hp_x1);
            hp_x1 = noise;
            float hf_air = hp_y * (0.15f + 0.85f * uf) * av1 * (0.018f + 0.020f * tilt) * g_noise;

            float breathy = 0.016f * av1 * clampf(cur[RD] + g_breath - 0.75f, 0.0f, 2.0f);
            float asp = (sm_ah + breathy) * noise * (0.25f + 0.75f * (av1 > 0.05f ? uf : 1.0f)) * g_noise;
            float src = dv * shim * sm_av * VOICE_GAIN * tap + asp * ASP_GAIN * 10.0f + hf_air;

            /* cascade: nasal pole-zero, F1 (open-phase bandwidth), F2..F5 */
            float x = anti_tick(&anz, src);
            x = res_tick(&rnp, x);
            {
                float bw1 = cur[B1] * (1.0f + 0.6f * uf * (av1 > 1.0f ? 1.0f : av1));
                float r = expf(-(float)M_PI * (bw1 < 30.0f ? 30.0f : bw1) / SR);
                rf[0].c = -r * r;
                rf[0].b = 2.0f * r * cosw1;
                rf[0].a = 1.0f - rf[0].b - rf[0].c;
            }
            for (int i = 0; i < 5; i++) x = res_tick(&rf[i], x);

            /* 4-stage all-pass phase dispersion on voiced cascade output */
            if (g_disp > 0.01f) {
                float xd = x;
                for (int i = 0; i < 4; i++) xd = ap_tick(&ap[i], xd);
                x = x + (xd - x) * clampf(g_disp, 0.0f, 1.0f);
            }

            /* frication branch */
            float hfd = clampf(g_hf, 0.0f, 1.0f);
            n_hf += (noise - n_hf) * (1.0f - 0.55f * hfd);
            float hcomp = (T->fl & FL_SIB) ? (1.0f + 0.9f * hfd) : (1.0f + 0.12f * hfd);
            float dn = 0.8f * (n_hf - 0.6f * n_prev) * hcomp;
            n_prev = n_hf;
            float fenv = 1.0f;
            if (T->fl & FL_BURST) fenv = expf(-1.6f * (float)s / (float)(nsamp ? nsamp : 1));
            else if (T->fl & FL_DECAY) fenv = 1.0f - smooth01((float)s / (float)(nsamp ? nsamp : 1));
            if (T->fl & FL_SIB) fenv *= g_sib * (0.55f + 0.45f * sinf((float)M_PI * (float)s / (float)(nsamp ? nsamp : 1)));
            float gate = 1.0f - 0.65f * (av1 > 1.0f ? 1.0f : av1) * (1.0f - uf);
            if (!(T->fl & FL_VOICEDOBS) && av1 < 0.05f) gate = 1.0f;
            float fric = (cur[FG1] * band_tick(&bp1, dn) + cur[FG2] * band_tick(&bp2, dn))
                         * sm_af * fenv * gate * FRIC_GAIN * 10.0f * g_noise;

            if (T->fl & FL_SIB) { sib_lp += (fric - sib_lp) * 0.88f; fric = sib_lp; }
            else sib_lp = fric;
            float mixed = x + fric;
            float clean = mixed - dc_x + 0.995f * dc_y;
            dc_x = mixed; dc_y = clean;
            float out = tanhf(clean);
            EMIT((int)(out * OUT_SCALE));
        }
        cur_f0m = tgt_f0m;
        memcpy(cur, tgt, sizeof cur);
        if (T->fl & FL_BURST) { float k = expf(-1.6f); cur[AF] *= k; sm_af *= k; }
        if (T->fl & FL_DECAY) { cur[AF] = 0.0f; sm_af = 0.0f; }
    }
    if (cp > 0) { fwrite(chunk, 2, (size_t)cp, fp); written += (uint32_t)cp; }
    fflush(fp);
    return written;
}

/* ------------------------------------------------------------------ */
static char *read_stdin_all(void) {
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        size_t k = fread(buf + len, 1, 1024, stdin);
        len += k;
        if (k < 1024) break;
    }
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) len--;
    buf[len] = '\0';
    return buf;
}

int main(int argc, char **argv) {
    float f0 = 120.0f, speed = 1.0f;
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-' && argv[argi][1] != '\0') {
        if (!strcmp(argv[argi], "-f") && argi + 1 < argc) f0 = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-s") && argi + 1 < argc) speed = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-r") && argi + 1 < argc) SR = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-n") && argi + 1 < argc) g_noise = (float)atof(argv[++argi]) / 0.40f;
        else if (!strcmp(argv[argi], "-l") && argi + 1 < argc) ++argi;
        else if (!strcmp(argv[argi], "-b") && argi + 1 < argc) g_breath = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-S") && argi + 1 < argc) g_sib = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-H") && argi + 1 < argc) g_hf = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-t") && argi + 1 < argc) g_tilt = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-D") && argi + 1 < argc) g_disp = (float)atof(argv[++argi]);
        else if (!strcmp(argv[argi], "-h") || !strcmp(argv[argi], "--help")) {
            fprintf(stderr,
                "Usage: %s [-f pitch_hz] [-s speed] [-r rate] [-n noise] [-b breath] [-t tilt] [-D disp] [\"IPA\" [out.wav]]\n"
                "  -f pitch (default 120)   -s speed (1.0)   -r sample rate (16000; 22050 = brighter /s/)\n"
                "  -n noise gain for /s ʃ f x h/ + bursts (default 0.40, 0 = none)\n"
                "  -S sibilant gain for s z sh zh ch j (default 0.40, 0 = silent, 1.0 = louder)\n"
                "  -H damping of harsh high-frequency noise (default 0.60; 0 = bright, 1 = soft)\n"
                "  -b voice quality offset: + breathy/soft, - pressed/bright (default 0)\n"
                "  -t glottal warmth/spectral tilt (default 0.35; 0 = raw bright, 0.6 = very warm)\n"
                "  -D all-pass phase dispersion (default 1.0; 0 = off)\n"
                "  no IPA arg or \"-\" reads stdin; without out.wav raw s16le mono goes to stdout\n", argv[0]);
            return 0;
        } else break;
        argi++;
    }
    if (speed < 0.3f) speed = 0.3f;
    if (SR < 8000.0f) SR = 8000.0f;

    const char *ipa = NULL, *out_path = "-";
    char *sb = NULL;
    int rem = argc - argi;
    if (rem == 0 || (rem >= 1 && !strcmp(argv[argi], "-"))) { sb = read_stdin_all(); ipa = sb; }
    else ipa = argv[argi];
    if (rem >= 2) out_path = argv[argi + 1];
    if (!ipa || !*ipa) { fprintf(stderr, "error: empty IPA input\n"); free(sb); return 1; }

    Frame *fr = (Frame *)calloc(MAX_FRAMES, sizeof(Frame));
    if (!fr) { free(sb); return 1; }
    lf_init();
    int nf = parse_ipa(ipa, fr, MAX_FRAMES, speed);

    int to_stdout = !strcmp(out_path, "-");
    FILE *fp = to_stdout ? stdout : fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "error: cannot open '%s'\n", out_path); free(fr); free(sb); return 1; }
    uint32_t ns = synth(fr, nf, f0, fp, !to_stdout);
    if (!to_stdout) {
        fclose(fp);
        fprintf(stderr, "OK: %s | frames=%d samples=%u (%.2fs)\n", out_path, nf, ns, (float)ns / SR);
    }
    free(fr); free(sb);
    return 0;
}

