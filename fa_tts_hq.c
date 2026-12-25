#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "fa_g2p.h"
#include "cp_id_table.h"
#include "snt_front_f32.h"
#include "snt_piperlite.h"

#define DEFAULT_SAMPLE_RATE       22050
#define DEFAULT_SENTENCE_SILENCE  0.22f

#define ID_PAD      0
#define ID_BOS      1
#define ID_EOS      2
#define CP_ID_COUNT ((int)(sizeof(CP_ID) / sizeof(CP_ID[0])))

/* ---------- IPA -> Piper phoneme_ids ---------- */

static int g_q_suffix = 1;

static int cp_lookup(unsigned cp) {
    int lo = 0, hi = CP_ID_COUNT;
    while (lo < hi) {
        int m = lo + ((hi - lo) >> 1);
        if (CP_ID[m].cp < cp) lo = m + 1;
        else hi = m;
    }
    return (lo < CP_ID_COUNT && CP_ID[lo].cp == cp) ? (int)CP_ID[lo].id : -1;
}

/* تبدیل واج ق (q) به q1 پیش از ارسال شناسه‌ها به مدل */
static int cp_extra_id(unsigned cp) {
    if (!g_q_suffix || cp != 'q') return -1;
    return cp_lookup('1');
}

static int count_ipa_tokens_n(const char *ipa, size_t len) {
    int n = 2; /* BOS + PAD */
    const char *p = ipa, *end = ipa + len;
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
        } else {
            prev_space = 0;
        }
        int id = cp_lookup(cp);
        if (id >= 0) {
            int xid = cp_extra_id(cp);
            n += (xid >= 0) ? 4 : 2;
            last_was_space = (cp == ' ');
        }
    }
    if (last_was_space && n >= 4) n -= 2;
    return n + 1; /* + EOS */
}

static int ipa_to_ids(const char *ipa, int32_t *out, int cap) {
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
            int needed = (xid >= 0) ? 4 : 2;
            if (n + needed < cap) {
                out[n++] = id;
                out[n++] = ID_PAD;
                if (xid >= 0) {
                    out[n++] = xid;
                    out[n++] = ID_PAD;
                }
            }
        }
    }

    int space_id = cp_lookup(' ');
    if (n >= 4 && out[n - 2] == space_id && out[n - 1] == ID_PAD) {
        n -= 2;
    }

    if (n < cap) out[n++] = ID_EOS;
    return n;
}

/* ---------- EN Standard IPA -> Persian Piper Phoneme Adapter ---------- */

static void tts_sb_str(StrBuf *dst, const char *s) {
    while (*s) sb_putc(dst, *s++);
}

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
        if (cp == 'e' && cp2 == 0x026A) { tts_sb_str(dst, "ej"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'a' && cp2 == 0x026A) { tts_sb_str(dst, "\xC9\x91j"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'o' && cp2 == 0x028A) { sb_putc(dst, 'o'); p = nx2; prev_sp = 0; continue; }
        if (cp == 'a' && cp2 == 0x028A) { tts_sb_str(dst, "\xC9\x91v"); p = nx2; prev_sp = 0; continue; }
        if (cp == 0x0254 && cp2 == 0x026A) { tts_sb_str(dst, "oj"); p = nx2; prev_sp = 0; continue; }
        if (cp == 't' && cp2 == 0x0283) { tts_sb_str(dst, "t\xCA\x83"); p = nx2; prev_sp = 0; continue; }
        if (cp == 'd' && cp2 == 0x0292) { tts_sb_str(dst, "d\xCA\x92"); p = nx2; prev_sp = 0; continue; }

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
            case 0x02C8: tts_sb_str(dst, "\xCB\x88"); break;
            case 0x02CC: tts_sb_str(dst, "\xCB\x8C"); break;
            case 0x02D0: break; /* i->iː and u->uː already emit ː; skip extra ː to prevent iːː / uːː / ɑː */
            case 0x00E6: sb_putc(dst, 'a'); break;
            case 0x0251: tts_sb_str(dst, "\xC9\x91"); break;
            case 0x0254: sb_putc(dst, 'o'); break;
            case 0x0259: sb_putc(dst, 'a'); break; /* ə (schwa + ʌ in eng-us) -> a (according, about, love) */
            case 0x028C: sb_putc(dst, 'a'); break;
            case 0x025B: sb_putc(dst, 'e'); break;
            case 0x025D: tts_sb_str(dst, "er"); break;
            case 0x026A: sb_putc(dst, 'i'); break;
            case 'i':    tts_sb_str(dst, "i\xCB\x90"); break;
            case 0x028A: sb_putc(dst, 'u'); break;
            case 'u':    tts_sb_str(dst, "u\xCB\x90"); break;
            case 0x026B: sb_putc(dst, 'l'); break;
            case 0x0279: sb_putc(dst, 'r'); break;
            case 0x014B: tts_sb_str(dst, "n\xC9\xA1"); break;
            case 0x03B8: sb_putc(dst, 's'); break;
            case 0x00F0: sb_putc(dst, 'z'); break;
            case 'w':    sb_putc(dst, 'v'); break;
            case 'g':
            case 0x0261: tts_sb_str(dst, "\xC9\xA1"); break;
            case 0x0283: tts_sb_str(dst, "\xCA\x83"); break;
            case 0x0292: tts_sb_str(dst, "\xCA\x92"); break;
            default:
                if (cp < 128) sb_putc(dst, (char)cp);
                break;
        }
    }
}

typedef struct {
    StrBuf piper_ipa;
    int    debug;
} TtsStreamCtx;

static void tts_emit_cb(FaLangTag lang, const char *ipa, size_t len, void *user) {
    TtsStreamCtx *ctx = (TtsStreamCtx *)user;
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

/* ---------- Utilities ---------- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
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

typedef struct {
    void *ptr;
    size_t size;
} MappedFile;

static int mmap_file_ro(const char *path, MappedFile *mf) {
    mf->ptr = NULL;
    mf->size = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        fprintf(stderr, "error: cannot stat %s\n", path);
        close(fd);
        return -1;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    mf->ptr = p;
    mf->size = (size_t)st.st_size;
    return 0;
}

static void munmap_file(MappedFile *mf) {
    if (mf->ptr && mf->size > 0) munmap(mf->ptr, mf->size);
    mf->ptr = NULL;
    mf->size = 0;
}

/* ---------- Reusable Buffers & Engine ---------- */

typedef struct {
    FaG2P g2p;
    snt_front_model front;
    snt_piperlite_model dec;
    FILE *out_fp;
    int sample_rate;
    float length_scale;
    float sentence_silence;
    float paragraph_silence;
    float gain;
    int as_s16, quiet, debug;

    /* Reusable arenas to avoid per-clause malloc/free overhead */
    int32_t *ids;        int ids_cap;
    int32_t *durs;       int durs_cap;
    float *dur_arena;    size_t dur_arena_cap;
    float *latent;       size_t latent_cap;
    float *lat_arena;    size_t lat_arena_cap;
    float *audio;        size_t audio_cap;
    float *dec_arena;    size_t dec_arena_cap;
    int16_t *s16_buf;    size_t s16_cap;
    float *f32_buf;      size_t f32_cap;
    size_t total_samples;
} Engine;

static int ensure_f32(float **ptr, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    float *np = (float *)realloc(*ptr, need * sizeof(float));
    if (!np) return -1;
    *ptr = np; *cap = need;
    return 0;
}

static int ensure_i32(int32_t **ptr, int *cap, int need) {
    if (need <= *cap) return 0;
    int32_t *np = (int32_t *)realloc(*ptr, (size_t)need * sizeof(int32_t));
    if (!np) return -1;
    *ptr = np; *cap = need;
    return 0;
}

static int write_pcm_batched(Engine *E, const float *pcm, int n) {
    if (n <= 0) return 0;
    FILE *fp = E->out_fp ? E->out_fp : stdout;
    if (!E->as_s16) {
        if (E->gain == 1.0f) {
            if (fwrite(pcm, sizeof(float), (size_t)n, fp) != (size_t)n) return -1;
        } else {
            if (ensure_f32(&E->f32_buf, &E->f32_cap, (size_t)n) != 0) return -1;
            for (int i = 0; i < n; i++) E->f32_buf[i] = pcm[i] * E->gain;
            if (fwrite(E->f32_buf, sizeof(float), (size_t)n, fp) != (size_t)n) return -1;
        }
        E->total_samples += (size_t)n;
        return 0;
    }
    if ((size_t)n > E->s16_cap) {
        int16_t *nb = (int16_t *)realloc(E->s16_buf, (size_t)n * sizeof(int16_t));
        if (!nb) return -1;
        E->s16_buf = nb; E->s16_cap = (size_t)n;
    }
    int16_t *dst = E->s16_buf;
    for (int i = 0; i < n; i++) {
        float x = pcm[i] * E->gain;
        if (x > 1.0f) x = 1.0f;
        else if (x < -1.0f) x = -1.0f;
        dst[i] = (int16_t)lrintf(x * 32767.0f);
    }
    if (fwrite(dst, sizeof(int16_t), (size_t)n, fp) != (size_t)n) return -1;
    E->total_samples += (size_t)n;
    return 0;
}

static int write_silence_sec(Engine *E, float sec) {
    if (sec <= 0.0f) return 0;
    int n_samples = (int)lrintf(sec * (float)E->sample_rate);
    if (n_samples <= 0) return 0;
    if (ensure_f32(&E->audio, &E->audio_cap, (size_t)n_samples) != 0) return -1;
    memset(E->audio, 0, (size_t)n_samples * sizeof(float));
    if (write_pcm_batched(E, E->audio, n_samples) != 0 || fflush(E->out_fp ? E->out_fp : stdout) != 0) return -1;
    return 0;
}

static void engine_free_arenas(Engine *E) {
    free(E->ids); free(E->durs);
    free(E->dur_arena); free(E->latent); free(E->lat_arena);
    free(E->audio); free(E->dec_arena); free(E->s16_buf); free(E->f32_buf);
}

static int speak_phonemes_single(Engine *E, const char *phon) {
    const char *q = phon;
    while (*q && isspace((unsigned char)*q)) q++;
    if (!*q) return 0;

    /* هر 'q' به 'q1' و دو توکن اضافه (id + PAD) تبدیل می‌شود، پس ظرفیت را 4 برابر در نظر می‌گیریم */
    int need_cap = (int)strlen(phon) * 4 + 16;
    if (ensure_i32(&E->ids, &E->ids_cap, need_cap) != 0) return -1;

    int n_tokens = ipa_to_ids(phon, E->ids, E->ids_cap);

    if (E->debug) {
        fprintf(stderr, "IPA: %s\nIDs (%d):", phon, n_tokens);
        for (int i = 0; i < n_tokens; i++) fprintf(stderr, " %d", (int)E->ids[i]);
        fprintf(stderr, "\n");
    }

    if (n_tokens <= 3) return 0;

    double t0 = now_sec();
    size_t dur_arena_n = snt_front_duration_arena_floats(&E->front, n_tokens);
    if (ensure_i32(&E->durs, &E->durs_cap, n_tokens) != 0 ||
        ensure_f32(&E->dur_arena, &E->dur_arena_cap, dur_arena_n) != 0)
        return -1;

    long frames = snt_front_durations(&E->front, E->ids, n_tokens, E->length_scale,
                                      E->durs, E->dur_arena, dur_arena_n);
    if (frames <= 0) {
        fprintf(stderr, "warn: duration failed (tokens=%d), skipped\n", n_tokens);
        return 0;
    }

    size_t lat_n = (size_t)E->front.a_out * (size_t)frames;
    size_t lat_arena_n = snt_front_latent_arena_floats(&E->front, n_tokens, frames);
    int n_samples = (int)frames * SNT_PIPERLITE_HOP;
    size_t dec_arena_n = snt_piperlite_arena_floats(&E->dec, (int)frames);

    if (ensure_f32(&E->latent, &E->latent_cap, lat_n) != 0 ||
        ensure_f32(&E->lat_arena, &E->lat_arena_cap, lat_arena_n) != 0 ||
        ensure_f32(&E->audio, &E->audio_cap, (size_t)n_samples) != 0 ||
        ensure_f32(&E->dec_arena, &E->dec_arena_cap, dec_arena_n) != 0)
        return -1;

    if (snt_front_latent(&E->front, E->ids, E->durs, n_tokens, frames,
                         E->latent, E->lat_arena, lat_arena_n) != 0 ||
        snt_piperlite_synthesize(&E->dec, E->latent, (int)frames,
                                 E->audio, E->dec_arena, dec_arena_n) != 0) {
        fprintf(stderr, "warn: synthesis failed (tokens=%d), skipped\n", n_tokens);
        return 0;
    }

    double elapsed = now_sec() - t0;
    if (write_pcm_batched(E, E->audio, n_samples) != 0 || fflush(E->out_fp ? E->out_fp : stdout) != 0) return -1;

    if (!E->quiet) {
        double audio_sec = (double)n_samples / (double)E->sample_rate;
        fprintf(stderr, "[%s] tokens=%d audio=%.2fs RTF=%.3f\n",
                phon, n_tokens, audio_sec, elapsed / audio_sec);
    }
    return 0;
}

/* اگر طول یک عبارت از سقف آموزشی مدل (d_max_tokens) بیشتر شد، روی مرز فاصله می‌شکند */
static int speak_phonemes(Engine *E, const char *phon) {
    size_t len = strlen(phon);
    int max_tok = (E->front.d_max_tokens > 32) ? E->front.d_max_tokens : 480;
    if (count_ipa_tokens_n(phon, len) <= max_tok) {
        return speak_phonemes_single(E, phon);
    }

    const char *cur = phon;
    const char *end = phon + len;
    while (cur < end) {
        while (cur < end && *cur == ' ') cur++;
        if (cur >= end) break;
        size_t rem = (size_t)(end - cur);
        if (count_ipa_tokens_n(cur, rem) <= max_tok) {
            return speak_phonemes_single(E, cur);
        }
        size_t best_sp = 0;
        for (size_t k = 1; k < rem; k++) {
            if (cur[k] == ' ') {
                if (count_ipa_tokens_n(cur, k) <= max_tok) best_sp = k;
                else break;
            }
        }
        if (best_sp == 0) {
            /* هیچ فاصله‌ای در بازهٔ مجاز نبود: کل باقی‌مانده را ارسال کن */
            return speak_phonemes_single(E, cur);
        }
        char *part = (char *)xmalloc(best_sp + 1);
        memcpy(part, cur, best_sp);
        part[best_sp] = '\0';
        int rc = speak_phonemes_single(E, part);
        free(part);
        if (rc != 0) return rc;
        cur += best_sp + 1;
    }
    return 0;
}

/* ---------- Text -> Paragraphs -> IPA -> Clauses ---------- */

static int has_more_ipa_content(const char *p) {
    while (*p) {
        if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n' && !is_piper_punct(*p))
            return 1;
        p++;
    }
    return 0;
}

static int speak_paragraph(Engine *E, const char *text, int split_all) {
    if (E->debug) {
        char *norm_dbg = fa_normalize_text_ex(text, &E->g2p.fa_dict, &E->g2p.latin_dict, &E->g2p.rules);
        char *dbg_1    = replace_all(norm_dbg, "\xEE\x80\x81", "و");
        char *dbg_2    = replace_all(dbg_1, "\xEE\x80\x82", "نه");
        char *dbg_norm = replace_all(dbg_2, "\xEE\x80\x83", "ً");
        free(dbg_1);
        free(dbg_2);
        fprintf(stderr, "NORM: %s\n", dbg_norm);
        free(dbg_norm);
        free(norm_dbg);
        fprintf(stderr, "STREAM:\n");
    }

    TtsStreamCtx sctx;
    sb_init(&sctx.piper_ipa, 256);
    sctx.debug = E->debug;
    if (fa_g2p_stream(&E->g2p, text, tts_emit_cb, &sctx) != 0) {
        free(sctx.piper_ipa.data);
        return -1;
    }
    char *ipa = sctx.piper_ipa.data;

    int rc = 0;
    const char *start = ipa;
    const char *p = ipa;

    while (1) {
        char c = *p;
        int at_end = (c == '\0');
        int is_brk = !at_end && (split_all ? is_piper_punct(c) : is_sentence_break_punct(c));

        if (at_end || is_brk) {
            const char *end = is_brk ? (p + 1) : p;
            size_t len = (size_t)(end - start);
            if (len > 0) {
                char *sub = (char *)malloc(len + 1);
                if (!sub) { rc = -1; break; }
                memcpy(sub, start, len);
                sub[len] = '\0';

                rc = speak_phonemes(E, sub);
                free(sub);
                if (rc != 0) break;

                if (is_brk && E->sentence_silence > 0.0f &&
                    is_sentence_break_punct(c) && has_more_ipa_content(p + 1)) {
                    float pause_sec = (c == ';' || c == ':')
                                      ? (E->sentence_silence * 0.55f)
                                      : E->sentence_silence;
                    if (write_silence_sec(E, pause_sec) != 0) { rc = -1; break; }
                }
            }
            if (at_end) break;
            start = p + 1;
        }
        p++;
    }

    free(ipa);
    return rc;
}

/* بررسی شکست پاراگراف (دو یا چند خط جدید با فاصله‌های احتمالی بین آن‌ها) */
static const char *match_paragraph_break(const char *p) {
    if (*p != '\n' && *p != '\r') return NULL;
    int nl_count = 0;
    const char *q = p;
    while (*q) {
        if (*q == '\r') {
            q++;
            if (*q == '\n') q++;
            nl_count++;
        } else if (*q == '\n') {
            q++;
            nl_count++;
        } else if (*q == ' ' || *q == '\t') {
            q++;
        } else {
            break;
        }
    }
    return (nl_count >= 2) ? q : NULL;
}

static int has_non_space(const char *s) {
    while (*s) {
        if (!isspace((unsigned char)*s)) return 1;
        s++;
    }
    return 0;
}

static int speak_text(Engine *E, const char *text, int split_all) {
    const char *p = text;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return 0;

    int rc = 0;
    int spoken_any = 0;

    while (*p) {
        const char *seg_start = p;
        const char *seg_end = p;
        const char *next_para = NULL;

        while (*p) {
            const char *after_pb = match_paragraph_break(p);
            if (after_pb) {
                seg_end = p;
                next_para = after_pb;
                break;
            }
            p++;
            seg_end = p;
        }

        size_t len = (size_t)(seg_end - seg_start);
        if (len > 0) {
            char *para = (char *)malloc(len + 1);
            if (!para) return -1;
            memcpy(para, seg_start, len);
            para[len] = '\0';

            if (has_non_space(para)) {
                if (spoken_any && E->paragraph_silence > 0.0f) {
                    if (write_silence_sec(E, E->paragraph_silence) != 0) {
                        free(para);
                        return -1;
                    }
                }
                rc = speak_paragraph(E, para, split_all);
                spoken_any = 1;
            }
            free(para);
            if (rc != 0) return rc;
        }

        if (!next_para) break;
        p = next_para;
    }

    return 0;
}

/* ---------- Main ---------- */

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options] [text]\n"
        "  -m <dir>                  base dir for G2P bins & piperlite/{front,decoder} (default: .)\n"
        "  --front <dir>             override front dir (default: <dir>/piperlite/front or <dir>/front)\n"
        "  --decoder <dir>           override decoder dir (default: <dir>/piperlite/decoder or <dir>/decoder)\n"
        "  -d, --dict <file>         override dic_fa.bin path (default: <dir>/dic_fa.bin)\n"
        "  -H, --homograph <file>    override homograph.bin path (default: <dir>/homograph.bin)\n"
        "  -r, --rules <file>        override fa_rules.bin path (default: <dir>/fa_rules.bin)\n"
        "  -P, --pos <file>          override pos_model.bin path (default: <model_dir>/pos_model.bin)\n"
        "  -Z, --ezafe <file>        override ezafe_model.bin path (default: <model_dir>/ezafe_model.bin)\n"
        "  -L, --en-dict <file>      override en_dic.bin path (default: <model_dir>/en_dic.bin)\n"
        "  -E, --en-homograph <file> override en_homograph.bin path (default: <model_dir>/en_homograph.bin)\n"
        "  -R, --en-rules <file>     override en_rules.bin path (default: <model_dir>/en_rules.bin)\n"
        "  -o <file>                 output RAW PCM file (default: stdout)\n"
        "  --text \"...\"              speak this text once and exit (or pass positional [text]; else stdin)\n"
        "  -l, --length-scale <f>    speaking rate scale (default: 1.0)\n"
        "  -s, --sentence-silence <s> silence between sentences in seconds (default: 0.22)\n"
        "  --paragraph-silence <s>   silence between paragraphs in seconds (default: 2x sentence)\n"
        "  -g, --gain <float>        output gain (default: 1.0)\n"
        "  --f32                     output raw 32-bit float PCM instead of s16le\n"
        "  --format s16|f32          output PCM format (default: s16)\n"
        "  --phonemes                stdin/text is already IPA phonemes (skip G2P)\n"
        "  --sentence-units          only . ? ! ; : split units; commas stay inside\n"
        "  --no-q1                   do not append '1' after 'q' phoneme IDs\n"
        "  --debug                   print normalized text, STREAM, IPA, and IDs to stderr\n"
        "  --quiet                   suppress per-utterance RTF logs\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_dir = ".";
    const char *front_arg = NULL, *dec_arg = NULL, *text = NULL;
    const char *dic_arg = NULL;
    const char *ldic_arg = NULL;
    const char *en_homo_arg = NULL;
    const char *en_rules_arg = NULL;
    const char *homo_arg = NULL;
    const char *rules_arg = NULL;
    const char *pos_arg = NULL;
    const char *ez_arg = NULL;
    const char *out_path = "-";
    int para_silence_explicit = 0;

    Engine E;
    memset(&E, 0, sizeof(E));
    E.sample_rate = DEFAULT_SAMPLE_RATE;
    E.length_scale = 1.0f;
    E.sentence_silence = DEFAULT_SENTENCE_SILENCE;
    E.paragraph_silence = DEFAULT_SENTENCE_SILENCE * 2.0f;
    E.gain = 1.0f;
    E.as_s16 = 1; /* پیش‌فرض همسان با fa_tts.c: s16le (برای float32 از --f32 یا --format f32 استفاده کنید) */
    int phonemes_mode = 0, split_all = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--front") == 0 && i + 1 < argc) front_arg = argv[++i];
        else if (strcmp(argv[i], "--decoder") == 0 && i + 1 < argc) dec_arg = argv[++i];
        else if ((strcmp(argv[i], "--dict") == 0 || strcmp(argv[i], "-d") == 0) && i + 1 < argc) dic_arg = argv[++i];
        else if ((strcmp(argv[i], "--en-dict") == 0 || strcmp(argv[i], "--latin-dict") == 0 || strcmp(argv[i], "-L") == 0) && i + 1 < argc) ldic_arg = argv[++i];
        else if ((strcmp(argv[i], "--en-homograph") == 0 || strcmp(argv[i], "-E") == 0) && i + 1 < argc) en_homo_arg = argv[++i];
        else if ((strcmp(argv[i], "--en-rules") == 0 || strcmp(argv[i], "-R") == 0) && i + 1 < argc) en_rules_arg = argv[++i];
        else if ((strcmp(argv[i], "--homograph") == 0 || strcmp(argv[i], "-H") == 0) && i + 1 < argc) homo_arg = argv[++i];
        else if ((strcmp(argv[i], "--rules") == 0 || strcmp(argv[i], "-r") == 0) && i + 1 < argc) rules_arg = argv[++i];
        else if ((strcmp(argv[i], "--pos") == 0 || strcmp(argv[i], "-P") == 0) && i + 1 < argc) pos_arg = argv[++i];
        else if ((strcmp(argv[i], "--ezafe") == 0 || strcmp(argv[i], "-Z") == 0) && i + 1 < argc) ez_arg = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) text = argv[++i];
        else if ((strcmp(argv[i], "--length-scale") == 0 || strcmp(argv[i], "-l") == 0) && i + 1 < argc) E.length_scale = strtof(argv[++i], NULL);
        else if ((strcmp(argv[i], "--sentence-silence") == 0 || strcmp(argv[i], "-s") == 0) && i + 1 < argc) E.sentence_silence = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--paragraph-silence") == 0 && i + 1 < argc) {
            E.paragraph_silence = strtof(argv[++i], NULL);
            para_silence_explicit = 1;
        }
        else if ((strcmp(argv[i], "--gain") == 0 || strcmp(argv[i], "-g") == 0) && i + 1 < argc) E.gain = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--f32") == 0) E.as_s16 = 0;
        else if (strcmp(argv[i], "--s16") == 0) E.as_s16 = 1;
        else if (strcmp(argv[i], "--phonemes") == 0) phonemes_mode = 1;
        else if (strcmp(argv[i], "--sentence-units") == 0) split_all = 0;
        else if (strcmp(argv[i], "--no-q1") == 0) g_q_suffix = 0;
        else if (strcmp(argv[i], "--debug") == 0) E.debug = 1;
        else if (strcmp(argv[i], "--quiet") == 0) E.quiet = 1;
        else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            if (strcmp(f, "s16") == 0) E.as_s16 = 1;
            else if (strcmp(f, "f32") == 0) E.as_s16 = 0;
            else { print_usage(argv[0]); return 1; }
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        else if (argv[i][0] != '-' && !text) {
            text = argv[i];
        }
        else { print_usage(argv[0]); return 1; }
    }
    if (!para_silence_explicit) {
        E.paragraph_silence = E.sentence_silence * 2.0f;
    }

    char front_dir_buf[512], dec_dir_buf[512];
    char dic_path_buf[512], ldic_path_buf[512], en_homo_buf_path[512], en_rules_buf_path[512];
    char homo_path_buf[512], rules_path_buf[512], pos_path_buf[512], ez_path_buf[512];

    const char *front_dir = NULL;
    if (front_arg && *front_arg) {
        front_dir = front_arg;
    } else {
        char probe_f[1024];
        join_dir_file(front_dir_buf, sizeof(front_dir_buf), model_dir, "piperlite/front");
        snprintf(probe_f, sizeof(probe_f), "%s/meta.bin", front_dir_buf);
        if (access(probe_f, R_OK) != 0) {
            join_dir_file(front_dir_buf, sizeof(front_dir_buf), model_dir, "front");
        }
        front_dir = front_dir_buf;
    }
    const char *dec_dir = NULL;
    if (dec_arg && *dec_arg) {
        dec_dir = dec_arg;
    } else {
        char probe_d[1024];
        join_dir_file(dec_dir_buf, sizeof(dec_dir_buf), model_dir, "piperlite/decoder");
        snprintf(probe_d, sizeof(probe_d), "%s/meta.bin", dec_dir_buf);
        if (access(probe_d, R_OK) != 0) {
            join_dir_file(dec_dir_buf, sizeof(dec_dir_buf), model_dir, "decoder");
        }
        dec_dir = dec_dir_buf;
    }
    const char *dic_path      = pick_path(dic_arg,      model_dir, "dic_fa.bin",       dic_path_buf,      sizeof(dic_path_buf));
    const char *ldic_path     = pick_path(ldic_arg,     model_dir, "en_dic.bin",       ldic_path_buf,     sizeof(ldic_path_buf));
    const char *en_homo_path  = pick_path(en_homo_arg,  model_dir, "en_homograph.bin", en_homo_buf_path,  sizeof(en_homo_buf_path));
    const char *en_rules_path = pick_path(en_rules_arg, model_dir, "en_rules.bin",     en_rules_buf_path, sizeof(en_rules_buf_path));
    const char *homo_path     = pick_path(homo_arg,     model_dir, "homograph.bin",    homo_path_buf,     sizeof(homo_path_buf));
    const char *rules_path    = pick_path(rules_arg,    model_dir, "fa_rules.bin",     rules_path_buf,    sizeof(rules_path_buf));
    const char *pos_path      = pick_path(pos_arg,      model_dir, "pos_model.bin",    pos_path_buf,      sizeof(pos_path_buf));
    const char *ez_path       = pick_path(ez_arg,       model_dir, "ezafe_model.bin",  ez_path_buf,       sizeof(ez_path_buf));

    char path[1024];
    MappedFile fm = {0}, fw = {0}, dm = {0}, dw = {0};
    MappedFile fdict = {0}, ldict = {0}, ehdict = {0}, erdict = {0}, hdict = {0}, rdict = {0}, pdict = {0}, zdict = {0};
    snprintf(path, sizeof(path), "%s/meta.bin", front_dir);
    if (mmap_file_ro(path, &fm) != 0) return 1;
    snprintf(path, sizeof(path), "%s/front_weights_f32.bin", front_dir);
    if (mmap_file_ro(path, &fw) != 0) return 1;
    snprintf(path, sizeof(path), "%s/meta.bin", dec_dir);
    if (mmap_file_ro(path, &dm) != 0) return 1;
    snprintf(path, sizeof(path), "%s/weights_f32.bin", dec_dir);
    if (mmap_file_ro(path, &dw) != 0) return 1;

    if (!phonemes_mode) {
        if (mmap_file_ro(dic_path, &fdict) != 0) return 1;
        if (ldic_arg && *ldic_arg) {
            if (mmap_file_ro(ldic_path, &ldict) != 0) return 1;
        } else if (access(ldic_path, R_OK) == 0) {
            if (mmap_file_ro(ldic_path, &ldict) != 0) return 1;
        } else {
            char legacy_buf[512];
            join_dir_file(legacy_buf, sizeof(legacy_buf), model_dir, "latin_dic.bin");
            if (access(legacy_buf, R_OK) == 0 && mmap_file_ro(legacy_buf, &ldict) != 0) return 1;
        }
        if ((en_homo_arg && *en_homo_arg) || access(en_homo_path, R_OK) == 0) {
            if (mmap_file_ro(en_homo_path, &ehdict) != 0) return 1;
        }
        if ((en_rules_arg && *en_rules_arg) || access(en_rules_path, R_OK) == 0) {
            if (mmap_file_ro(en_rules_path, &erdict) != 0) return 1;
        }
        if ((pos_arg && *pos_arg) || access(pos_path, R_OK) == 0) {
            if (mmap_file_ro(pos_path, &pdict) != 0) return 1;
        }
        if ((ez_arg && *ez_arg) || access(ez_path, R_OK) == 0) {
            if (mmap_file_ro(ez_path, &zdict) != 0) return 1;
        }
        if (mmap_file_ro(homo_path, &hdict) != 0) return 1;
        if (!(rules_arg && *rules_arg) && access(rules_path, R_OK) != 0) {
            join_dir_file(rules_path_buf, sizeof(rules_path_buf), model_dir, "g2p_rules.bin");
            if (access(rules_path_buf, R_OK) == 0) rules_path = rules_path_buf;
        }
        if (mmap_file_ro(rules_path, &rdict) != 0) return 1;

        int g2p_rc = fa_g2p_init(&E.g2p,
                                 (const uint8_t *)fdict.ptr, fdict.size,
                                 NULL, 0,
                                 (const uint8_t *)hdict.ptr, hdict.size,
                                 (const uint8_t *)rdict.ptr, rdict.size);
        if (g2p_rc != 0) {
            fprintf(stderr, "error: fa_g2p_init failed (code=%d)\n", g2p_rc);
            return 1;
        }
        if (pdict.ptr && fa_g2p_init_pos(&E.g2p, (const uint8_t *)pdict.ptr, pdict.size) != 0) {
            fprintf(stderr, "error: fa_g2p_init_pos failed\n");
            return 1;
        }
        if (zdict.ptr && fa_g2p_init_ezafe(&E.g2p, (const uint8_t *)zdict.ptr, zdict.size) != 0) {
            fprintf(stderr, "error: fa_g2p_init_ezafe failed\n");
            return 1;
        }
        if (ldict.ptr || ehdict.ptr || erdict.ptr) {
            int en_rc = fa_g2p_init_en(&E.g2p,
                                       (const uint8_t *)ldict.ptr, ldict.size,
                                       (const uint8_t *)ehdict.ptr, ehdict.size,
                                       (const uint8_t *)erdict.ptr, erdict.size);
            if (en_rc != 0) {
                fprintf(stderr, "error: fa_g2p_init_en failed (code=%d)\n", en_rc);
                return 1;
            }
        }
    }

    if (snt_front_init(&E.front, fm.ptr, fm.size, (const float *)fw.ptr, fw.size / sizeof(float)) != 0) {
        fprintf(stderr, "error: snt_front_init failed\n"); return 1;
    }
    if (snt_piperlite_init(&E.dec, dm.ptr, dm.size, (const float *)dw.ptr, dw.size / sizeof(float)) != 0) {
        fprintf(stderr, "error: snt_piperlite_init failed\n"); return 1;
    }

    E.out_fp = stdout;
    if (strcmp(out_path, "-") != 0) {
        E.out_fp = fopen(out_path, "wb");
        if (!E.out_fp) {
            fprintf(stderr, "error: cannot open output '%s': %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    if (!E.quiet && E.out_fp == stdout) {
        const char *f = E.as_s16 ? "s16le" : "float32le";
        fprintf(stderr, "ready: pacat --format=%s --rate=%d --channels=1\n", f, E.sample_rate);
    }

    int rc = 0;
    if (text) {
        rc = phonemes_mode ? speak_phonemes(&E, text) : speak_text(&E, text, split_all);
    } else {
        char *line = NULL;
        size_t cap = 0;
        int had_spoken_line = 0;
        int pending_blank_lines = 0;

        while (getline(&line, &cap, stdin) != -1) {
            size_t n = strlen(line);
            while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
            const char *p = line;
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) {
                if (had_spoken_line) pending_blank_lines++;
                continue;
            }
            if (had_spoken_line) {
                float pause_sec = (pending_blank_lines > 0)
                                  ? E.paragraph_silence
                                  : E.sentence_silence;
                if (pause_sec > 0.0f && write_silence_sec(&E, pause_sec) != 0) {
                    rc = -1;
                    break;
                }
            }
            pending_blank_lines = 0;
            rc = phonemes_mode ? speak_phonemes(&E, p) : speak_text(&E, p, split_all);
            had_spoken_line = 1;
            if (rc != 0) break;
        }
        free(line);
    }

    if (E.out_fp && E.out_fp != stdout) fclose(E.out_fp);
    if (!E.quiet && rc == 0 && E.total_samples > 0 && strcmp(out_path, "-") != 0) {
        fprintf(stderr, "ok: samples=%zu (%.2fs @ %dHz %s)\n",
                E.total_samples, (double)E.total_samples / (double)E.sample_rate,
                E.sample_rate, E.as_s16 ? "s16le" : "f32le");
    }

    engine_free_arenas(&E);
    munmap_file(&zdict); munmap_file(&pdict);
    munmap_file(&erdict); munmap_file(&ehdict); munmap_file(&rdict); munmap_file(&hdict); munmap_file(&ldict); munmap_file(&fdict);
    munmap_file(&dw); munmap_file(&dm); munmap_file(&fw); munmap_file(&fm);
    return rc == 0 ? 0 : 1;
}
