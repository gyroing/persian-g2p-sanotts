/* fa2ipa.c -- Persian Text -> Pure IPA Phonemes (via fa_g2p.h)
 *
 * Outputs only raw Persian IPA phonemes to stdout (or -o file)
 * for direct piping into fa_formant or any IPA-based speech synthesizer.
 *
 * Build:
 *   cc -O3 -std=c99 -Wall -Wextra -Iinclude fa2ipa.c -lm -o fa2ipa
 *
 * Usage:
 *   ./fa2ipa "سلام دنیا"
 *   ./fa_formant "$(./fa2ipa 'اعمال حاکمیت')" out.wav
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/fa_g2p.h"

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
        "  -m <dir>    base dir for G2P bins (default: .)\n"
        "  -d <file>   override dic_fa.bin path (default: <dir>/dic_fa.bin)\n"
        "  -L <file>   override en_dic.bin path (default: <dir>/en_dic.bin)\n"
        "  -E <file>   override en_homograph.bin path (default: <dir>/en_homograph.bin)\n"
        "  -R <file>   override en_rules.bin path (default: <dir>/en_rules.bin)\n"
        "  -H <file>   override homograph.bin path (default: <dir>/homograph.bin)\n"
        "  -r <file>   override fa_rules.bin path (default: <dir>/fa_rules.bin)\n"
        "  -P <file>   override pos_model.bin path (default: <dir>/pos_model.bin)\n"
        "  -Z <file>   override ezafe_model.bin path (default: <dir>/ezafe_model.bin)\n"
        "  -o <file>   output file (default: stdout)\n"
        "  --stream    output language-tagged tokens ([FA:...] [EN:...] [P:...])\n"
        "  --pos       print contextual Persian POS tags (FPOS v1) to stderr\n"
        "  --debug     print NORM to stderr\n",
        prog);
}

static void fa2ipa_stream_cb(FaLangTag lang, const char *ipa, size_t len, void *user) {
    FILE *fp = (FILE *)user;
    const char *tag = (lang == FA_LANG_FA) ? "FA" : (lang == FA_LANG_EN ? "EN" : "P");
    fprintf(fp, "[%s:%.*s] ", tag, (int)len, ipa);
}

int main(int argc, char **argv) {
    const char *model_dir   = ".";
    const char *dic_arg     = NULL;
    const char *ldic_arg    = NULL;
    const char *en_homo_arg = NULL;
    const char *en_rule_arg = NULL;
    const char *homo_arg    = NULL;
    const char *rules_arg   = NULL;
    const char *pos_arg     = NULL;
    const char *ez_arg      = NULL;
    const char *out_path    = "-";
    const char *text_arg    = NULL;
    int debug               = 0;
    int pos_mode            = 0;
    int stream_mode         = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)      model_dir   = argv[++i];
        else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) dic_arg     = argv[++i];
        else if ((strcmp(argv[i], "-L") == 0 || strcmp(argv[i], "--en-dic") == 0) && i + 1 < argc) ldic_arg = argv[++i];
        else if ((strcmp(argv[i], "-E") == 0 || strcmp(argv[i], "--en-homo") == 0) && i + 1 < argc) en_homo_arg = argv[++i];
        else if ((strcmp(argv[i], "-R") == 0 || strcmp(argv[i], "--en-rules") == 0) && i + 1 < argc) en_rule_arg = argv[++i];
        else if (strcmp(argv[i], "-H") == 0 && i + 1 < argc) homo_arg    = argv[++i];
        else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) rules_arg   = argv[++i];
        else if (strcmp(argv[i], "-P") == 0 && i + 1 < argc) pos_arg     = argv[++i];
        else if (strcmp(argv[i], "-Z") == 0 && i + 1 < argc) ez_arg      = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path    = argv[++i];
        else if (strcmp(argv[i], "--stream") == 0)           stream_mode = 1;
        else if (strcmp(argv[i], "--pos") == 0)              pos_mode    = 1;
        else if (strcmp(argv[i], "--debug") == 0)            debug       = 1;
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

    char dic_path_buf[512], ldic_path_buf[512], en_homo_buf_path[512], en_rule_buf_path[512], homo_path_buf[512], rules_path_buf[512], pos_path_buf[512], ez_path_buf[512];
    const char *use_dic     = pick_path(dic_arg,     model_dir, "dic_fa.bin",       dic_path_buf,     sizeof(dic_path_buf));
    const char *use_ldic    = pick_path(ldic_arg,    model_dir, "en_dic.bin",       ldic_path_buf,    sizeof(ldic_path_buf));
    const char *use_en_homo = pick_path(en_homo_arg, model_dir, "en_homograph.bin", en_homo_buf_path, sizeof(en_homo_buf_path));
    const char *use_en_rule = pick_path(en_rule_arg, model_dir, "en_rules.bin",     en_rule_buf_path, sizeof(en_rule_buf_path));
    const char *use_homo    = pick_path(homo_arg,    model_dir, "homograph.bin",    homo_path_buf,    sizeof(homo_path_buf));
    const char *use_rules   = pick_path(rules_arg,   model_dir, "fa_rules.bin",     rules_path_buf,   sizeof(rules_path_buf));
    const char *use_pos     = pick_path(pos_arg,     model_dir, "pos_model.bin",    pos_path_buf,     sizeof(pos_path_buf));
    const char *use_ez      = pick_path(ez_arg,      model_dir, "ezafe_model.bin",  ez_path_buf,      sizeof(ez_path_buf));

    size_t dict_sz = 0, ldic_sz = 0, en_homo_sz = 0, en_rule_sz = 0, homo_sz = 0, rules_sz = 0, pos_sz = 0, ez_sz = 0;
    unsigned char *dict_buf    = load_file(use_dic,   &dict_sz);
    unsigned char *homo_buf    = load_file(use_homo,  &homo_sz);
    unsigned char *rules_buf   = NULL;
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
    if (!dict_buf || !homo_buf || !rules_buf) {
        free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
        return 1;
    }

    unsigned char *ldic_buf    = NULL;
    unsigned char *en_homo_buf = NULL;
    unsigned char *en_rule_buf = NULL;
    unsigned char *pos_buf     = NULL;
    unsigned char *ez_buf      = NULL;

    if (ldic_arg && *ldic_arg) {
        ldic_buf = load_file(use_ldic, &ldic_sz);
        if (!ldic_buf) {
            free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
            return 1;
        }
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
        if (!en_homo_buf) {
            free(ldic_buf); free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
            return 1;
        }
    } else {
        FILE *probe = fopen(use_en_homo, "rb");
        if (probe) { fclose(probe); en_homo_buf = load_file(use_en_homo, &en_homo_sz); }
    }
    if (en_rule_arg && *en_rule_arg) {
        en_rule_buf = load_file(use_en_rule, &en_rule_sz);
        if (!en_rule_buf) {
            free(en_homo_buf); free(ldic_buf); free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
            return 1;
        }
    } else {
        FILE *probe = fopen(use_en_rule, "rb");
        if (probe) { fclose(probe); en_rule_buf = load_file(use_en_rule, &en_rule_sz); }
    }
    if (pos_arg && *pos_arg) {
        pos_buf = load_file(use_pos, &pos_sz);
        if (!pos_buf) {
            free(en_rule_buf); free(en_homo_buf); free(ldic_buf); free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
            return 1;
        }
    } else {
        FILE *probe = fopen(use_pos, "rb");
        if (probe) { fclose(probe); pos_buf = load_file(use_pos, &pos_sz); }
    }
    if (ez_arg && *ez_arg) {
        ez_buf = load_file(use_ez, &ez_sz);
        if (!ez_buf) {
            free(pos_buf); free(en_rule_buf); free(en_homo_buf); free(ldic_buf); free(dict_buf); free(homo_buf); free(rules_buf); free(stdin_text);
            return 1;
        }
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
        free(ez_buf); free(pos_buf); free(en_rule_buf); free(en_homo_buf); free(rules_buf); free(homo_buf); free(ldic_buf); free(dict_buf); free(stdin_text);
        return 1;
    }
    if (pos_buf && fa_g2p_init_pos(&g2p, pos_buf, pos_sz) != 0) {
        fprintf(stderr, "error: fa_g2p_init_pos failed\n");
        free(ez_buf); free(pos_buf); free(en_rule_buf); free(en_homo_buf); free(rules_buf); free(homo_buf); free(ldic_buf); free(dict_buf); free(stdin_text);
        return 1;
    }
    if (ez_buf && fa_g2p_init_ezafe(&g2p, ez_buf, ez_sz) != 0) {
        fprintf(stderr, "error: fa_g2p_init_ezafe failed\n");
        free(ez_buf); free(pos_buf); free(en_rule_buf); free(en_homo_buf); free(rules_buf); free(homo_buf); free(ldic_buf); free(dict_buf); free(stdin_text);
        return 1;
    }
    if (ldic_buf || en_homo_buf || en_rule_buf) {
        int en_rc = fa_g2p_init_en(&g2p, ldic_buf, ldic_sz, en_homo_buf, en_homo_sz, en_rule_buf, en_rule_sz);
        if (en_rc != 0) {
            fprintf(stderr, "error: fa_g2p_init_en failed (code=%d)\n", en_rc);
            free(en_rule_buf); free(en_homo_buf); free(rules_buf); free(homo_buf); free(ldic_buf); free(dict_buf); free(stdin_text);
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

    if (pos_mode) {
        char *norm_p = fa_normalize_text_ex(text, &g2p.fa_dict, &g2p.latin_dict, &g2p.rules);
        const char *q = norm_p;
        char wbufs[256][64];
        const char *wptrs[256];
        uint8_t tags[256];
        size_t nw = 0;
        fprintf(stderr, "POS:");
        while (*q) {
            if (*q == ' ') { q++; continue; }
            unsigned cp = 0;
            const char *nx = utf8_next(q, &cp);
            if (fa_is_punct_cp(cp) || is_piper_punct((char)*q)) {
                if (nw > 0) {
                    fa_pos_tag_clause(g2p.pos.loaded ? &g2p.pos : NULL, &g2p.fa_dict, wptrs, nw, tags);
                    for (size_t k = 0; k < nw; k++) fprintf(stderr, " %s/%s", wbufs[k], fa_pos_tag_name(tags[k]));
                    nw = 0;
                }
                fprintf(stderr, " %.*s/PUNCT", (int)(nx - q), q);
                q = nx;
                continue;
            }
            if (cp == 0xE006u || cp == 0xE001u) {
                if (nw < 256) {
                    strcpy(wbufs[nw], "\xD9\x88");
                    wptrs[nw] = wbufs[nw];
                    nw++;
                }
                q = nx;
                continue;
            }
            const char *we = NULL;
            if (fa_read_clean_token(q, wbufs[nw], sizeof(wbufs[0]), &we, NULL, NULL) && nw < 256) {
                wptrs[nw] = wbufs[nw];
                nw++;
                q = we;
            } else {
                q = nx;
            }
        }
        if (nw > 0) {
            fa_pos_tag_clause(g2p.pos.loaded ? &g2p.pos : NULL, &g2p.fa_dict, wptrs, nw, tags);
            for (size_t k = 0; k < nw; k++) fprintf(stderr, " %s/%s", wbufs[k], fa_pos_tag_name(tags[k]));
        }
        fprintf(stderr, "\n");
        free(norm_p);
    }

    FILE *out_fp = stdout;
    if (strcmp(out_path, "-") != 0) {
        out_fp = fopen(out_path, "wb");
        if (!out_fp) {
            fprintf(stderr, "error: cannot open output '%s'\n", out_path);
            free(en_rule_buf); free(en_homo_buf); free(rules_buf); free(homo_buf); free(ldic_buf); free(dict_buf); free(stdin_text);
            return 1;
        }
    }

    if (stream_mode) {
        fa_g2p_stream(&g2p, text, fa2ipa_stream_cb, out_fp);
        fprintf(out_fp, "\n");
    } else {
        char *ipa = fa_g2p_text_to_ipa(&g2p, text);
        fprintf(out_fp, "%s\n", ipa);
        free(ipa);
    }
    if (out_fp != stdout) fclose(out_fp);

    free(pos_buf);
    free(ez_buf);
    free(en_rule_buf);
    free(en_homo_buf);
    free(rules_buf);
    free(homo_buf);
    free(ldic_buf);
    free(dict_buf);
    free(stdin_text);
    return 0;
}
