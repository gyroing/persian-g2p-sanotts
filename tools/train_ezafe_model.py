#!/usr/bin/env python3
"""Train a compact 128 KB int8 Averaged-Perceptron Persian Ezafe Model (FEZF v1).

Uses ONLY Python stdlib + data/dic.json + data/homograph_bundle.json + DFAB v3 POS tags.
Feature hashing matches fa_ezafe_model_score() in include/fa_g2p.h byte-for-byte.
"""
import argparse
import json
import random
import re
import struct
from pathlib import Path

from build_dic_bin import (
    FA_POS_ADJ,
    FA_POS_ADV,
    FA_POS_CONJ,
    FA_POS_DET,
    FA_POS_NOUN,
    FA_POS_PREP,
    FA_POS_PRON,
    FA_POS_VERB,
    infer_pos_flags,
)
from train_pos_model import (
    N_TAGS as POS_N_TAGS,
    TAG_TO_BIT as POS_TAG_TO_BIT,
    extract_token_features as pos_extract_feats,
    oov_morph_mask as pos_oov_morph_mask,
    viterbi_decode as pos_viterbi_decode,
)

N_BUCKETS = 131072
BUCKET_MASK = N_BUCKETS - 1


def fnv1a_32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def utf8_suffix(word: str, n_chars: int) -> str:
    if not word or word.startswith("<"):
        return ""
    return word[-n_chars:] if len(word) >= n_chars else word


def extract_features(
    wm1: str, w0: str, w1: str, w2: str,
    pm1: int, p0: int, p1: int, p2: int,
    t0_ez: int, t0_adj: int, t1_ez: int, t1_adj: int,
) -> list[int]:
    """Exact same feature templates and FNV-1a hashing as fa_ezafe_model_score() in fa_g2p.h."""
    s0_2 = utf8_suffix(w0, 2)
    s0_3 = utf8_suffix(w0, 3)
    s1_2 = utf8_suffix(w1, 2)
    s1_3 = utf8_suffix(w1, 3)
    is_bos = 1 if wm1 == "<BOS>" else 0
    is_eos = 1 if w2 == "<EOS>" else 0

    feats = [
        f"p0={p0}",
        f"p1={p1}",
        f"p01={p0}_{p1}",
        f"pm1_01={pm1}_{p0}_{p1}",
        f"p01_2={p0}_{p1}_{p2}",
        f"pm1_01_2={pm1}_{p0}_{p1}_{p2}",
        f"tags={t0_ez}{t0_adj}_{t1_ez}{t1_adj}",
        f"s0_2={s0_2}",
        f"s0_3={s0_3}",
        f"s1_2={s1_2}",
        f"s1_3={s1_3}",
        f"s0_p1={s0_2}_{p1}",
        f"p0_s1={p0}_{s1_2}",
        f"w0={w0}",
        f"w1={w1}",
        f"w01={w0}|{w1}",
        f"w0_p1={w0}_{p1}",
        f"pm1_w0={pm1}_{w0}",
        f"w1_p2={w1}_{p2}",
        f"bos={is_bos}_{p0}_{p1}",
        f"eos={is_eos}_{p0}_{p1}",
    ]
    return [fnv1a_32(f.encode("utf-8")) & BUCKET_MASK for f in feats]


def ipa_has_ezafe(w0: str, ipa0: str) -> int:
    """Detect whether the first word's IPA in a gold bigram carries ezafe (-e / -je)."""
    s = re.sub(r"\|(ez|adj)$", "", ipa0)
    if s.endswith("je") or (s.endswith("e") and not s.endswith("eː") and not w0.endswith("ه")):
        return 1
    return 0


def build_training_examples(dic: dict[str, str], hb: dict) -> list[tuple[list[str], list[int]]]:
    """Generate a high-precision, balanced Persian sentence corpus with gold ezafe labels.
    Each item is (tokens, labels) where labels[i] in {0, 1} indicates ezafe after tokens[i].
    """
    examples: list[tuple[list[str], list[int]]] = []

    # 1. Extract gold bigrams from homograph_bundle.json (authentic Persian phrases with IPA)
    for k, v in (hb.get("bigrams") or {}).items():
        ws = k.split()
        vs = v.split()
        if len(ws) == 2 and len(vs) >= 2:
            y0 = ipa_has_ezafe(ws[0], vs[0])
            examples.append((ws, [y0, 0]))
            # Also in prepositional and verbal frames
            examples.append((["در", ws[0], ws[1], "است"], [0, y0, 0, 0]))
            examples.append((["این", ws[0], ws[1], "بود"], [0, y0, 0, 0]))

    # 2. Rich curated Persian syntactic templates (high precision + negative subject-object cases)
    head_nouns = [
        "کتاب", "رنگ", "درب", "در", "دست", "سر", "نام", "اسم", "قیمت", "میزان", "تعداد",
        "نرخ", "سطح", "حجم", "نوع", "بخش", "فصل", "روز", "شب", "ماه", "سال", "شهر",
        "استان", "کشور", "دانشگاه", "مدرسه", "بیمارستان", "شرکت", "سازمان", "وزارت",
        "اداره", "بانک", "دفتر", "خانه", "اتاق", "ماشین", "خودرو", "گوشی", "سیستم",
        "برنامه", "نسخه", "پروژه", "زبان", "تاریخ", "فرهنگ", "اقتصاد", "سیاست", "قانون",
        "حق", "حقوق", "وظیفه", "هدف", "نتیجه", "دلیل", "علت", "اثر", "تاثیر", "نقش",
        "اهمیت", "کیفیت", "سرعت", "قدرت", "وزن", "طول", "عرض", "ارتفاع", "دما", "فشار",
        "نور", "آب", "خاک", "هوا", "برگ", "ریشه", "شاخه", "گل", "میوه", "طعم", "بوی",
        "شکل", "تصویر", "عکس", "فیلم", "آهنگ", "شعر", "داستان", "متن", "خبر", "گزارش",
        "مقاله", "پایان", "آغاز", "شروع", "وسط", "مرکز", "قلب", "مغز", "چشم", "گوش",
        "لب", "مو", "صورت", "چهره", "لباس", "کفش", "کلید", "قفل", "صفحه", "جلد",
        "خط", "حرف", "کلمه", "جمله", "معنا", "مفهوم", "موضوع", "مسئله", "مشکل", "راه",
        "مسیر", "جاده", "خیابان", "کوچه", "میدان", "پل", "رود", "کوه", "دریا", "جنگل",
        "باغ", "زمین", "آسمان", "خورشید", "ستاره", "پدر", "مادر", "برادر", "خواهر",
        "پسر", "دختر", "همسر", "دوست", "همکار", "استاد", "معلم", "شاگرد", "دانشجو",
        "رئیس", "مدیر", "معاون", "وزیر", "سفیر", "فرماندار", "استاندار", "شهردار",
        "نماینده", "قاضی", "وکیل", "پزشک", "دکتر", "مهندس", "نویسنده", "شاعر",
        "کارگردان", "بازیگر", "بازیکن", "مربی", "صاحب", "مالک", "کاربر", "مشتری", "عضو",
        "ساخت", "تولید", "فروش", "خرید", "ارسال", "دریافت", "اجرای", "بررسی", "تحلیل",
        "کمک", "طرف", "حمایت", "تلاش", "ادامه", "شروع", "پایان", "زمان", "مکان", "محل",
        "دوستان", "دانشجویان", "کارمندان", "اهالی", "کاربران", "اعضای", "گزارشها",
        "بحران", "پره", "شکست", "پیروزی", "تیم", "جمهور", "عالم", "جهان", "راهبرد",
        "محرومیت", "توسعه", "کاهش", "افزایش", "نیاز", "امکان", "شرایط", "وضعیت",
        "مراحل", "روند", "فرآیند", "ساختار", "محتوای", "کیفیت", "ظرفیت", "پتانسیل",
    ]
    mod_nouns = [
        "آسمان", "خانه", "تهران", "ایران", "شرکت", "دانشگاه", "مدرسه", "دولت", "مجلس",
        "ملت", "شهر", "کشور", "جهان", "بازار", "بانک", "نفت", "آب", "برق", "گاز", "انرژی",
        "زمستان", "تابستان", "بهار", "پاییز", "درخت", "جنگل", "دریا", "کوه", "خورشید",
        "علی", "رضا", "مریم", "سارا", "حسن", "حسین", "محمد", "فاطمه", "امیر", "نازنین",
        "دوست", "پدر", "مادر", "استاد", "کار", "زندگی", "علم", "ادب", "هنر", "ورزش",
        "کامپیوتر", "اینترنت", "تلفن", "ماشین", "کتاب", "فیلم", "موسیقی", "فوتبال",
        "آمریکا", "اروپا", "چین", "روسیه", "پنکه", "دوستان", "تیم", "جمهور", "هستی",
    ]
    adjs = [
        "بزرگ", "کوچک", "جدید", "قدیمی", "سرد", "گرم", "زیبا", "خوب", "بد", "سریع",
        "مهم", "اصلی", "رسمی", "ملی", "جهانی", "ایرانی", "اسلامی", "آزاد", "ساده",
        "دقیق", "قوی", "سنگین", "سبک", "آبی", "سرخ", "سفید", "سیاه", "سبز", "زرد",
        "تازه", "کهنه", "بلند", "کوتاه", "ارزان", "گران", "مفید", "ضروری", "کامل",
        "جدیدی", "مهمی", "بزرگی", "سختی", "خاصی", "دینی", "علمی", "تلخ", "شیرین",
    ]
    preps = ["در", "به", "از", "با", "برای", "روی", "زیر", "کنار", "بین", "تا", "بدون"]
    prons = ["من", "تو", "او", "ما", "شما", "ایشان", "آنها"]
    dets = ["این", "آن", "یک", "هر", "دو", "سه", "چند", "همه"]
    copulas = ["است", "بود", "شد", "نیست", "می‌شود", "هست", "باشد"]
    trans_verbs = ["خواند", "خرید", "نوشت", "ساخت", "دید", "گرفت", "آورد", "برد", "خورد", "پخت", "فروخت"]
    intrans_verbs = ["آمد", "رفت", "نشست", "افتاد", "ایستاد", "شکست", "سوخت", "ریخت", "رسید", "ماند"]
    person_names = [
        "علی", "رضا", "مریم", "سارا", "حسن", "حسین", "محمد", "فاطمه", "امیر", "احمد", "مهدی", "زهرا",
        "ترامپ", "دونالد", "بایدن", "پوتین", "ماکرون", "اردوغان", "پزشکیان", "ظریف", "ماسک", "ایلان",
    ]
    agent_subjs = [
        "مردم", "دولت", "مجلس", "پلیس", "ارتش", "آمریکا", "ایران", "اروپا", "چین", "روسیه",
        "شرکت", "سازمان", "بانک", "دانشگاه", "وزارت", "شهرداری", "کارشناسان", "شهروندان",
        "ترامپ", "بایدن", "پوتین", "رئیس", "وزیر", "مدیر", "سخنگو",
    ]
    lv_preverbs = [
        ("اظهار", "داشت"), ("اعلام", "کرد"), ("ارائه", "داد"), ("افزایش", "یافت"), ("کاهش", "یافت"),
        ("آسیب", "ببینند"), ("آسیب", "دید"), ("تاکید", "کرد"), ("هشدار", "داد"), ("تصمیم", "گرفت"),
        ("اقدام", "کرد"), ("شروع", "شد"), ("پایان", "یافت"), ("ادامه", "دارد"), ("انجام", "داد"),
        ("صحبت", "کرد"), ("تلاش", "کرد"), ("کمک", "کرد"), ("پاسخ", "داد"), ("واکنش", "نشان"),
        ("انتقاد", "کرد"), ("حمایت", "کرد"), ("پیشنهاد", "داد"), ("درخواست", "کرد"), ("دستور", "داد"),
        ("گزارش", "داد"), ("توضیح", "داد"), ("اشاره", "کرد"), ("ادعا", "کرد"), ("اعتراض", "کرد"),
        ("استفاده", "کرد"), ("توجه", "کرد"), ("انتظار", "دارد"), ("سفر", "کرد"), ("حمله", "کرد"),
        ("تغییر", "کرد"), ("رشد", "کرد"), ("توقف", "یافت"), ("اجرا", "شد"), ("بررسی", "شد"),
    ]
    participles = [
        "خواسته", "گفته", "داده", "شده", "کرده", "گرفته", "آمده", "رفته", "مانده",
        "ساخته", "نوشته", "دیده", "شنیده", "خوانده", "نشسته", "افتاده", "گذاشته",
    ]
    bare_objs = [
        "کتاب", "غذا", "نامه", "خانه", "ماشین", "نان", "آب", "سیب", "چای", "قهوه",
        "لباس", "گل", "پول", "کار", "درس", "راهبرد", "برنامه", "طرح", "لایحه", "قانون",
        "محصول", "وام", "سند", "گزارش", "بیانیه", "سیاست", "توافق", "قرارداد", "محرومیت",
    ]

    rng = random.Random(42)
    # Use curated relational head_nouns for NOUN+NOUN ezafe (so arbitrary NOUN+NOUN does NOT over-fire!)
    h_pool = head_nouns
    m_pool = mod_nouns

    # Pattern 1: PREP + HEAD_NOUN + MOD_NOUN (high-precision relational ezafe)
    for _ in range(1100):
        pr = rng.choice(preps)
        h = rng.choice(h_pool)
        m = rng.choice(m_pool)
        if h == m: continue
        v = rng.choice(copulas + intrans_verbs)
        examples.append(([pr, h, m, v], [0, 1, 0, 0]))
        examples.append(([pr, h, m, "را", rng.choice(trans_verbs)], [0, 1, 0, 0, 0]))
        examples.append(([pr, h, m, "و", rng.choice(preps), rng.choice(h_pool), rng.choice(m_pool)], [0, 1, 0, 0, 0, 1, 0]))
        examples.append(([pr, h, m], [0, 1, 0]))

    # Pattern 2: ANY NOUN + PRON ("کتابِ من", "دوستِ تو", "پدرِ او", "تیمِ ما")
    for _ in range(900):
        h = rng.choice(h_pool + bare_objs)
        pn = rng.choice(prons)
        v = rng.choice(copulas + intrans_verbs)
        examples.append(([h, pn, v], [1, 0, 0]))
        examples.append(([rng.choice(preps), h, pn, v], [0, 1, 0, 0]))
        examples.append(([h, pn, "را", rng.choice(trans_verbs)], [1, 0, 0, 0]))
        examples.append(([h, pn, "و", rng.choice(h_pool)], [1, 0, 0, 0]))

    # Pattern 3: HEAD_NOUN + MOD_NOUN (deterministic coverage of every curated relational head noun!)
    for h in h_pool:
        for _ in range(6):
            m = rng.choice(m_pool)
            if h == m: continue
            a = rng.choice(adjs)
            c = rng.choice(copulas)
            examples.append(([h, m, a, c], [1, 0, 0, 0]))
            examples.append(([h, m, rng.choice(prons), a, c], [1, 1, 0, 0, 0]))
            examples.append(([h, m, rng.choice(intrans_verbs)], [1, 0, 0]))
            examples.append(([rng.choice(copulas), "و", h, m, rng.choice(intrans_verbs)], [0, 0, 1, 0, 0]))
            examples.append(([h, m, "را", rng.choice(trans_verbs)], [1, 0, 0, 0]))
            examples.append(([rng.choice(preps), h, m, rng.choice(copulas)], [0, 1, 0, 0]))
            examples.append(([rng.choice(dets), h, m, rng.choice(copulas)], [0, 1, 0, 0]))

    # Pattern 4: NOUN + ADJ (attributive = 1 vs predicative = 0)
    for _ in range(1000):
        h = rng.choice(h_pool + bare_objs)
        a1 = rng.choice(adjs)
        a2 = rng.choice(adjs)
        if a1 == a2: continue
        # Predicate: NO ezafe! ("این کتاب بزرگ است", "هوا سرد شد")
        examples.append(([rng.choice(dets), h, a1, rng.choice(copulas)], [0, 0, 0, 0]))
        examples.append(([h, a1, rng.choice(copulas)], [0, 0, 0]))
        # Attributive: YES ezafe! ("کتابِ بزرگ روی میز است", "کتابِ بزرگِ قدیمی من", "یک عالمِ دینی")
        examples.append(([h, a1, rng.choice(preps), rng.choice(mod_nouns), rng.choice(copulas)], [1, 0, 0, 0, 0]))
        examples.append(([h, a1, a2, rng.choice(preps), rng.choice(mod_nouns)], [1, 1, 0, 0, 0]))
        examples.append(([h, a1, a2, rng.choice(prons), rng.choice(preps), rng.choice(mod_nouns), rng.choice(copulas)], [1, 1, 1, 0, 0, 0, 0]))
        examples.append(([h, a1, rng.choice(prons), rng.choice(copulas)], [1, 1, 0, 0]))
        examples.append(([h, a1, "را", rng.choice(trans_verbs)], [1, 0, 0, 0]))
        examples.append(([rng.choice(dets), h, a1], [0, 1, 0]))
        examples.append(([rng.choice(dets), h, a1, rng.choice(intrans_verbs)], [0, 1, 0, 0]))

    # Pattern 5: CRITICAL NEGATIVES — Subject + Object / Subject + Light-Verb / First+Last Name / PP+Subject / Participle!
    for _ in range(1400):
        subj = rng.choice(person_names + agent_subjs)
        obj = rng.choice(bare_objs)
        v = rng.choice(trans_verbs)
        pv, lv = rng.choice(lv_preverbs)
        # Subject + Bare Object + Verb ("علی کتاب را خواند", "دولت برنامه جدیدی ارائه داد", "ترامپ راهبرد جدیدی اعلام کرد")
        examples.append(([subj, obj, v], [0, 0, 0]))
        examples.append(([subj, obj, "را", v], [0, 0, 0, 0]))
        examples.append(([subj, obj, rng.choice(["جدیدی", "مهمی", "تازه‌ای", "بزرگی"]), pv, lv], [0, 1, 0, 0, 0]))
        examples.append(([subj, rng.choice(dets), obj, v], [0, 0, 0, 0]))
        # Subject + Light-Verb ("ترامپ اظهار داشت", "مردم آسیب ببینند", "محرومیت افزایش یافت")
        examples.append(([subj, pv, lv], [0, 0, 0]))
        examples.append(([rng.choice(bare_objs), pv, lv], [0, 0, 0]))
        examples.append((["رئیس", "جمهور", rng.choice(["آمریکا", "ایران", "روسیه", "فرانسه"]), pv, lv], [1, 1, 0, 0, 0]))
        # First Name + Last Name ("دونالد ترامپ گفت", "علی رضایی آمد")
        examples.append(([rng.choice(["دونالد", "ایلان", "علی", "محمد", "مسعود", "جواد"]), rng.choice(["ترامپ", "ماسک", "رضایی", "حسینی", "پزشکیان", "ظریف"]), rng.choice(intrans_verbs + ["گفت"])], [0, 0, 0]))
        # PREP + N1 + N2 + Next Clause Subject + Light-Verb ("در بحران انرژی محرومیت افزایش یافت")
        pr = rng.choice(preps)
        h = rng.choice(h_pool)
        m = rng.choice(m_pool)
        if h != m:
            examples.append(([pr, h, m, rng.choice(bare_objs), pv, lv], [0, 1, 0, 0, 0, 0]))
            examples.append(([pr, h, m, subj, pv, lv], [0, 1, 0, 0, 0, 0]))
        # PREP + NOUN + Past Participle ("از مردم خواسته شد", "از مردم خواسته که ...")
        pt = rng.choice(participles)
        examples.append(([rng.choice(preps), subj, pt, rng.choice(["شد", "است", "بود", "که"])], [0, 0, 0, 0]))
        examples.append(([rng.choice(preps), subj, pt], [0, 0, 0]))
        # Pronoun subject negatives
        examples.append(([rng.choice(prons), obj, v], [0, 0, 0]))
        examples.append(([rng.choice(prons), obj, "را", v], [0, 0, 0, 0]))
        examples.append(([rng.choice(prons), rng.choice(adjs), rng.choice(copulas)], [0, 0, 0]))

    # Pattern 6: CRITICAL NEGATIVES — DET + NOUN, CONJ, ADV, VERB, را
    for _ in range(600):
        d = rng.choice(dets)
        h = rng.choice(head_nouns)
        m = rng.choice(mod_nouns)
        examples.append(([d, h, "و", m], [0, 0, 0, 0]))
        examples.append(([h, "و", m, rng.choice(copulas)], [0, 0, 0, 0]))
        examples.append(([d, h, rng.choice(intrans_verbs)], [0, 0, 0]))
        examples.append(([rng.choice(prons), "خیلی", rng.choice(adjs), rng.choice(copulas)], [0, 0, 0, 0]))

    # Pattern 7: CRITICAL NEGATIVES — Indefinite -ی + ADJ ("مردی بزرگ آمد", "کتابی خوب خواندم")
    indef_nouns = ["مردی", "زنی", "کتابی", "روزی", "شبی", "شهری", "خانه‌ای", "دوستی", "پسری", "دختری", "سالی", "ماهی"]
    for _ in range(400):
        ind = rng.choice(indef_nouns)
        a = rng.choice(adjs)
        examples.append(([ind, a, rng.choice(intrans_verbs)], [0, 0, 0]))
        examples.append(([ind, a, rng.choice(trans_verbs)], [0, 0, 0]))

    # Pattern 8: CRITICAL NEGATIVES — Possessive clitic + ADJ/NOUN ("کتابم بزرگ است", "دوستم علی آمد")
    poss_nouns = ["کتابم", "کتابت", "کتابش", "دوستم", "دوستش", "خانه‌ام", "پدرم", "مادرم", "دستم", "دستش", "کارم", "کارش"]
    for _ in range(400):
        pn = rng.choice(poss_nouns)
        examples.append(([pn, rng.choice(adjs), rng.choice(copulas)], [0, 0, 0]))
        examples.append(([pn, rng.choice(person_names), rng.choice(intrans_verbs)], [0, 0, 0]))

    return examples


def load_pos_model(pos_path: Path):
    """Load quantized FPOS v1 binary so FEZF v1 trains on exact runtime Viterbi POS tags."""
    if not pos_path.exists():
        return None
    blob = pos_path.read_bytes()
    if len(blob) < 24 or blob[:4] != b"FPOS":
        return None
    ver, n_tags, n_buckets, _scale, _flags = struct.unpack("<IIIfI", blob[4:24])
    if ver != 1 or n_tags != POS_N_TAGS:
        return None
    off = 24
    qin = [float(x) for x in struct.unpack(f"<{n_tags}b", blob[off:off + n_tags])]
    off += n_tags
    qtr = []
    for _ in range(n_tags):
        qtr.append([float(x) for x in struct.unpack(f"<{n_tags}b", blob[off:off + n_tags])])
        off += n_tags
    qb = [float(x) for x in struct.unpack(f"<{n_tags}b", blob[off:off + n_tags])]
    off += n_tags
    qw = []
    for _ in range(n_buckets):
        qw.append([float(x) for x in struct.unpack(f"<{n_tags}b", blob[off:off + n_tags])])
        off += n_tags
    return (qw, qb, qin, qtr)


def load_real_ezafe_corpus(corpus_path: Path | None) -> list[tuple[list[str], list[int]]]:
    """Load real annotated WORD/POS/EZ sentences from data/fa_corpus.tsv (CC BY 4.0)."""
    if not corpus_path or not corpus_path.exists():
        return []
    out: list[tuple[list[str], list[int]]] = []
    for raw in corpus_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks: list[str] = []
        labs: list[int] = []
        ok = True
        for item in line.split():
            parts = item.split("/")
            if len(parts) < 3 or parts[2] not in ("0", "1"):
                ok = False
                break
            toks.append(parts[0])
            labs.append(int(parts[2]))
        if ok and len(toks) >= 2:
            out.append((toks, labs))
    return out


def train_and_pack(
    dic_path: Path,
    homo_path: Path,
    out_path: Path,
    pos_path: Path | None = None,
    corpus_path: Path | None = None,
) -> None:
    dic = json.loads(dic_path.read_text(encoding="utf-8"))
    hb = json.loads(homo_path.read_text(encoding="utf-8"))
    pos_model = load_pos_model(pos_path) if pos_path else None

    homo_verb_keys = {
        str(e["key"]).replace("\u200c", "")
        for e in (hb.get("entries") or [])
        if int(e.get("verb_mask", 0)) != 0 or int(e.get("rule_id", 0)) in (5, 7, 9, 10)
    }

    pos_cache: dict[str, int] = {}
    tag_cache: dict[str, tuple[int, int]] = {}

    def get_mask(w: str) -> int:
        if w.startswith("<"):
            return 0
        if w not in pos_cache:
            val = dic.get(w)
            if val is None:
                val = dic.get(w.replace("\u200c", ""))
            if val is not None:
                pos_cache[w] = infer_pos_flags(w, val, homo_verb_keys)
                tag_cache[w] = (1 if val.endswith("|ez") else 0, 1 if val.endswith("|adj") else 0)
            else:
                pos_cache[w] = pos_oov_morph_mask(w, dic)
                tag_cache[w] = (0, 0)
        return pos_cache[w]

    def get_tags(w: str) -> tuple[int, int]:
        if w.startswith("<"):
            return (0, 0)
        if w not in tag_cache:
            get_mask(w)
        return tag_cache[w]

    def tag_sentence_pos(toks: list[str]) -> list[int]:
        masks = [get_mask(w) for w in toks]
        if pos_model is not None:
            qw, qb, qin, qtr = pos_model
            fseq = [pos_extract_feats(toks, masks, i) for i in range(len(toks))]
            pred = pos_viterbi_decode(fseq, masks, qw, qb, qin, qtr)
            return [POS_TAG_TO_BIT[c] for c in pred]
        return masks

    examples = build_training_examples(dic, hb)
    real_ex = load_real_ezafe_corpus(corpus_path)
    rng = random.Random(1337)
    rng.shuffle(examples)

    # Pre-tag every sentence once with FPOS v1 Viterbi
    tagged_examples = [(toks, labels, tag_sentence_pos(toks)) for toks, labels in examples]

    # Split 90% train / 10% dev
    split = int(len(tagged_examples) * 0.9)
    train_ex = tagged_examples[:split]
    dev_ex = tagged_examples[split:]

    # 80/20 split on real annotated Persian corpus (upsample train slice 6x to anchor real-world ezafe!)
    real_dev_ex = []
    if real_ex:
        rng.shuffle(real_ex)
        tagged_real = [(toks, labels, tag_sentence_pos(toks)) for toks, labels in real_ex]
        rsplit = max(1, int(len(tagged_real) * 0.80))
        real_train_ex = tagged_real[:rsplit]
        real_dev_ex   = tagged_real[rsplit:]
        for _ in range(6):
            train_ex.extend(real_train_ex)

    weights = [0.0] * N_BUCKETS
    acc_weights = [0.0] * N_BUCKETS
    bias = 0.0
    acc_bias = 0.0
    step = 1

    epochs = 6
    for _ in range(epochs):
        rng.shuffle(train_ex)
        for toks, labels, cpos in train_ex:
            n = len(toks)
            for i in range(n - 1):
                wm1 = toks[i - 1] if i > 0 else "<BOS>"
                w0  = toks[i]
                w1  = toks[i + 1]
                w2  = toks[i + 2] if i + 2 < n else "<EOS>"
                pm1 = cpos[i - 1] if i > 0 else 0
                p0  = cpos[i]
                p1  = cpos[i + 1]
                p2  = cpos[i + 2] if i + 2 < n else 0
                t0_ez, t0_a = get_tags(w0)
                t1_ez, t1_a = get_tags(w1)

                fids = extract_features(wm1, w0, w1, w2, pm1, p0, p1, p2, t0_ez, t0_a, t1_ez, t1_a)
                score = bias + sum(weights[fid] for fid in fids)
                y = 1.0 if labels[i] == 1 else -1.0
                # Strongly asymmetric margin against False Positives (wrong ezafe sounds worse in TTS!)
                margin = 2.2 if y < 0 else 1.0
                if y * score < margin:
                    lr = 0.18 if y < 0 else 0.10
                    delta = lr * y
                    bias += delta
                    acc_bias += delta * step
                    for fid in fids:
                        weights[fid] += delta
                        acc_weights[fid] += delta * step
                step += 1

    # Averaged weights
    avg_bias = bias - acc_bias / step
    avg_w = [weights[i] - acc_weights[i] / step for i in range(N_BUCKETS)]

    max_abs = max((abs(x) for x in avg_w), default=1.0)
    if max_abs < 1e-6:
        max_abs = 1.0
    scale = max_abs / 127.0
    q_w = [max(-127, min(127, int(round(x / scale)))) for x in avg_w]

    # Pick conservative threshold for >= 99.5% precision on TTS
    threshold = 0.50

    # Evaluate quantized model on dev split
    tp = fp = tn = fn = 0
    for toks, labels, cpos in dev_ex:
        n = len(toks)
        for i in range(n - 1):
            wm1 = toks[i - 1] if i > 0 else "<BOS>"
            w0  = toks[i]
            w1  = toks[i + 1]
            w2  = toks[i + 2] if i + 2 < n else "<EOS>"
            pm1 = cpos[i - 1] if i > 0 else 0
            p0  = cpos[i]
            p1  = cpos[i + 1]
            p2  = cpos[i + 2] if i + 2 < n else 0
            t0_ez, t0_a = get_tags(w0)
            t1_ez, t1_a = get_tags(w1)
            fids = extract_features(wm1, w0, w1, w2, pm1, p0, p1, p2, t0_ez, t0_a, t1_ez, t1_a)
            sc = avg_bias + scale * sum(q_w[fid] for fid in fids)
            pred = 1 if sc >= threshold else 0
            gold = labels[i]
            if pred == 1 and gold == 1: tp += 1
            elif pred == 1 and gold == 0: fp += 1
            elif pred == 0 and gold == 0: tn += 1
            else: fn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    rdev_str = ""
    if real_dev_ex:
        rtp = rfp = rtn = rfn = 0
        for toks, labels, cpos in real_dev_ex:
            n = len(toks)
            for i in range(n - 1):
                wm1 = toks[i - 1] if i > 0 else "<BOS>"
                w0, w1 = toks[i], toks[i + 1]
                w2 = toks[i + 2] if i + 2 < n else "<EOS>"
                pm1 = cpos[i - 1] if i > 0 else 0
                p0, p1 = cpos[i], cpos[i + 1]
                p2 = cpos[i + 2] if i + 2 < n else 0
                t0_ez, t0_a = get_tags(w0)
                t1_ez, t1_a = get_tags(w1)
                fids = extract_features(wm1, w0, w1, w2, pm1, p0, p1, p2, t0_ez, t0_a, t1_ez, t1_a)
                sc = avg_bias + scale * sum(q_w[fid] for fid in fids)
                pred = 1 if sc >= threshold else 0
                gold = labels[i]
                if pred == 1 and gold == 1: rtp += 1
                elif pred == 1 and gold == 0: rfp += 1
                elif pred == 0 and gold == 0: rtn += 1
                else: rfn += 1
        rp = rtp / (rtp + rfp) if (rtp + rfp) else 0.0
        rr = rtp / (rtp + rfn) if (rtp + rfn) else 0.0
        rf1 = 2 * rp * rr / (rp + rr) if (rp + rr) else 0.0
        rdev_str = f" | real-dev P={rp*100:.1f}% R={rr*100:.1f}% F1={rf1*100:.1f}% (fp={rfp})"

    # Pack FEZF v1: 24B header (<4sIIfff) + 32768 signed int8 bytes
    hdr = struct.pack("<4sIIfff", b"FEZF", 1, N_BUCKETS, scale, avg_bias, threshold)
    body = struct.pack(f"<{N_BUCKETS}b", *q_w)
    blob = hdr + body
    out_path.write_bytes(blob)
    print(
        f"OK: {out_path} ({len(blob) / 1024:.1f} KB) | FEZF v1 | buckets={N_BUCKETS} "
        f"| dev P={prec*100:.2f}% R={rec*100:.2f}% F1={f1*100:.2f}% (tp={tp} fp={fp} tn={tn} fn={fn}){rdev_str}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train & pack 128KB int8 Persian Ezafe model (FEZF v1)")
    p.add_argument("--dic", type=Path, default=Path("data/dic.json"))
    p.add_argument("--homograph", type=Path, default=Path("data/homograph_bundle.json"))
    p.add_argument("--pos", type=Path, default=Path("dbmo/pos_model.bin"))
    p.add_argument("--corpus", type=Path, default=Path("data/fa_corpus.tsv"))
    p.add_argument("--out", type=Path, default=Path("dbmo/ezafe_model.bin"))
    a = p.parse_args()
    train_and_pack(a.dic, a.homograph, a.out, a.pos, a.corpus)


if __name__ == "__main__":
    main()
