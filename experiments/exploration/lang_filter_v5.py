"""Phase-2 replacement candidate for app/language_filter.is_english: a word-frequency
language model instead of short-text language-ID classifiers.

Why: the current filter (langid AND fastText must call the title English) rejects 60 of
the playlist's 197 English songs, because both classifiers are close to random on short
titles. Hand-written word lists (lang_filter_v3.py) traded one set of errors for another.

How: wordfreq has real usage frequencies for English and dozens of other languages,
including modern slang ("bop", "boo", "shit") that a 1934 dictionary lacks. For the core
title (featured artists and version qualifiers removed), each word's Zipf frequency is
summed per language; the title is English when English scores at least as high as every
other Latin-script language (e.g. "18 Libras": 'libras' is Spanish 4.2 vs English 1.7).
Titles whose words are unknown in every language (names, coinages) fall back to fastText.
Non-Latin script is rejected outright, as before.
"""

import wordfreq

from app import language_filter as lf

OTHER_LANGS = ["es", "pt", "it", "fr", "de", "nl", "sv", "nb", "da", "fi", "pl", "cs", "ro", "tr", "id", "ms",
               "fil", "hu", "ca", "hr", "lt"]
UNKNOWN_ZIPF = 1.0  # below this a word is treated as unknown in that language


def _tokens(core: str) -> list[str]:
    return [t for t in wordfreq.tokenize(core, "en") if not t.isdigit()]


def scores(core: str) -> tuple[float, dict]:
    toks = _tokens(core)
    def s(lang):
        return sum(z if (z := wordfreq.zipf_frequency(t, lang)) >= UNKNOWN_ZIPF else 0.0 for t in toks)
    return s("en"), {l: s(l) for l in OTHER_LANGS}


def is_english(title: str, artist: str, margin: float = 0.0) -> bool:
    if lf._NON_LATIN_PATTERN.search(f"{title} {artist}"):
        return False
    core = lf._title_core(title)
    if not _tokens(core):
        return False
    en, others = scores(core)
    best_other = max(others.values())
    if en == 0 and best_other == 0:  # every word unknown everywhere: names, coinages
        labels, probs = lf._fasttext_model.predict(core.lower().replace("\n", " "), k=1)
        return labels[0] == "__label__en" and probs[0] >= 0.5
    return en - best_other >= margin


CLEAR_FOREIGN = 1.5   # another language's word-frequency score exceeds English by >= this -> reject
CLOSE_CALL_FT = 0.4   # in the close zone, fastText's English probability needed to accept
COMMON_EN = 3.0       # Zipf frequency above which a word counts as common English


def is_english_v6(title: str, artist: str) -> bool:
    """v5 plus a fastText tie-break for close calls. International cognates ("Titanium",
    "Domino", "Pompeii", "SOS") score about as high in Spanish/Italian as in English, so a
    strict 'English must win' rule rejected them; a clearly foreign title ("Hoy", "Amigo
    Vulnerable", "Sem Radar") still loses by well over CLEAR_FOREIGN."""
    if lf._NON_LATIN_PATTERN.search(f"{title} {artist}"):
        return False
    core = lf._title_core(title)
    if not _tokens(core):
        return False
    en, others = scores(core)
    best_other = max(others.values())
    labels, probs = lf._fasttext_model.predict(core.lower().replace("\n", " "), k=5)
    p_en = dict(zip(labels, probs)).get("__label__en", 0.0)
    if en == 0 and best_other == 0:
        return p_en >= 0.5
    gap = best_other - en
    if gap <= 0:
        return True
    if gap >= CLEAR_FOREIGN:
        return False
    # Close call: accept if fastText leans English, or every word is common in English
    # (Zipf >= COMMON_EN, i.e. roughly 1 per million words or more: "grenade", "solo", "kiss").
    common = all(wordfreq.zipf_frequency(t, "en") >= COMMON_EN for t in _tokens(core))
    return p_en >= CLOSE_CALL_FT or common
