"""Phase-2 candidate replacement for app/language_filter.is_english (evaluated here before
being moved into the app on the phase-2 branch).

Why: the current filter requires langid AND fastText to call the title English. langid is
near-random on short titles, so it rejects 60 of the playlist's 197 (English) songs
("Paradise", "Riptide", "Party Rock Anthem", "Mr. Brightside"...).

Rule (title = core title: featured artists and version qualifiers removed):
  1. Reject non-Latin script anywhere in title/artist (unchanged).
  2. Reject if fastText is >= STRONG_FOREIGN sure the title is one specific other language.
  3. Accept if every substantive title word is English (dictionary word with suffix/
     contraction handling, common lyric slang, or a common 2-letter English word).
  4. Otherwise accept if fastText's English probability is >= 0.5, or >= 0.25 with at
     least half the words English.
  (An artist-name language veto was tried and dropped: fastText calls "Akon" Tagalog
  (0.95), "Nico & Vinz" German (0.99) and "Dan + Shay" Indonesian (0.90), so it rejected
  many English songs while catching only a few foreign ones.)
"""

import re

from app import language_filter as lf

STRONG_FOREIGN = 0.9

# Words of <= 3 letters count as English only if listed here: the 1934 dictionary also holds
# "hoy" (a boat), "en" (a printing unit), "tot"... which made Spanish/Catalan titles pass.
EN_SHORT = set("""i a am an as at be by do go he if in is it me my no of oh ok on or so to up us we ya yo uh ah ay hi
the and you are for not but all can get got her him his how let man new now one our out own say see she too two way
who why yes yet boy day end far few fun guy hey hot ice job joy kid lie low mad men mom dad old pay put red run sad
sea sex sky sun top try war wet win won bad big cry die dog eye fly god gun hit lay lip lit lot mix pop raw rid row
set sit six ten tie toy use wow yay any ask bed buy car cut did fix god had has key kis lol may met mrs mr ms off
pre pro saw sip son spy tea tv usa way bye mmm ooh oww awe ego fan fat fit fox gym hug ill jam lab lap law leg lie
low lux net nod nut odd pal pan pen pet pie pig pin pit pot rap rat ray rip rob rod rub rum shy sin ski sob tab tag
tan tap tax tip ton tug van vow web wig wit yum zip zoo cool""".split())
SLANG = {"gonna", "wanna", "gotta", "ain't", "aint", "y'all", "yall", "ya", "yeah", "yea", "nah", "ooh", "oooh",
         "whoa", "woah", "lil", "luv", "thru", "tho", "cuz", "'cause", "cause", "imma", "finna", "dat", "dem",
         "boyz", "girlz", "gurls", "nite", "tonite", "outta", "kinda", "lemme", "gimme", "dunno", "betcha",
         "whatcha", "gotcha", "ima", "u", "ur", "r", "n",
         # modern / informal words missing from the 1934 dictionary
         "shit", "fuck", "fuckin", "fucking", "bitch", "bitches", "dope", "swag", "selfie", "okay", "yolo",
         "hiphop", "online", "internet", "email", "texting", "lit", "vibe", "vibes", "homie", "homies", "bae",
         "dancefloor", "tonight", "goodbye", "hello", "lovin", "nothin", "somethin", "everything", "everybody",
         "nobody", "somebody", "anymore"}
CONTRACTION = re.compile(r"(n't|'m|'s|'re|'ll|'ve|'d|in')$")
# Whole words including accented letters, so "Solidão" stays one word (a pure A-Z pattern
# split it into "Solid" + "o" and called it English).
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*'?")
EXTRA_SUFFIXES = [("iest", 4, "y"), ("est", 3, ""), ("ier", 3, "y"), ("er", 2, ""), ("ly", 2, "")]


def _dict_word(w: str) -> bool:
    if len(w) <= 3:
        return w in EN_SHORT
    if lf._is_english_word(w):
        return True
    for suffix, n, add in EXTRA_SUFFIXES:
        if w.endswith(suffix) and len(w) - n >= 3 and lf._is_english_word(w[:-n] + add):
            return True
    return False


def _word_is_english(w: str) -> bool:
    w = w.lower().replace("’", "'").strip("'")
    if not w:
        return True
    if not w.isascii():
        return False  # accented letters (í, ã, ñ, ç...) are rare in English titles
    if w in EN_SHORT or w in SLANG or _dict_word(w):
        return True
    base = CONTRACTION.sub("", w)
    if base != w and (base in EN_SHORT or base in SLANG or _dict_word(base) or _dict_word(base + "g")):
        return True  # "I'm", "don't", "runnin'" -> "runnin" + g
    return False


def _fasttext(text: str) -> dict:
    labels, probs = lf._fasttext_model.predict(text.replace("\n", " ").lower(), k=5)
    return {l.replace("__label__", ""): float(p) for l, p in zip(labels, probs)}


def is_english(title: str, artist: str) -> bool:
    if lf._NON_LATIN_PATTERN.search(f"{title} {artist}"):
        return False
    core = lf._title_core(title)
    if lf._alpha_char_count(core) < 2:
        return False
    p = _fasttext(core)
    p_en = p.get("en", 0.0)
    p_other = max([v for k, v in p.items() if k != "en"], default=0.0)
    if p_other >= STRONG_FOREIGN:
        return False
    words = [w for w in WORD.findall(core) if w.strip("'")]
    frac = sum(_word_is_english(w) for w in words) / len(words) if words else 0.0
    if frac >= 0.999:
        return True
    if p_en >= 0.5:
        return True
    if frac >= 0.5 and p_en >= 0.25:
        return True
    return False
