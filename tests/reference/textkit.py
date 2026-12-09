"""Reference solution for the full textkit family."""
import re
import unicodedata
from collections import Counter

DEFAULT_STOPWORDS = {"the", "a", "an", "and", "of", "to", "in", "is"}
_STRIP = ".,!?;:"


def _tokens(text):
    return [t for t in (text or "").split() if any(c.isalnum() for c in t)]


def word_count(text):
    return len(_tokens(text))


def _words(text, stopwords=None, min_len=1):
    sw = DEFAULT_STOPWORDS if stopwords is None else stopwords
    out = []
    for t in (text or "").split():
        w = t.strip(_STRIP).lower()
        if w and w not in sw and len(w) >= min_len:
            out.append(w)
    return out


def top_words(text, n, stopwords=None, min_len=1):
    c = Counter(_words(text, stopwords, min_len))
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def slugify(title, max_len=50):
    if title is None:
        return ""
    t = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
    if len(s) <= max_len:
        return s
    cut = s[: max_len + 1]
    if cut.endswith("-") or len(s) == max_len:
        return cut.rstrip("-")
    return cut.rsplit("-", 1)[0] if "-" in cut else s[:max_len]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s]


def summarize(text, k):
    if not text:
        return ""
    sents = _sentences(text)
    freq = Counter(_words(text))
    scored = [(sum(freq[w] for w in _words(s)), i) for i, s in enumerate(sents)]
    top = sorted(sorted(scored, key=lambda x: (-x[0], x[1]))[:k], key=lambda x: x[1])
    return " ".join(sents[i] for _, i in top)


def readability(text):
    s = len(_sentences(text))
    w = word_count(text)
    return {"sentences": s, "words": w, "avg_words_per_sentence": round(w / s, 2) if s else 0}


class TextStats:
    def __init__(self, text):
        self.text = text

    def word_count(self):
        return word_count(self.text)

    def top_words(self, n, stopwords=None, min_len=1):
        return top_words(self.text, n, stopwords, min_len)

    def readability(self):
        return readability(self.text)
