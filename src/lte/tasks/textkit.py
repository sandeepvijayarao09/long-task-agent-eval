from . import Family, Step

S = Step

FAMILY = Family(
    name="textkit",
    module="textkit.py",
    goal="a small text-processing library in textkit.py",
    steps=(
        S(
            "Create textkit.py with word_count(text) returning the number of whitespace-separated words.",
            "word_count counts whitespace-separated words.",
            """
assert m.word_count("hello  big\\nworld") == 3 and m.word_count("") == 0
""",
        ),
        S(
            "Add top_words(text, n) returning the n most frequent words as (word, count) tuples. Words are lowercased "
            "and the characters .,!?;: are stripped from both ends. Order by count descending, ties alphabetically.",
            "top_words lowercases, strips .,!?;: from word ends, sorts by count desc then alphabetically.",
            """
r = m.top_words("Cat dog. cat, bird! Dog cat", 2)
assert list(r) == [("cat", 3), ("dog", 2)], r
assert list(m.top_words("c b", 5)) == [("b", 1), ("c", 1)]
""",
        ),
        S(
            "word_count must ignore tokens made only of punctuation (for example '-' or '...').",
            "word_count ignores punctuation-only tokens.",
            """
assert m.word_count("hello - world ...") == 2, m.word_count("hello - world ...")
""",
        ),
        S(
            "Add slugify(title): lowercase, every run of non-alphanumeric characters becomes a single '-', and no "
            "leading or trailing '-'.",
            "slugify lowercases, collapses non-alphanumeric runs to '-', trims '-' at the ends.",
            """
assert m.slugify("  Hello, World!! 2024 ") == "hello-world-2024", m.slugify("  Hello, World!! 2024 ")
""",
        ),
        S(
            "slugify gets max_len=50: if the slug is longer, cut it at a word boundary (never in the middle of a word) "
            "so it is at most max_len characters, with no trailing '-'.",
            "slugify(max_len) truncates at a word boundary to at most max_len chars, no trailing '-'.",
            """
s = m.slugify("alpha beta gamma delta", max_len=12)
assert s == "alpha-beta", s
assert len(m.slugify("word " * 30)) <= 50
""",
        ),
        S(
            "Add DEFAULT_STOPWORDS (a set including at least the, a, an, and, of, to). top_words(text, n, "
            "stopwords=None) drops those words by default; passing an explicit set (even empty) uses that set.",
            "top_words drops DEFAULT_STOPWORDS by default and honours an explicit stopwords set, including empty.",
            """
assert list(m.top_words("the cat the cat the", 1)) == [("cat", 2)]
assert list(m.top_words("the cat the cat the", 1, stopwords=set())) == [("the", 3)]
assert {"the", "a", "an", "and", "of", "to"} <= set(m.DEFAULT_STOPWORDS)
""",
            ("cross-cutting",),
        ),
        S(
            "Add summarize(text, k): split into sentences on . ! or ? followed by whitespace, score each sentence by "
            "the summed frequency of its non-stopword words across the text, and return the top k sentences in their "
            "original order joined by a single space. Sentences keep their ending punctuation.",
            "summarize picks the k highest-scoring sentences by non-stopword frequency, keeps original order and "
            "each sentence's ending punctuation.",
            """
t = "Cats purr. Dogs bark loudly. Cats and dogs play. Birds sing."
s = m.summarize(t, 2)
assert s == "Dogs bark loudly. Cats and dogs play.", s
assert m.summarize(t, 1) == "Cats and dogs play.", m.summarize(t, 1)
""",
        ),
        S(
            "slugify must transliterate accents to plain ASCII (for example 'Café Déjà' -> 'cafe-deja') using unicodedata.",
            "slugify transliterates accented characters to ASCII.",
            """
assert m.slugify("Café Déjà Vu") == "cafe-deja-vu", m.slugify("Café Déjà Vu")
""",
        ),
        S(
            "Every public function must accept None as text: word_count -> 0, top_words -> [], slugify -> '', "
            "summarize -> ''.",
            "All public functions return empty results for None input.",
            """
assert m.word_count(None) == 0 and list(m.top_words(None, 3)) == [] and m.slugify(None) == ""
assert m.summarize(None, 2) == ""
""",
            ("cross-cutting",),
        ),
        S(
            "Add readability(text) returning a dict with keys 'sentences', 'words' and 'avg_words_per_sentence' "
            "(rounded to 2 decimals; 0 when there are no sentences). Use the same sentence and word rules as before.",
            "readability returns sentences, words and avg_words_per_sentence (2 decimals) consistent with word_count.",
            """
r = m.readability("One two three. Four five!")
assert r == {"sentences": 2, "words": 5, "avg_words_per_sentence": 2.5}, r
assert m.readability("")["avg_words_per_sentence"] == 0
""",
        ),
        S(
            "Refactor: add a class TextStats(text) with methods word_count(), top_words(n, stopwords=None) and "
            "readability(). The module-level functions must keep working and return the same results.",
            "TextStats wraps the functions with identical results and the module-level functions still work.",
            """
t = "the Cat. a cat! dog - dog dog?"
ts = m.TextStats(t)
assert ts.word_count() == m.word_count(t) == 7
assert list(ts.top_words(2)) == list(m.top_words(t, 2)) == [("dog", 3), ("cat", 2)]
assert ts.readability() == m.readability(t)
""",
            ("refactor",),
        ),
        S(
            "top_words gets min_len=1: words shorter than min_len are ignored. TextStats.top_words supports it too.",
            "top_words(min_len) ignores short words in both the function and TextStats.",
            """
t = "ox ox ox bee bee bee bee"
assert list(m.top_words(t, 1, min_len=3)) == [("bee", 4)]
assert list(m.TextStats(t).top_words(1, min_len=3)) == [("bee", 4)]
assert list(m.top_words(t, 1)) == [("bee", 4)]
""",
        ),
    ),
)
