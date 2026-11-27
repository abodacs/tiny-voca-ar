"""Book text for long-form reading (docs/plan-book-reading.md): page text in, reading units out.

Pure functions only; reading PDFs and caching live in ``scripts/book_text.py``. Nothing here knows a particular
book: what differs between books (which pages to read, extra lines to drop) comes from the book's config.

Pipeline, per book:

1. ``repair_layer`` / ``layer_line``: a PDF text layer (PyMuPDF spans) -> text in logical order with each
   tashkeel mark on its letter. Only for books whose publisher wrote the marks into the layer.
2. ``repeated_lines`` + ``clean_page``: drop running headers, footers and watermarks (lines that come back at the
   top or bottom of many pages, fuzzily, since OCR spells them differently each time), page numbers and the
   book's own ``drop_lines``; move footnote bodies to notes and strip footnote references.
3. ``paragraphs``: join wrapped lines into paragraphs, across page breaks.
4. ``units``: paragraphs -> sentences (``book_sentences``), each with a stable id and a hash of its text.
5. ``vote_marks`` + ``mark_issues``: a second check of tashkeel. Each word's marks come from a majority of
   independent diacritizers (compared as phones), with rules for patterns no voter should produce; words with no
   majority are flagged, never guessed.
6. ``reading_text``: a unit as it is handed to the voice (a mid-sentence ellipsis read as a pause, not an end).
"""

import difflib
import hashlib
import re
import statistics
import unicodedata

MARKS = "ً-ْ"
MARK = re.compile(f"[{MARKS}]")
LETTER = re.compile("[ء-ي]")
BIDI = re.compile("[‎‏‪-‮⁦-⁩]")
END = ".:؛،!؟"
SENTENCE_END = re.compile(r"[.!؟?…:]['\"»”)]*$")
FOOTNOTE_REF = re.compile(r"\s*\(\s*(?:\*+|[0-9٠-٩]{1,3})\s*\)")
FOOTNOTE_BODY = re.compile(r"^\(\s*(?:\*+|[0-9٠-٩]{1,3})\s*\)\s*\S")
PAGE_NUMBER = re.compile(r"^[\s\-–—]*[0-9٠-٩]{1,4}[\s\-–—]*$")
TATWEEL = "ـ"


def counts(text):
    """Letters, tashkeel marks and marks per letter of ``text``."""
    letters = len(LETTER.findall(text))
    marks = len(MARK.findall(text))
    return {"letters": letters, "marks": marks, "marks_per_letter": round(marks / letters, 3) if letters else 0}


def layer_line(spans):
    """One PDF text line as PyMuPDF spans (dicts with ``text`` and ``bbox``) -> (text in logical order, flag).

    A line with a highlighted word comes as several spans in visual order (left to right), each span in logical
    order with the mark of its last letter wrapped to its start. Such a line is put back: spans right to left,
    each span's leading marks moved to its end (flag "reordered"). A line cut into one-glyph spans (zero-width
    mark spans) cannot be put back from the layer: it keeps the given order and is flagged "fragmented".
    """
    texts = [unicodedata.normalize("NFKC", span["text"]) for span in spans]
    if len(spans) < 2:
        return "".join(texts), None
    if any(span["bbox"][2] - span["bbox"][0] < 0.5 for span in spans):
        return "".join(texts), "fragmented"
    lefts = [span["bbox"][0] for span in spans]
    if lefts != sorted(lefts):
        return "".join(texts), None
    pieces = []
    for text in reversed(texts):
        text = text.strip()
        lead = re.match(f"^([{MARKS}]+)\\s*", text)
        if lead:
            text = text[lead.end():] + lead.group(1)
        pieces.append(text)
    return " ".join(pieces), "reordered"


def repair_layer(text):
    """Text-layer page (logical order) -> text with each mark on its letter.

    - a mark that follows a space belongs to the letter before the space (الْمُعَل ِّمَةُ -> الْمُعَلِّمَةُ);
    - marks and end punctuation at the start of a line belong to the end of that line, marks first (RTL wrap:
      ``:ِأَقْرَأُ ... كَالْمِثَال`` -> ``أَقْرَأُ ... كَالْمِثَالِ:``);
    - a lam-alef ligature that extracts as alef + hamza-alef + lam is put back (األولى -> الأولى); one that
      shifts a sukun onto the hamza is put back (الأَْدَوَاتُ -> الْأَدَوَاتُ); a lone letter split off after a word
      ending in لا joins that word (آلاَ فِ -> آلاَفِ);
    - guillemets written in visual order (»...«) are swapped back; no space before end punctuation.
    """
    text = BIDI.sub("", unicodedata.normalize("NFKC", text)).replace(" ", " ")
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        lead = re.match(f"^([{MARKS}{END}\\s]+)", line)
        if lead and line[lead.end():]:
            moved = lead.group(1)
            line = line[lead.end():].rstrip() + "".join(MARK.findall(moved)) + "".join(re.findall(f"[{END}]", moved))
        line = re.sub(f"ا([{MARKS}]*)([أإآ])([{MARKS}]*)ل", r"ال\1\2\3", line)
        line = re.sub(f" +([{MARKS}]+)", r"\1", line)
        line = re.sub("ل([أإآ])([ً-ِ]?)ْ", "لْ\\1\\2", line)
        line = re.sub(f"(\\Sلا[{MARKS}]*) ([ء-ي][{MARKS}]*)(?=[\\s{END}]|$)", r"\1\2", line)
        line = re.sub(f" +([{END}])", r"\1", line)
        line = line.translate(str.maketrans("»«", "«»"))
        lines.append(re.sub(" {2,}", " ", line))
    return "\n".join(lines)  # one line out per line in, so line flags keep their index


def _key(line):
    """A line reduced to bare letters, for comparing headers that OCR spells differently on each page."""
    return "".join(LETTER.findall(MARK.sub("", unicodedata.normalize("NFKC", line))))


def _alike(a, b, similar):
    """Two bare-letter lines are the same header: close in length and in letters."""
    if not a or not b or min(len(a), len(b)) < 0.8 * max(len(a), len(b)):
        return False
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio() >= similar


def noise_line(line):
    """A line of glyph fragments (a decorated title or a table cut into letters by the layer): no reading text.

    Three or more tokens, at least half of them with two letters or fewer, or a line with fewer than two letters.
    """
    tokens = [_key(token) for token in line.split()]
    tokens = [token for token in tokens if token]
    if sum(map(len, tokens)) < 2:
        return True
    return len(tokens) >= 3 and sum(len(token) <= 2 for token in tokens) >= 0.5 * len(tokens)


def bare_words(text):
    """Arabic words of ``text`` without tashkeel or tatweel."""
    return re.findall("[\u0621-\u064a]+", MARK.sub("", unicodedata.normalize("NFKC", text)).replace(TATWEEL, ""))


def unmatched_words(text, reference, similar=0.75, least=3):
    """Words of ``text`` (bare, ``least`` letters or more) that are like no word of ``reference`` (an independent
    reading of the same page, such as OCR). A word glued to its neighbour or a line put in the wrong order shows
    up here; OCR's own letter errors mostly do not, since the match is fuzzy."""
    words = {_fold(word) for word in bare_words(reference)}
    return [word for word in bare_words(text)
            if len(word) >= least and _fold(word) not in words
            and not difflib.get_close_matches(_fold(word), words, n=1, cutoff=similar)]


def _fold(word):
    """Letters OCR confuses most, folded: hamza seats on alef, alef maqsura, ta marbuta."""
    return word.translate(str.maketrans("أإآىة", "ااايه"))


def repeated_lines(pages, edge=2, share=0.3, least=2, similar=0.85):
    """Lines to drop as running headers, footers or watermarks.

    ``pages``: {page: text}. A line among the first or last ``edge`` lines of a page is repeated when a similar
    line (``similar``, difflib ratio of the bare letters) sits at the edge of at least ``least`` other pages and
    of at least ``share`` of all pages. Returns {page: set of line indexes}. Use as many pages as are at hand:
    with fewer than about 6 pages a header cannot be told from text.
    """
    edges = {}
    for page, text in pages.items():
        lines = [line for line in text.split("\n")]
        index = [i for i, line in enumerate(lines) if line.strip()]
        picked = index[:edge] + index[-edge:]
        edges[page] = [(i, _key(lines[i])) for i in dict.fromkeys(picked)]
    need = max(least, share * len(pages))
    drop = {page: set() for page in pages}
    for page, items in edges.items():
        for i, key in items:
            if not key:
                continue
            others = sum(any(_alike(key, other, similar) for _, other in theirs)
                         for their_page, theirs in edges.items() if their_page != page)
            if others >= need:
                drop[page].add(i)
    return drop


def clean_page(text, drop_index=(), drop_lines=(), flags=None):
    """One page -> (body lines, footnote lines, dropped lines). Body lines are (text, flag) pairs; ``flags`` maps a line index to
    a flag (such as "fragmented") that the line carries into its paragraph.

    Drops the lines at ``drop_index`` (from ``repeated_lines``), page numbers, empty lines, glyph-fragment lines
    (``noise_line``) and lines matching any regex in ``drop_lines``; a line that starts with a footnote reference ("(*)", "(٢)") is a footnote; footnote
    references are stripped from the body; tatweel is removed.
    """
    flags = flags or {}
    body, notes, dropped = [], [], []
    patterns = [re.compile(pattern) for pattern in drop_lines]
    for i, line in enumerate(text.split("\n")):
        line = line.replace(TATWEEL, "").strip()
        if not line:
            continue
        if i in drop_index or PAGE_NUMBER.match(line) or any(p.search(line) for p in patterns) or noise_line(line):
            dropped.append(line)
            continue
        if FOOTNOTE_BODY.match(line):
            notes.append(line)
            continue
        line = FOOTNOTE_REF.sub("", line)
        line = re.sub(f" +([{END}])", r"\1", line).strip()
        if line:
            body.append((line, flags.get(i)))
    return body, notes, dropped


def paragraphs(pages, short=0.85):
    """{page: body lines from ``clean_page``} -> [(page, paragraph text, flags)], in page order.

    A line ends a paragraph when it ends a sentence and is shorter than ``short`` of the page's median line
    length (the last line of a paragraph does not reach the margin). A paragraph left open at the end of a page
    goes on at the top of the next page; it keeps the page it started on. ``flags`` lists (flag, line) for its
    flagged lines. Plain strings are accepted as lines without a flag.
    """
    out, current, marks, start = [], [], [], None
    for page in sorted(pages):
        lines = [(line, None) if isinstance(line, str) else line for line in pages[page]]
        width = statistics.median(len(line) for line, _ in lines) if lines else 0
        for line, flag in lines:
            if not current:
                start = page
            current.append(line)
            if flag:
                marks.append((flag, line))
            if SENTENCE_END.search(line) and len(line) < short * width:
                out.append((start, " ".join(current), marks))
                current, marks = [], []
    if current:
        out.append((start, " ".join(current), marks))
    return out


CONTINUES = ("و", "ف", "ثم", "أو", "لكن", "بل", "حتى")
OPENING, CLOSING_MARKS = "«(\"“[", "»)\"”]"


def _bare_start(word):
    return MARK.sub("", word.lstrip(OPENING))


def book_sentences(paragraph, max_letters=200):
    """A paragraph -> sentences, cut where a reader would stop.

    - An end is . ! ؟ ? (with any closing quote or bracket after it) before a space.
    - Not an end: inside «...» or (...); after a lone letter or a number (د. ، ١. ); an ellipsis (... …) followed
      by a word that goes on with a conjunction (و ف ثم أو لكن بل حتى): there the ellipsis is a pause.
    - A sentence longer than ``max_letters`` Arabic letters (the voice reads about 500 phonemes at once) is cut at
      the clause mark (؛ first, then ، or :) nearest its middle, again until it fits; the cut keeps the mark.
    """
    words = paragraph.split()
    out, current, depth = [], [], 0
    for index, word in enumerate(words):
        current.append(word)
        depth += sum(word.count(c) for c in "«(") - sum(word.count(c) for c in "»)")
        depth = max(depth, 0)
        core = word.rstrip(CLOSING_MARKS)
        if depth or not core or core[-1] not in ".!؟?…" or index == len(words) - 1:
            continue
        stem = core.rstrip(".!؟?…")
        if core.endswith(".") and not core.endswith("..") and (len(LETTER.findall(stem)) == 1 or stem.isdigit()
                                                            or re.fullmatch("[0-9٠-٩]+", stem or "x")):
            continue
        if core.endswith(("...", "…")) and _bare_start(words[index + 1]).startswith(CONTINUES):
            continue
        out.append(" ".join(current))
        current = []
    if current:
        out.append(" ".join(current))
    return [piece for sentence in out for piece in _fit(sentence, max_letters)]


def _fit(sentence, max_letters):
    if len(LETTER.findall(sentence)) <= max_letters:
        return [sentence]
    words = sentence.split()
    for marks in ("؛;", "،,:"):
        cuts = [i for i, word in enumerate(words[:-1]) if word.rstrip(CLOSING_MARKS)[-1:] in marks]
        if cuts:
            middle = len(words) / 2
            cut = min(cuts, key=lambda i: abs(i + 1 - middle)) + 1
            return _fit(" ".join(words[:cut]), max_letters) + _fit(" ".join(words[cut:]), max_letters)
    return [sentence]


def reading_text(text):
    """A unit as the voice should read it: an ellipsis inside the sentence becomes a comma, so the reader pauses
    there instead of ending the sentence (the voice cuts sentences at an ellipsis)."""
    return re.sub(r"\s*(?:\.\.\.+|…)(?=\s+\S)", "،", text)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def units(book, paras, split=None, reference=None):
    """[(page, paragraph, flagged lines)] -> one row per sentence: id ``<book>-p<page>-g<n>-s<n>``, page, text, hash,
    flags.

    Paragraph numbers count within the page the paragraph starts on, so an id stays the same when other pages
    change. A sentence carries the flag of a flagged line when it holds half of that line's words or more.
    ``split`` is the sentence splitter (default ``book_sentences``).
    ``reference``: {page: independent text of the page} (OCR of a text-layer book); a sentence with words that
    match nothing there gets the flag "ocr_mismatch" and the words in ``unmatched``; with a reference, the line
    flags move to ``line_flags`` (informational: a "fragmented" line is often read in the right order), and
    "ocr_mismatch" is the review flag.
    """
    split = split or book_sentences
    rows, count = [], {}
    for page, paragraph, flagged in paras:
        count[page] = count.get(page, 0) + 1
        for n, sentence in enumerate(split(paragraph), 1):
            sentence = sentence.strip()
            words = set(bare_words(sentence))
            flags = sorted({flag for flag, line in flagged
                            if (line_words := set(bare_words(line))) and len(line_words & words) >= len(line_words) / 2})
            row = {"id": f"{book}-p{page:03d}-g{count[page]:02d}-s{n:02d}", "page": page, "paragraph": count[page],
                   "sentence": n, "text": sentence, "sha": sha(sentence), **counts(sentence)}
            if reference is not None:
                pages_text = " ".join(reference.get(p, "") for p in (page, page + 1))
                row["unmatched"] = unmatched_words(sentence, pages_text)
                row["line_flags"], flags = flags, ["ocr_mismatch"] if row["unmatched"] else []
            row["flags"] = flags
            rows.append(row)
    return rows


# ------------------------------------------------------------------ second tashkeel check

def mark_issues(word):
    """Patterns in a diacritized word that no correct vocalization has; [] when none.

    ``shadda_without_vowel``: a doubled letter inside the word with no short vowel (مُحَدّدَة for مُحَدَّدَة): the
    reader cannot say the syllable that the doubling opens. (A doubled letter at the end of a word may stand
    without a vowel: a pause.)
    """
    letters = re.findall(f"([\u0621-\u064a])([{MARKS}]*)", word)
    for i, (_, marks) in enumerate(letters[:-1]):
        if "\u0651" in marks and not re.search("[\u064b-\u0650]", marks):
            return ["shadda_without_vowel"]
    return []


def vote_marks(source, candidates, phones):
    """Second tashkeel check: one vocalization of ``source`` from several diacritizers, word by word.

    ``candidates``: diacritized versions of ``source`` with the same letters (``transfer_marks``), best voter
    first, None for a voter that failed. ``phones(word)`` -> what the word sounds like (marks written two ways for
    one sound count as the same). For each word: the form at least two voters agree on (first voter's spelling
    of it), else the first voter's form with status "split" (review: no guess). Returns (text, report) where
    report lists each word that is not unanimous or has a ``mark_issues`` pattern: word, status, chosen, forms.
    """
    words = source.split(" ")
    voters = [c.split(" ") for c in candidates if c is not None and len(c.split(" ")) == len(words)]
    if not voters:
        return source, [{"word": source, "status": "no_voter", "chosen": source, "forms": []}]
    chosen, report = [], []
    for i, word in enumerate(words):
        forms = [v[i] for v in voters]
        if not LETTER.search(word):
            chosen.append(forms[0])
            continue
        sounds = [phones(form) for form in forms]
        counts_ = {sound: sounds.count(sound) for sound in sounds}
        best = max(counts_, key=lambda sound: (counts_[sound], -sounds.index(sound)))
        if counts_[best] >= 2 or len(forms) == 1:
            pick = forms[sounds.index(best)]
            status = "unanimous" if counts_[best] == len(forms) else ("outvoted" if sounds[0] != best else "majority")
        else:
            pick, status = forms[0], "split"
        issues = mark_issues(pick)
        if issues:
            clean = [form for form in forms if not mark_issues(form) and phones(form) == phones(pick)]
            if clean:
                pick, issues = clean[0], []
        chosen.append(pick)
        if status != "unanimous" or issues:
            report.append({"word": MARK.sub("", word), "status": status, "issues": issues, "chosen": pick,
                           "forms": forms})
    return " ".join(chosen), report


def pausal(word):
    """``word`` without its final short vowel or tanween (waqf), punctuation kept."""
    return re.sub(f"[\u064b-\u0650]+(?=[^\u0621-\u064a{MARKS}]*$)", "", word)


def quoted_names(text, most=2):
    """``text`` with each «...» span of at most ``most`` words read in pause (``pausal``), and the spans changed.

    Translated books put a foreign name in guillemets («فيزير»). Diacritizers inflect it as Arabic: a case ending,
    even a verb prefix (فَيُزِيرُ). A name takes no case ending, so the final vowel goes; the inside of the name
    stays for review (the flag), since a foreign name has no vocalization a rule can derive.
    """
    changed = []

    def fix(match):
        words = match[1].split()
        if len(words) > most:
            return match[0]
        new = " ".join(words[:-1] + [pausal(words[-1])])
        changed.append(new)
        return f"«{new}»"
    return re.sub(r"«([^«»]+)»", fix, text), changed
