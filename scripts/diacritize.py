"""Two independent Arabic diacritizers + an espeak-ng pronunciation yardstick (E16).

Nothing here feeds the model labels: the labels come from the rules front end
(``tiny_voca.text``). espeak-ng and the second diacritizer are only checkers;
disagreements are recorded, never hidden (hard rule 8).

    from diacritize import Consensus, espeak_word_diffs
    c = Consensus()
    row = c.judge("الخلايا تتناسب مع الحجم")
    row["agreement"], row["disagreements"], row["verdict"]

The espeak yardstick compares the rules front end with espeak's IPA for the
same diacritized text, per word, after mapping the inventory to espeak labels
(the mapping is the one ``tiny_voca.align`` already uses).
"""

import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path

TATWEEL = "\u0640"
TANWEEN = "\u064B"
# "مرحباً" (marks on the alef) and "مرحبًا" (marks on the letter) are the same
# pronunciation; the diacritizers disagree on which one they write.
_TANWEEN_ON_ALEF = re.compile(r"ا([\u064B-\u0650])")


def normalize_marks(text):
    text = unicodedata.normalize("NFKC", text).replace(TATWEEL, "")
    text = _TANWEEN_ON_ALEF.sub(rf"\1{TANWEEN}", text)
    # Sukun on the definite-article lam is optional (hamzat wasl); one tool
    # writes it, the other does not. Treat both as the same word.
    text = "\n".join(re.sub(r"^الْ", "ال", w) for w in text.split(" "))
    return re.sub(r"\s+", " ", text).strip()


def bare_words(text):
    return [re.sub(r"[\u064B-\u0652]", "", w) for w in normalize_marks(text).split()]


def _edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(a and b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


class TashkeelHF:
    """``Abdou/arabic-tashkeel-flan-t5-small``: an independent neural tashkeel (CPU)."""

    NAME = "Abdou/arabic-tashkeel-flan-t5-small"
    available = True
    BATCH = 16

    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        self.tok = AutoTokenizer.from_pretrained(self.NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.NAME)
        self.model.eval()

    def __call__(self, texts):
        out = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start:start + self.BATCH]
            inputs = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with self._torch.inference_mode():
                ids = self.model.generate(**inputs, max_length=256, num_beams=1)
            out += self.tok.batch_decode(ids, skip_special_tokens=True)
        return out


class TashkeelCATT:
    """CATT EncoderDecoder (``catt_tashkeel``, AAAI 2022) — the most accurate
    of the three voters (Abdullah's pick over the fast EncoderOnly).

    The package needs Python 3.10 (it fails to install on 3.13), so it runs in
    the ``tashkeel`` conda env through ``scripts/catt_worker.py``; a direct
    import is tried first for environments that have it.
    """

    NAME = "catt_tashkeel EncoderDecoder (CATT, AAAI 2022)"
    WORKER = Path(__file__).resolve().parent / "catt_worker.py"
    PYTHONS = (os.environ.get("CATT_PYTHON", ""), "/home/abdullah/miniconda3/envs/tashkeel/bin/python")

    def __init__(self):
        self.available = False
        try:
            from catt_tashkeel import CATTEncoderOnly
            self.model = CATTEncoderOnly()
            self.available = True
            return
        except Exception:
            self.model = None
        for python in self.PYTHONS:
            if python and Path(python).exists():
                self.python = python
                self.available = True
                return

    def __call__(self, texts):
        if self.model is not None:
            return [self.model.do_tashkeel(text) for text in texts]
        # subprocess.run pumps both pipes concurrently (communicate); the old
        # write-everything-then-read loop deadlocked once input passed the
        # 64 KB pipe buffer (~250 KB of course candidates).
        payload = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts)
        timeout = int(os.environ.get("CATT_TIMEOUT", "1800"))
        done = subprocess.run([self.python, str(self.WORKER)], input=payload, capture_output=True,
                              text=True, encoding="utf-8", timeout=timeout)
        out = []
        for line in done.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):                        # skip banner/noise
                out.append(json.loads(line)["out"])
        if len(out) != len(texts):
            raise RuntimeError(f"CATT worker returned {len(out)} rows for {len(texts)} texts")
        return out


class TashkeelRawi:
    """rawi-v3 (``text2tashkeel``, ONNX BiLSTM) — third voter, 2026-11-20.

    Abdullah asked for a byT5 alternative; byT5 measured ~5.8 s/sentence and
    dominated the consensus stage, rawi measures ~0.07 s. Apache-2.0, pure
    onnxruntime, and architecturally independent (sequence labeller vs the two
    seq2seq voters) — the disagreement it adds is the meaningful kind.
    """

    NAME = "rawi-v3 (text2tashkeel, ONNX BiLSTM)"
    available = True

    def __init__(self):
        try:
            from text2tashkeel import Diacritizer
            self._diacritizer = Diacritizer("rawi-v3")
        except Exception:
            self.available = False

    def __call__(self, texts):
        return [self._diacritizer.diacritize(t) for t in texts]


class TashkeelByT5:
    """``glonor/byt5-arabic-diacritization``: byte-level, batched on CPU.

    Without a length cap it repeats phrases, so generation is bounded at ~2×
    the longest input in the batch plus slack, with a repetition penalty.
    """

    NAME = "glonor/byt5-arabic-diacritization"
    available = True
    BATCH = 16

    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        self.tok = AutoTokenizer.from_pretrained(self.NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.NAME)
        self.model.eval()

    def __call__(self, texts):
        out = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start:start + self.BATCH]
            inputs = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=768)
            limit = min(512, 2 * int(inputs["input_ids"].shape[1]) + 48)
            with self._torch.inference_mode():
                ids = self.model.generate(**inputs, max_length=limit, num_beams=1, repetition_penalty=1.2)
            out += self.tok.batch_decode(ids, skip_special_tokens=True)
        return out


# espeak-ng's raw Arabic IPA already matches the aligner labels (s̪, t̪, ð,
# dˤ) once its split spelling is merged (d+ʒ, dental/pharyngeal marks, vowel+ː);
# only χ needs remapping to the rules-side x (see word_diffs).
STRESS = set("ˈˌ")


class EspeakYardstick:
    """Rules-frontend phones vs espeak-ng IPA, word by word."""

    def __init__(self):
        import espeakng_loader
        from phonemizer import phonemize as _phonemize
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self._phonemize = _phonemize

    def ipa(self, text):
        return self._phonemize(text, language="ar", backend="espeak")

    def word_diffs(self, text):
        """``[{word, rules, espeak, ratio, mismatch}, ...]``; ratio > 0.35 = mismatch.

        Word alignment is 1:1 between the rules front end's words and espeak's
        space-separated words; hamzat wasl (leading glottal stop) is dropped on
        both sides, the emphatic spellings follow ``tiny_voca.align``.
        """
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from tiny_voca.align import aligner_label
        from tiny_voca.text import PHONE_SET, pieces

        def collapse(seq):
            out = []
            for item in seq:
                if not out or out[-1] != item:
                    out.append(item)
            return out

        def strip_head_ʔ(seq):
            seq = list(seq)
            return seq[1:] if seq and seq[0] == "ʔ" else seq

        espeak_words = []
        for token in self.ipa(text).split():
            phones = []
            for char in token:
                if char in STRESS or char in ".،؛!?":
                    continue
                if char == "ː":
                    # espeak spells a long vowel as vowel + ː (two chars) and a
                    # doubled consonant as a consonant + ː length mark. The
                    # rules side emits "aː" as ONE phone and writes doubling as
                    # CC for collapse() to merge — normalise to that convention.
                    if phones and phones[-1] in ("a", "i", "u"):
                        phones[-1] += "ː"
                    continue
                if char == "\u032A" and phones:      # espeak splits the dental mark off s/t
                    phones[-1] += char
                    continue
                if char == "\u02E4" and phones:      # … and the pharyngeal mark off d
                    phones[-1] += char
                    continue
                if char == "ʒ" and phones and phones[-1] == "d":
                    phones[-1] = "dʒ"                # affricate spelled d + ʒ
                    continue
                phones.append("x" if char == "χ" else char)
            espeak_words.append(collapse(phones))

        items, _ = pieces(text)
        rule_words = []
        for is_punct, value in items:
            if is_punct:
                continue
            for word in value:                       # word = [(phone, stress), ...]
                phones = [p for p, _ in word if p in PHONE_SET]
                rule_words.append(collapse(strip_head_ʔ(aligner_label(p) for p in phones)))

        # The rules front end emits the connected-speech article: hamzat wasl +
        # helping vowel gone (الْتِكنولوجية → t…). espeak keeps them — strip the
        # espeak onset whenever the rules word starts with a non-ʔ consonant.
        # (Words with qatʿ hamza keep ʔ on the rules side, so they never strip.)
        for index, esp in enumerate(espeak_words):
            if index >= len(rule_words) or not rule_words[index]:
                continue
            if rule_words[index][0] != "ʔ":
                while esp and esp[0] in ("ʔ", "a", "aː", "i", "iː", "u", "uː"):
                    esp.pop(0)

        bare = bare_words(text)
        diffs = []
        for index, (rule, esp) in enumerate(zip(rule_words, espeak_words)):
            word = bare[index] if index < len(bare) else "?"
            limit = max(1, round(0.35 * max(len(rule), len(esp))))
            distance = _edit_distance(rule, esp)
            diffs.append({"word": word, "rules": "".join(rule), "espeak": "".join(esp),
                          "distance": distance, "ratio": round(distance / max(len(rule), len(esp), 1), 2),
                          "mismatch": distance > limit})
        return diffs


def _phones_of(sentence, collapse_gems=False):
    """Rules-engine phones of a diacritized sentence, per word, or None.

    ``collapse_gems`` merges consecutive identical phones, so the two tools'
    shadda conventions (one writes the doubling, the other drops it) stop
    dominating the comparison; vowel and case-ending differences still count.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tiny_voca.text import PHONE_SET, pieces

    items, _ = pieces(sentence)
    out = []
    for is_punct, value in items:
        if is_punct:
            continue
        for word in value:
            phones = [p for p, _ in word if p in PHONE_SET]
            if collapse_gems:
                phones = [p for i, p in enumerate(phones) if i == 0 or p != phones[i - 1]]
            out.append(tuple(phones))
    return out or None


class Consensus:
    """Judge sentences by PHONETIC agreement across three diacritizers.

    Primary = CATT (the recorded plan default; runs in the py3.10 ``tashkeel``
    env) — its output is what enters the corpus. Secondary = flan-t5-small,
    tertiary = byt5. The comparison runs on the rules-engine phones of each
    output with gemination collapsed, so shadda conventions stop dominating:
    what remains are real vowel and case-ending disagreements. A word counts
    as agreed when at least two of the three outputs match.
    """

    def __init__(self, primary=None, secondary=None, tertiary=None):
        self.primary = primary or TashkeelCATT()
        self.secondary = secondary or TashkeelHF()
        if tertiary is not None:
            self.tertiary = tertiary
        else:
            fallback = TashkeelRawi()
            self.tertiary = fallback if fallback.available else TashkeelByT5()

    def judge(self, bare_sentences, good=0.9, poor=0.5):
        """``{index: {verdict, agreement, disagreements, primary, secondary}}``.

        With a third voter (CATT), agreement counts a word agreed when at
        least two of the three outputs produce the same collapsed phones.
        """
        first = self.primary(bare_sentences)
        second = self.secondary(bare_sentences) if getattr(self.secondary, "available", True) else [None] * len(bare_sentences)
        third = self.tertiary(bare_sentences) if getattr(self.tertiary, "available", False) else None
        out = {}
        for index, (a, b) in enumerate(zip(first, second)):
            if b is None:
                out[index] = {"verdict": "flag", "agreement": None, "disagreements": [],
                              "primary": a, "note": "second diacritizer unavailable"}
                continue
            pa = _phones_of(a, collapse_gems=True)
            pb = _phones_of(b, collapse_gems=True)
            pc = _phones_of(third[index], collapse_gems=True) if third else None
            if pa is None or pb is None or len(pa) != len(pb):
                out[index] = {"verdict": "drop", "agreement": 0.0, "disagreements": [],
                              "primary": a, "secondary": b, "note": "word/phone structure differs"}
                continue
            bad = []
            for i in range(len(pa)):
                votes = [pa[i], pb[i]] + ([pc[i]] if pc and i < len(pc) else [])
                if len(set(votes)) == len(votes):            # no two agree
                    bad.append(i)
            agreement = 1 - len(bad) / len(pa)
            verdict = "pass" if agreement >= good else ("flag" if agreement >= poor else "drop")
            out[index] = {"verdict": verdict, "agreement": round(agreement, 3),
                          "disagreements": [bare_words(a)[i] for i in bad if i < len(bare_words(a))][:8],
                          "primary": a, "secondary": b}
        return out
