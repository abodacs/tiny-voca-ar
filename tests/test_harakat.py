import unittest

import numpy as np

from tiny_voca.harakat import CARRIER, GROUPS, cases, ctc_log_likelihood, decidable_share, judge, labels_of, skeleton, vowel_margins
from tiny_voca.text import PHONE_SET, phonemize


def spoken(text, classes, frames_per_label=3, sharpness=6.0):
    """Log probabilities of a clean recording of ``text``: every label holds a few frames, a blank between labels."""
    names = labels_of(text)
    rows = []
    for name in names:
        rows += [classes[name]] * frames_per_label + [0]
    logits = np.zeros((len(rows), len(classes) + 1))
    logits[np.arange(len(rows)), rows] = sharpness
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


class HarakatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = sorted({name for group in GROUPS for word in group for name in labels_of(CARRIER.format(word))})
        cls.classes = {name: index + 1 for index, name in enumerate(names)}       # 0 is the blank

    def test_groups_share_letters_and_differ_in_sound(self):
        for group in GROUPS:
            self.assertEqual(len({skeleton(word) for word in group}), 1, group)
            said = [tuple(s for s in phonemize(CARRIER.format(word)).symbols if s in PHONE_SET) for word in group]
            self.assertEqual(len(set(said)), len(group), group)                   # no two words read alike

    def test_forward_score_matches_exhaustive_sum(self):
        import itertools
        rng = np.random.default_rng(4)
        log_probs = np.log(rng.dirichlet(np.ones(3), size=6))
        for labels in ([1], [1, 2], [1, 1], [2, 1, 2]):
            total = -np.inf
            for path in itertools.product(range(3), repeat=6):
                collapsed, previous = [], 0
                for label in path:
                    if label and label != previous:
                        collapsed.append(label)
                    previous = label
                if collapsed == labels:
                    total = np.logaddexp(total, sum(log_probs[t, s] for t, s in enumerate(path)))
            self.assertAlmostEqual(ctc_log_likelihood(log_probs, labels), float(total), places=9)
        with self.assertRaises(ValueError):
            ctc_log_likelihood(log_probs, [])

    def test_a_recording_that_follows_the_marks_passes_and_one_that_ignores_them_fails(self):
        passed = failed = undecidable = 0
        for case in cases():
            verdict = judge(spoken(case["text"], self.classes), case["text"], case["rivals"], self.classes.__getitem__)
            if verdict["verdict"] == "undecidable":
                undecidable += 1
                continue
            self.assertEqual(verdict["verdict"], "pass", case["word"])
            self.assertGreater(verdict["margin"], 0)
            passed += 1
            # The same audio, claimed to be a rival it can be told from: that must fail and name what was heard.
            rival = next(r for r in case["rivals"] if labels_of(r) != labels_of(case["text"]))
            wrong = judge(spoken(case["text"], self.classes), rival, [case["text"]], self.classes.__getitem__)
            self.assertEqual((wrong["verdict"], wrong["heard"]), ("fail", case["text"]), case["word"])
            failed += 1
        self.assertEqual(undecidable, 0)                # every word has at least one rival it can be told from
        self.assertEqual(passed, failed)
        self.assertEqual(decidable_share(), (passed, len(cases())))

    def test_vowel_margins_point_at_the_misread_haraka(self):
        """No rival spelling is given: the check must find the wrong vowel by itself, in any sentence."""
        written, spoken_as = CARRIER.format("شِعْرٌ"), CARRIER.format("شَعْرٌ")
        classes = dict(self.classes)
        for vowel in ("a", "i", "u", "aː", "iː", "uː"):
            classes.setdefault(vowel, len(classes) + 1)
        good = vowel_margins(spoken(written, classes), written, classes.__getitem__)
        self.assertTrue(good and all(margin > 0 for _, _, margin in good))
        bad = [(position, vowel) for position, vowel, margin in vowel_margins(spoken(spoken_as, classes), written, classes.__getitem__)
               if margin < 0]
        self.assertEqual(bad, [(labels_of(written).index("ʃ") + 1, "i")])           # the kasra of شِعْر, and only it

    def test_a_shadda_alone_cannot_be_judged(self):
        text, rival = CARRIER.format("دَرَسَ"), CARRIER.format("دَرَّسَ")
        self.assertEqual(labels_of(text), labels_of(rival))                       # the recogniser has no doubled labels
        verdict = judge(spoken(text, self.classes), text, [rival], self.classes.__getitem__)
        self.assertEqual(verdict, {"verdict": "undecidable", "margin": None, "heard": text})


if __name__ == "__main__":
    unittest.main()
