from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from humanize_engine.local import main


FIXTURES = Path(__file__).with_name("fixtures")


class EvaluateTests(unittest.TestCase):
    def evaluate(self, *paths, source=None):
        output, errors = StringIO(), StringIO()
        args = ["humanize", "evaluate", *map(str, paths)]
        if source is not None:
            args.extend(("--source", str(source)))
        with patch("sys.argv", args), patch("humanize_engine.local.Profiles") as profiles, redirect_stdout(
            output
        ), redirect_stderr(errors):
            main()
        profiles.assert_not_called()
        self.assertEqual(errors.getvalue(), "")
        return json.loads(output.getvalue())["files"]

    def test_fixture_metrics_show_relative_style_differences(self):
        names = ("ai_style.txt", "ai_style_light_edit.txt", "human_library.txt", "human_narrative.txt")
        ai, edited, library, narrative = self.evaluate(*(FIXTURES / name for name in names))
        self.assertEqual([Path(report["path"]).name for report in (ai, edited, library, narrative)], list(names))
        ai_density = ai["style_tells_per_1000_words"]["style signal"]
        self.assertGreater(ai_density, edited["style_tells_per_1000_words"]["style signal"])
        for human in (library, narrative):
            self.assertGreater(ai_density, human["style_tells_per_1000_words"]["style signal"])
            self.assertLess(ai["sentence_length"]["coefficient_of_variation"],
                            human["sentence_length"]["coefficient_of_variation"])
            self.assertLess(human["connective_opening_share"], ai["connective_opening_share"])
        self.assertGreater(narrative["contractions_per_1000_words"], ai["contractions_per_1000_words"])
        self.assertGreater(ai["sentence_length"]["mean"], 0)
        self.assertGreater(ai["sentence_length"]["stdev"], 0)
        self.assertGreater(narrative["paragraph_length_cv"], 0)
        self.assertGreater(ai["repeated_trigram_rate"], narrative["repeated_trigram_rate"])
        self.assertLess(ai["mean_ttr_200"], narrative["mean_ttr_200"])

    def test_source_comparison_reports_fact_differences(self):
        with TemporaryDirectory() as directory:
            original = Path(directory) / "original.txt"
            candidate = Path(directory) / "candidate.txt"
            original.write_text("London must not return 1,000 units. The price is $40.", encoding="utf-8")
            candidate.write_text("Paris may return 1000 units. The price is $41.", encoding="utf-8")
            [report] = self.evaluate(candidate, source=original)
        facts = report["fact_differences"]
        self.assertEqual(facts["numeric_added"], ["41"])
        self.assertEqual(facts["numeric_missing"], ["40"])
        self.assertEqual(facts["protected_word_deltas"], {"may": 1, "must": -1, "not": -1})
        self.assertIn("paris", facts["entities_added"])
        self.assertIn("london", facts["entities_missing"])
        self.assertNotIn("verdict", report)
