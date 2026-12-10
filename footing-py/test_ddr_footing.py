"""`ddr_footing.analyze` from Python. In a virtualenv, `pip install maturin && maturin develop -m footing-py/Cargo.toml`, then
`python -m unittest footing-py/test_ddr_footing.py` from the repo's root."""
import json
import pathlib
import unittest

import ddr_footing

SIMFILE = (pathlib.Path(__file__).parent.parent / "test_resources" / "footing_stats.sm").read_text(encoding="utf-8")


class Analyze(unittest.TestCase):
    def test_it_gives_the_programs_json(self):
        plain = json.loads(ddr_footing.analyze(SIMFILE, "challenge"))
        footed = json.loads(ddr_footing.analyze(SIMFILE, "challenge", ["--footing"]))
        self.assertNotIn("footing", plain)
        self.assertTrue(footed["footing"]["notes"])
        self.assertEqual(footed["analyzer"], plain["analyzer"])

    def test_a_cost_changes_the_footing(self):
        cheap = json.loads(ddr_footing.analyze(SIMFILE, "challenge", ["--footing", "--bracket-base", "0"]))
        dear = json.loads(ddr_footing.analyze(SIMFILE, "challenge", ["--footing", "--bracket-base", "100000"]))
        self.assertNotEqual(cheap["footing"], dear["footing"])

    def test_what_it_cant_take_is_a_value_error(self):
        with self.assertRaisesRegex(ValueError, "missing #BPMS"):
            ddr_footing.analyze("#TITLE:x;", "challenge")
        with self.assertRaisesRegex(ValueError, "unknown option --bogus"):
            ddr_footing.analyze(SIMFILE, "challenge", ["--bogus", "1"])


if __name__ == "__main__":
    unittest.main()
