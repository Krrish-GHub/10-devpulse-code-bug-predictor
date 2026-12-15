"""Tests for DevPulse Code Bug-Risk Predictor."""

import unittest

from ml_engine import BugRiskMLP


class TestDevPulse(unittest.TestCase):
    def test_complex_nested_code_scores_higher_than_clean_code(self) -> None:
        mlp = BugRiskMLP()
        clean = "# Clean helper\ndef add(a, b):\n    # Return sum\n    return a + b\n"
        complex_code = (
            "def f(a, b, c):\n"
            "    for x in a:\n"
            "        if x:\n"
            "            for y in b:\n"
            "                if y:\n"
            "                    while c:\n"
            "                        if c > 0:\n"
            "                            c -= 1\n"
        )
        res_clean = mlp.predict(clean)
        res_complex = mlp.predict(complex_code)
        self.assertGreater(res_complex["bug_probability"], res_clean["bug_probability"])
        self.assertEqual(res_clean["risk_level"], "LOW")


if __name__ == "__main__":
    unittest.main()
