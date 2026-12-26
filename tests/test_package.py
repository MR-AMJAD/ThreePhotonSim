"""Package boundary, reference examples and command line of the installed package (run with the package installed)."""
import ast
import contextlib
import io
import json
import math
import tempfile
import unittest
from importlib.metadata import requires, version
from pathlib import Path

import threephotonsim
from threephotonsim import cli

PKG = Path(threephotonsim.__file__).resolve().parent
RESULTS = Path(__file__).resolve().parents[1] / "examples" / "results"
ALLOWED = {"__future__", "dataclasses", "json", "math", "pathlib", "sys", "typing", "warnings", "numpy",
           "opticalagent_core"}
FAMILY = {"opticalagent", "opticalagent_core", "threephotonsim", "wavefrontlab", "optomechanicaldesigner"}


class Boundary(unittest.TestCase):
    def test_imports(self):
        bad = []
        for f in PKG.rglob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    roots = [node.module.split(".")[0]]
                else:
                    continue
                bad += [f"{f.name}: {r}" for r in roots if r not in ALLOWED | {"threephotonsim"}]
        self.assertEqual(bad, [])

    def test_version(self):
        self.assertEqual(version("threephotonsim"), threephotonsim.__version__)

    def test_declared_requirements(self):
        names = {r.split(";")[0].split(">")[0].split("<")[0].split("=")[0].strip().replace("-", "_")
                 for r in requires("threephotonsim") or [] if "extra ==" not in r}
        self.assertEqual(names, {"numpy", "opticalagent_core"})
        self.assertLessEqual(names & FAMILY, ALLOWED)

    def test_no_process_or_evaluation(self):
        for f in PKG.rglob("*.py"):
            src = f.read_text(encoding="utf-8")
            for token in ("subprocess", "os.system", "eval(", "exec(", "Dispatch("):
                self.assertNotIn(token, src, f.name)


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return a == b


class CommandLine(unittest.TestCase):
    def call(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(list(args))
        return code, buf.getvalue()

    def test_examples_match_shipped_results_and_verify(self):
        if not RESULTS.is_dir():
            self.skipTest("examples/results not present next to the tests")
        with tempfile.TemporaryDirectory() as d:
            for folder in cli.regenerate_examples(Path(d)):
                new, old = (json.loads((root / folder.name / "outputs.json").read_text(encoding="utf-8"))
                            for root in (Path(d), RESULTS))
                self.assertTrue(close(new, old), folder.name)
            self.assertEqual(self.call("verify", str(folder))[0], 0)

    def test_engines_and_input_errors(self):
        code, text = self.call("engines")
        self.assertEqual(code, 0)
        for spec in cli.ENGINES:
            self.assertIn(spec.name, text)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.call("run", spec.name, "--set", "no_such_input=1")[0], 2)

    def test_demo_report_is_self_contained(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.call("demo", "--out", d)[0], 0)
            text = Path(d, "REPORT.html").read_text(encoding="utf-8")
        self.assertGreater(text.count("<svg"), 2)
        self.assertNotIn("http", text)
        self.assertNotIn("<script", text)


if __name__ == "__main__":
    unittest.main()
