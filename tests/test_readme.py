"""Runs the Python examples of the README and compares their output with the text shown below each of them."""
import contextlib
import io
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


@unittest.skipUnless(README.is_file(), "README.md not present next to the tests")
class Readme(unittest.TestCase):
    def test_examples_print_what_is_shown(self):
        pairs = re.findall(r"```python\n(.*?)```\n+```text\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
        self.assertTrue(pairs)
        for code, shown in pairs:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
            self.assertEqual(out.getvalue(), shown)

    def test_local_links_and_images_exist(self):
        links = re.findall(r"\]\(([^)]+)\)", README.read_text(encoding="utf-8"))
        local = [t for t in links if not t.startswith("https://")]
        self.assertTrue(local)
        self.assertEqual([t for t in local if not (ROOT / t).is_file()], [])


if __name__ == "__main__":
    unittest.main()
