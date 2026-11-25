"""The C tokenizer of Inkling 2 against the pinned `tokenizers` (build/ink2/hf).

Offline: pre-token boundaries against the regex of tokenizer.json, on hand-picked edge cases and
the repository's own text files. With the converted real GGUF present: full ids against
tokenizer.json, plain and with special tokens."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "build/ink2/hf"), str(ROOT / "tools/ink2")]
from make_tiny import REGEX  # noqa: E402

DRIVER = ROOT / "build/ink2_tokenize"
MODEL = ROOT / "models/Inkling-2-Mini"
GGUF = MODEL / "Inkling-2-Mini.gguf"

CASES = [
    "Hello world", "HELLO World", "don't I'LL we've THEY'RE", "camelCaseWords and PascalCase",
    "x = 12345678 + 3.14159", "  leading and trailing  ", "tabs\tand\nnewlines\r\n\r\nmore\n\n",
    "path/to/file.c\n// comment\n", "café naïve résumé Ünïcödé", "日本語のテキストと漢字", "한국어 텍스트",
    "Привет, мир! Ёжик", "مرحبا بالعالم", "हिन्दी पाठ में मात्राएँ", "emoji 😀👍🏽 and ZWJ 👩‍👩‍👧",
    "ǅungla ǈ titlecase", "áb́ combining", "  \n  \n", "!!!???...", "'s 'S 'Ll", "x'", "",
    "<|message_user|>hi<|end_message|>", "١٢٣٤ Arabic-Indic digits", "ⅫⅠ roman numerals", " nbsp em",
]


def corpus():
    texts = list(CASES)
    for pattern in ("src/*.c", "docs/*.md", "tools/ink2/*.py", "README.md"):
        texts += [p.read_text(errors="replace") for p in sorted(ROOT.glob(pattern))[:12]]
    return [t for t in texts if t]


def run(args, text):
    r = subprocess.run([str(DRIVER), *args], input=text.encode(), capture_output=True)
    if r.returncode:
        raise AssertionError(r.stderr.decode())
    return [int(x) for x in r.stdout.split()]


@unittest.skipUnless((ROOT / "build/ink2/hf/tokenizers").exists() and DRIVER.exists(), "pinned tokenizers or driver missing")
class PretokenizerTests(unittest.TestCase):
    def test_boundaries_match_the_regex(self):
        from tokenizers import Regex
        from tokenizers.pre_tokenizers import Split
        split = Split(Regex(REGEX), behavior="isolated")
        for text in corpus():
            expected = [len(piece.encode()) for piece, _ in split.pre_tokenize_str(text)]
            got = run(["pretok"], text)
            if got != expected:
                b = text.encode()
                i = next(k for k in range(min(len(got), len(expected))) if got[k] != expected[k])
                at = sum(expected[:i])
                self.fail(f"pre-token {i} of {text[:40]!r}: C {b[at:at + got[i]]!r}, regex {b[at:at + expected[i]]!r}")


@unittest.skipUnless((ROOT / "build/ink2/hf/tokenizers").exists() and DRIVER.exists() and GGUF.exists(),
                     "pinned tokenizers, driver or real GGUF missing")
class EncodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        cls.hf = Tokenizer.from_file(str(MODEL / "tokenizer.json"))

    def test_ids_match_tokenizer_json(self):
        for text in corpus():
            expected = self.hf.encode(text, add_special_tokens=False).ids
            self.assertEqual(run(["encode", str(GGUF), "special"], text), expected, text[:60])

    def test_plain_text_never_becomes_a_special_token(self):
        ids = run(["encode", str(GGUF)], "<|message_user|>")
        self.assertGreater(len(ids), 1)
        self.assertNotIn(self.hf.token_to_id("<|message_user|>"), ids)


if __name__ == "__main__":
    unittest.main()
