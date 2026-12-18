"""Compare build/m5_tokenize with the reference Tekken tokenizer (transformers, from tekken.json).

    PYTHON_WITH_TRANSFORMERS tools/m5/check_tokenizer.py GGUF TEKKEN_DIR
TEKKEN_DIR holds tekken.json (and tokenizer_config.json). Exit 1 on the first mismatch.
"""
import subprocess
import sys

from transformers import AutoTokenizer

CASES = [
    "Ciao, come stai? Quanto fa 17 * 23?",
    "The year 2026 had 365 days; pi is 3.14159 and 1234567 is a number.",
    "def reverse(s: str) -> str:\n    return s[::-1]\n\n\nprint(reverse('hello'))\n",
    "int main(void) {\n\tprintf(\"%d\\n\", 42);\n\treturn 0;\n}\n",
    "Émile écrivit « bonjour » — naïve café; Straße; 東京は日本の首都です。🚀🔥",
    "   leading spaces\n\n\ntrailing   \t\n",
    "UPPERCASE words and MixedCase and camelCaseIdentifiers HTTPServer2Go",
    "user's can't won't I'm we'll they'd",
]
# Control tokens in the text: transformers always parses them; m5_encode does with --specials
# (the chat inserts them by id and keeps a typed "[INST]" as text).
SPECIAL_CASES = ["[INST] parsed as control tokens [/INST] <s>[THINK]x[/THINK]"]


def main() -> int:
    gguf, tekken = sys.argv[1], sys.argv[2]
    ref = AutoTokenizer.from_pretrained(tekken)
    bad = 0
    for text, flag in [(c, []) for c in CASES] + [(c, ["--specials"]) for c in SPECIAL_CASES]:
        want = ref.encode(text, add_special_tokens=False)
        got = subprocess.run(["build/m5_tokenize", gguf, *flag], input=text.encode(), capture_output=True, check=True).stdout
        got = [int(x) for x in got.decode().strip().split(",") if x]
        ok = got == want
        bad += not ok
        print(("ok  " if ok else "BAD ") + repr(text[:40]), "" if ok else f"\n  want {want}\n  got  {got}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
