"""Builds and runs tests/test_qwen4_chat_qwen4.c on the committed Jinja fixtures.

  test_qwen4_chat_qwen4.py [QWEN4.gguf]     with a file: also the header's profile and the token ids
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/synth"))
import make_qwen4_small  # noqa: E402

build = ROOT / "build/qwen4-chat"
build.mkdir(parents=True, exist_ok=True)
cases = json.loads((ROOT / "tests/fixtures/qwen4/text/chat_qwen4.json").read_text())
make_qwen4_small.chat_cases(cases, build / "chat_qwen4_cases.inc")
sources = ["tests/test_qwen4_chat_qwen4.c", "src/qwen4_chat.c", "src/qwen4_tokenizer.c", "src/qwen4_unicode.c",
           "src/qwen4_bpe.c", "src/qwen4_config.c", "src/gguf.c", "src/gguf_reader.c", "src/common.c"]
subprocess.run(["clang", "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", "-Isrc", f"-I{build}", *sources, "-lm", "-o", str(build / "test")],
               cwd=ROOT, check=True)
subprocess.run([str(build / "test"), *sys.argv[1:]], cwd=ROOT, check=True)
