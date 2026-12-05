#!/bin/zsh
# BF16 reference logits for every window of the truncated R7 corpus (CPU only).
cd /Users/cristiancirje/Desktop/Dev/picoforge; Q=build/qwen4-35b/quality
for s in prose code; do for w in 0 1 2 3; do
  [ -f $Q/$s-$w-bf16.f32 ] && continue
  T=$(tools/venv/bin/python -c "import json;print(' '.join(map(str,json.load(open('$Q/corpus.json'))['streams']['$s']['windows'][$w]['ids'])))")
  tools/venv/bin/python -B tools/oracle/qwen4_forward_real.py models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf models/Qwen4-35B-A3B-BF16/config.json --bf16 models/Qwen4-35B-A3B-BF16 --tokens $=T --output $Q/$s-$w-bf16.tmp.f32 && mv $Q/$s-$w-bf16.tmp.f32 $Q/$s-$w-bf16.f32
  echo "$s-$w $(date +%T)"
done; done
