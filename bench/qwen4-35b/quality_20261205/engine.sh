#!/bin/zsh
# Engine logits (our Q4 GGUF, teacher-forced) for every window, one guarded run each, then the R7 reduction.
cd /Users/cristiancirje/Desktop/Dev/picoforge; Q=build/qwen4-35b/quality; PY=tools/venv/bin/python
M=models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf; mkdir -p $Q/windows
for s in prose code; do for w in 0 1 2 3; do
  n=$s-$w; [ -f $Q/windows/$n.npz ] && continue
  pgrep -lx 'pf|pf-server|pf-agent|ds4|ds4-server|ds4-bench' && { echo "FOREIGN PROCESS: stop"; exit 9; }
  TOK=$($PY -c "import json;print(','.join(map(str,json.load(open('$Q/corpus.json'))['streams']['$s']['windows'][$w]['ids'])))")
  rm -rf $Q/run-$n
  $PY -B tools/qwen4_gpu_lock.py --timeout 600 -- caffeinate -i -s -d $PY -B build/r5-checks/launch-any.py $Q/run-$n . -- \
    ./pf --qwen4 $M --tokens $TOK --teacher-forced 511 --no-mtp --context 2048 --logits '{d}/logits.f32' >/dev/null || { echo "RUN $n FAILED"; exit 1; }
  $PY tools/eval/qwen4_r7_quality.py reduce $Q/corpus.json $s $w $Q/$n-bf16.f32 $Q/run-$n/logits.f32 $Q/windows/$n.npz || exit 1
  rm $Q/run-$n/logits.f32; echo "$n done"
done; done
$PY tools/eval/qwen4_r7_quality.py report $Q/corpus.json $Q/windows $Q/report.json
