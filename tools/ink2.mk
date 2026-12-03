# Inkling 2 (inkling2_loop), the experimental looped-model branch. test-ink2: offline tests on a
# tiny fixture with the official checkpoint's schema (no real weights, no GPU). test-ink2-model:
# the G3 gate of the C CPU forward on the real weights, under the GPU lock.

INK2_CFLAGS := $(CFLAGS) -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc

build/ink2/tiny.gguf: tools/ink2/make_tiny.py tools/ink2/convert.py tools/ink2/fp_formats.py tools/ink2/gguf_write.py tools/ink2/st_reader.py
	@mkdir -p build/ink2
	@$(PYTHON) -I tools/ink2/make_tiny.py build/ink2/tiny --seed 7 > /dev/null
	@$(PYTHON) -I tools/ink2/convert.py build/ink2/tiny $@ --verify full > /dev/null

build/ink2/tiny.dspark: build/ink2/tiny.gguf tools/ink2/convert_dspark.py
	@$(PYTHON) -I tools/ink2/convert_dspark.py build/ink2/tiny $@ > /dev/null

build/test_ink2_dspark_open: tests/test_ink2_dspark_open.c src/ink2_dspark.c src/ink2_dspark.h src/ink2_config.c src/ink2_config.h src/loop_schedule.c src/loop_schedule.h src/gguf.c src/gguf_reader.c src/gguf.h src/common.c src/common.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/test_ink2_dspark_open.c src/ink2_dspark.c src/ink2_config.c src/loop_schedule.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS)

build/test_ink2_config: tests/test_ink2_config.c src/ink2_config.c src/ink2_config.h src/gguf.c src/gguf_reader.c src/gguf.h src/common.c src/common.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/test_ink2_config.c src/ink2_config.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS)

build/ink2_f8_round: tests/ink2_f8_round.c src/ink2_f8.c src/ink2_f8.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/ink2_f8_round.c src/ink2_f8.c $(LDFLAGS)

build/test_loop_schedule: tests/test_loop_schedule.c src/loop_schedule.c src/loop_schedule.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/test_loop_schedule.c src/loop_schedule.c $(LDFLAGS)

build/ink2_tokenize: tests/ink2_tokenize.c src/ink2_tokenizer.c src/ink2_tokenizer.h src/ink2_unicode.c src/ink2_unicode.h src/qwen4_bpe.c src/gguf.c src/gguf_reader.c src/common.c
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/ink2_tokenize.c src/ink2_tokenizer.c src/ink2_unicode.c src/qwen4_bpe.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS)

INK2_FORWARD_SRC := tests/ink2_forward.c src/ink2_model.c src/ink2_cpu.c src/ink2_ops.c src/ink2_config.c src/loop_schedule.c src/ink2_gpu.m src/ink2_pack.c src/ink2_f8.c src/gpu_weights.m src/gguf.c src/gguf_plan.c src/gguf_reader.c src/common.c
INK2_FORWARD_HDR := src/ink2_model.h src/ink2_ops.h src/ink2_config.h src/loop_schedule.h src/ink2_gpu.h src/ink2_gpu_internal.h src/ink2_pack.h src/ink2_f8.h src/gguf.h src/common.h

build/ink2_forward_asan: $(INK2_FORWARD_SRC) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -fobjc-arc -o $@ $(INK2_FORWARD_SRC) $(LDFLAGS) $(FRAMEWORKS)

# the same driver without sanitizers, fast enough for real-weight goldens
build/ink2_forward: $(INK2_FORWARD_SRC) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -Werror -fobjc-arc -Isrc -o $@ $(INK2_FORWARD_SRC) $(LDFLAGS) $(FRAMEWORKS)

# Metal: a library of its own, so the qwen4 kernels (picoforge.metallib) stay untouched
build/ink2/ink2.metallib: src/ink2.metal
	@mkdir -p build/ink2
	xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math -ffp-contract=off -c $< -o build/ink2/ink2.air
	xcrun -sdk macosx metallib build/ink2/ink2.air -o $@

# pf loads the Inkling kernels from build/ink2/ink2.metallib
pf pf-bench: build/ink2/ink2.metallib

INK2_GPU_SRC := src/ink2_pack.c src/ink2_f8.c src/ink2_model.c src/ink2_cpu.c src/ink2_ops.c src/ink2_config.c src/loop_schedule.c src/gpu_weights.m src/gguf.c src/gguf_plan.c src/gguf_reader.c src/common.c

INK2_DSPARK_SRC := tests/ink2_dspark_run.c src/ink2_dspark.c src/ink2_dspark_gpu.m src/ink2_gpu.m
build/ink2_dspark_asan: $(INK2_DSPARK_SRC) src/ink2_dspark.h src/ink2_dspark_gpu.h $(filter-out tests/%,$(INK2_FORWARD_SRC)) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -fobjc-arc -o $@ $(INK2_DSPARK_SRC) $(filter-out tests/% src/ink2_gpu.m,$(INK2_FORWARD_SRC)) $(LDFLAGS) $(FRAMEWORKS)

INK2_SPEC_SRC := tests/test_ink2_spec.c src/ink2_spec.c src/qwen4_sample.c src/ink2_dspark.c src/ink2_dspark_gpu.m
build/test_ink2_spec: $(INK2_SPEC_SRC) src/ink2_spec.h src/ink2_dspark.h src/ink2_dspark_gpu.h src/qwen4_sample.h $(filter-out tests/%,$(INK2_FORWARD_SRC)) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -fobjc-arc -o $@ $(INK2_SPEC_SRC) $(filter-out tests/%,$(INK2_FORWARD_SRC)) $(LDFLAGS) $(FRAMEWORKS)

build/ink2_dspark: $(INK2_DSPARK_SRC) src/ink2_dspark.h src/ink2_dspark_gpu.h $(filter-out tests/%,$(INK2_FORWARD_SRC)) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -Werror -fobjc-arc -Isrc -o $@ $(INK2_DSPARK_SRC) $(filter-out tests/% src/ink2_gpu.m,$(INK2_FORWARD_SRC)) $(LDFLAGS) $(FRAMEWORKS)

build/test_ink2_gpu_ops: tests/test_ink2_gpu_ops.m $(INK2_GPU_SRC) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -fobjc-arc -o $@ tests/test_ink2_gpu_ops.m $(INK2_GPU_SRC) $(LDFLAGS) $(FRAMEWORKS)

test-ink2: build/ink2_f8_round build/ink2/tiny.gguf build/ink2/tiny.dspark build/test_ink2_dspark_open build/ink2_dspark_asan build/test_ink2_spec build/test_ink2_config build/test_loop_schedule build/ink2_tokenize build/ink2_forward_asan build/ink2/ink2.metallib build/test_ink2_gpu_ops pf pf-server
	@$(PYTHON) -I tests/test_ink2_safetensors.py
	@$(PYTHON) -I tests/test_ink2_formats.py
	@$(PYTHON) -I tests/test_ink2_f8.py
	@$(PYTHON) -I tests/test_ink2_convert.py
	@build/test_ink2_config build/ink2/tiny.gguf
	@build/test_ink2_dspark_open build/ink2/tiny.gguf build/ink2/tiny.dspark
	@build/test_loop_schedule
	@$(PYTHON) -I tests/test_ink2_reference.py
	@$(PYTHON) -I tests/test_ink2_dspark.py
	@$(PYTHON) -I tests/test_ink2_tokenizer.py
	@$(PYTHON) -I tests/test_ink2_forward.py
	@$(QW4_LOCK) build/test_ink2_gpu_ops build/ink2/tiny.gguf build/ink2/ink2.metallib > /dev/null
	@$(QW4_LOCK) build/test_ink2_spec build/ink2/tiny.gguf build/ink2/ink2.metallib > /dev/null
	@for d in 0 3 auto ""; do \
		$(QW4_LOCK) env PICOFORGE_INK2_DRAFT=$$d $(PYTHON) -I tests/test_ink2_chat.py && \
		$(QW4_LOCK) env PICOFORGE_INK2_DRAFT=$$d $(PYTHON) -I tests/test_ink2_server.py || exit 1; \
	done

test-ink2-model: build/ink2_forward build/ink2/ink2.metallib build/test_ink2_gpu_ops build/ink2_forward_asan pf pf-server
	$(QW4_LOCK) env INK2_REAL=1 $(PYTHON) -I tests/test_ink2_forward.py RealG3Tests -v
	$(QW4_LOCK) env INK2_REAL=1 $(PYTHON) -I tests/test_ink2_forward.py RealDense8Tests -v
	$(QW4_LOCK) build/test_ink2_gpu_ops models/Inkling-2-Mini/Inkling-2-Mini.gguf build/ink2/ink2.metallib
	$(QW4_LOCK) env INK2_REAL=1 $(PYTHON) -I tests/test_ink2_server.py InklingServerTests -v
	$(QW4_LOCK) env INK2_REAL=1 $(PYTHON) -I tests/test_ink2_chat.py RealChatTests -v
.PHONY: test-ink2 test-ink2-model
