# Inkling 2 (inkling2_loop), the experimental looped-model branch. test-ink2: offline tests on a
# tiny fixture with the official checkpoint's schema (no real weights, no GPU). test-ink2-model:
# the G3 gate of the C CPU forward on the real weights, under the GPU lock.

INK2_CFLAGS := $(CFLAGS) -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc

build/ink2/tiny.gguf: tools/ink2/make_tiny.py tools/ink2/convert.py tools/ink2/fp_formats.py tools/ink2/gguf_write.py tools/ink2/st_reader.py
	@mkdir -p build/ink2
	@$(PYTHON) -I tools/ink2/make_tiny.py build/ink2/tiny --seed 7 > /dev/null
	@$(PYTHON) -I tools/ink2/convert.py build/ink2/tiny $@ --verify full > /dev/null

build/test_ink2_config: tests/test_ink2_config.c src/ink2_config.c src/ink2_config.h src/gguf.c src/gguf_reader.c src/gguf.h src/common.c src/common.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/test_ink2_config.c src/ink2_config.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS)

build/test_loop_schedule: tests/test_loop_schedule.c src/loop_schedule.c src/loop_schedule.h
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/test_loop_schedule.c src/loop_schedule.c $(LDFLAGS)

build/ink2_tokenize: tests/ink2_tokenize.c src/ink2_tokenizer.c src/ink2_tokenizer.h src/ink2_unicode.c src/ink2_unicode.h src/qwen4_bpe.c src/gguf.c src/gguf_reader.c src/common.c
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ tests/ink2_tokenize.c src/ink2_tokenizer.c src/ink2_unicode.c src/qwen4_bpe.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS)

INK2_FORWARD_SRC := tests/ink2_forward.c src/ink2_model.c src/ink2_cpu.c src/ink2_ops.c src/ink2_config.c src/loop_schedule.c src/gguf.c src/gguf_reader.c src/common.c
INK2_FORWARD_HDR := src/ink2_model.h src/ink2_ops.h src/ink2_config.h src/loop_schedule.h src/gguf.h src/common.h

build/ink2_forward_asan: $(INK2_FORWARD_SRC) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(INK2_CFLAGS) -o $@ $(INK2_FORWARD_SRC) $(LDFLAGS)

# the same driver without sanitizers, fast enough for real-weight goldens
build/ink2_forward: $(INK2_FORWARD_SRC) $(INK2_FORWARD_HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -Werror -Isrc -o $@ $(INK2_FORWARD_SRC) $(LDFLAGS)

test-ink2: build/ink2/tiny.gguf build/test_ink2_config build/test_loop_schedule build/ink2_tokenize build/ink2_forward_asan
	@$(PYTHON) -I tests/test_ink2_safetensors.py
	@$(PYTHON) -I tests/test_ink2_formats.py
	@$(PYTHON) -I tests/test_ink2_convert.py
	@build/test_ink2_config build/ink2/tiny.gguf
	@build/test_loop_schedule
	@$(PYTHON) -I tests/test_ink2_reference.py
	@$(PYTHON) -I tests/test_ink2_tokenizer.py
	@$(PYTHON) -I tests/test_ink2_forward.py

test-ink2-model: build/ink2_forward
	$(QW4_LOCK) env INK2_REAL=1 $(PYTHON) -I tests/test_ink2_forward.py RealG3Tests -v
.PHONY: test-ink2 test-ink2-model
