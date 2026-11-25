# Inkling 2 (inkling2_loop), the experimental looped-model branch: offline tests on a tiny fixture
# with the official checkpoint's schema. No real weights, no GPU.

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

test-ink2: build/ink2/tiny.gguf build/test_ink2_config build/test_loop_schedule build/ink2_tokenize
	@$(PYTHON) -I tests/test_ink2_safetensors.py
	@$(PYTHON) -I tests/test_ink2_formats.py
	@$(PYTHON) -I tests/test_ink2_convert.py
	@build/test_ink2_config build/ink2/tiny.gguf
	@build/test_loop_schedule
	@$(PYTHON) -I tests/test_ink2_reference.py
	@$(PYTHON) -I tests/test_ink2_tokenizer.py
.PHONY: test-ink2
