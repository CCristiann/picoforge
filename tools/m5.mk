# Mistral 5 Nano (nemochonk): the m5 engine. m5_cpu runs the C CPU forward on token ids
# (compared with tools/oracle/m5_reference.py by tools/m5/check_cpu.py).

M5_CFLAGS := $(CFLAGS) -Werror -g -Isrc
M5_CPU_SRC := tests/m5_cpu.c src/m5_model.c src/m5_cpu.c src/gguf.c src/gguf_reader.c src/common.c

build/m5_cpu: $(M5_CPU_SRC) src/m5_model.h src/gguf.h src/common.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -O3 -o $@ $(M5_CPU_SRC) $(LDFLAGS)

# Metal: a library of its own (build/m5/m5.metallib), like Inkling's.
build/m5/m5.metallib: src/m5.metal
	@mkdir -p build/m5
	xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math -ffp-contract=off -c $< -o build/m5/m5.air
	xcrun -sdk macosx metallib build/m5/m5.air -o $@

M5_GPU_SRC := tests/m5_gpu.c src/m5_model.c src/m5_gpu.m src/m5_pool.c src/gguf.c src/gguf_reader.c src/common.c
build/m5_gpu: $(M5_GPU_SRC) src/m5_model.h src/m5_gpu.h src/m5_pool.h src/gguf.h src/common.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -fobjc-arc -O2 -o $@ $(M5_GPU_SRC) $(LDFLAGS) $(FRAMEWORKS)

M5_TOK_SRC := tests/m5_tokenize.c src/m5_tokenizer.c src/ink2_unicode.c src/qwen4_bpe.c src/gguf.c src/gguf_reader.c src/common.c
build/m5_tokenize: $(M5_TOK_SRC) src/m5_tokenizer.h src/ink2_unicode.h src/qwen4_text_internal.h src/gguf.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -o $@ $(M5_TOK_SRC) $(LDFLAGS)

build/m5_kbench: tests/m5_kbench.m src/m5_model.c src/gguf.c src/gguf_reader.c src/common.c src/m5_model.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -fobjc-arc -O2 -o $@ tests/m5_kbench.m src/m5_model.c src/gguf.c src/gguf_reader.c src/common.c $(LDFLAGS) $(FRAMEWORKS)

# Speculative decoding: the multi-row step and its rollback against one-by-one decoding.
M5_SPEC_SRC := tests/m5_spec.c src/m5_model.c src/m5_gpu.m src/m5_pool.c src/gguf.c src/gguf_reader.c src/common.c
build/m5_spec: $(M5_SPEC_SRC) src/m5_model.h src/m5_gpu.h src/m5_pool.h src/gguf.h src/common.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -fobjc-arc -O2 -o $@ $(M5_SPEC_SRC) $(LDFLAGS) $(FRAMEWORKS)
M5_MTP_SRC := tests/m5_mtp.c src/m5_model.c src/m5_gpu.m src/m5_pool.c src/gguf.c src/gguf_reader.c src/common.c
build/m5_mtp: $(M5_MTP_SRC) src/m5_model.h src/m5_gpu.h src/m5_pool.h src/gguf.h src/common.h
	@mkdir -p build
	$(CC) $(M5_CFLAGS) -fobjc-arc -O2 -o $@ $(M5_MTP_SRC) $(LDFLAGS) $(FRAMEWORKS)
