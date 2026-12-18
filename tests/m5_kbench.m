/* m5_kbench GGUF KERNELS: GPU time and effective bandwidth of the decode products on the real
 * weights: every dense Q8_0 matrix of the trunk once (one token's dense reads), the output head,
 * and ten experts of every MoE block (w1 then w2). Each set runs 5 times; the median is printed.
 * M5_KB_ROWS (1-4): token rows of the dense products (a speculative verify step). */
#import <Metal/Metal.h>
#include "m5_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t rows, cols, act, accumulate; float clamp; uint32_t ldx, ldy, pad; } MvArgs;
typedef struct { uint32_t rows, cols, used, slot_base; float clamp; uint32_t act, pad[2]; } ExpArgs;

static double run(id<MTLCommandQueue> q, void (^encode)(id<MTLComputeCommandEncoder>)) {
    double t[5];
    for (int r = 0; r < 5; r++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        t[r] = cb.GPUEndTime - cb.GPUStartTime;
    }
    for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) if (t[j] < t[i]) { double x = t[i]; t[i] = t[j]; t[j] = x; }
    return t[2];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) { fprintf(stderr, "usage: m5_kbench GGUF KERNELS [mv kernel] [expert up] [expert down]\n"); return 2; }
        const char *kmv = argc > 3 ? argv[3] : "m5_mv_q8", *kup = argc > 4 ? argv[4] : "m5_expert_up",
                   *kdown = argc > 5 ? argv[5] : "m5_expert_down";
        M5Model m;
        char err[256];
        if (m5_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *e = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeSafe;
        NSString *src = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&e];
        if (!lib) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return 1; }
        uint32_t rows = getenv("M5_KB_ROWS") ? (uint32_t)atoi(getenv("M5_KB_ROWS")) : 1;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&rows type:MTLDataTypeUInt atIndex:0];
        const uint32_t per_tg = 8;                  /* 4 simdgroups of 2 rows */
        id<MTLFunction> fmv = [lib newFunctionWithName:@(kmv) constantValues:cv error:&e];
        id<MTLComputePipelineState> mv = fmv ? [dev newComputePipelineStateWithFunction:fmv error:&e] : nil;
        id<MTLComputePipelineState> up = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(kup)] error:&e];
        id<MTLComputePipelineState> dn = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(kdown)] error:&e];
        if (!mv || !up || !dn) { fprintf(stderr, "kernel missing\n"); return 1; }
        const M5Config *c = &m.c;
        /* the dense Q8_0 matrices of one decode token, copied into one buffer */
        const M5Mat **mats = malloc(1024 * sizeof *mats);
        size_t nm = 0, bytes = 0;
        for (uint32_t b = 0; b < c->blocks; b++) {
            const M5Block *k = &m.b[b];
            const M5Mat *list[] = {&k->gq, &k->gk, &k->gv, &k->ggate, &k->go, &k->aq, &k->ak, &k->av, &k->ao, &k->ik,
                                   &k->w1, &k->w2, &k->lat_down, &k->lat_up, &k->sh_w1, &k->sh_w2};
            for (size_t i = 0; i < sizeof list / sizeof *list; i++)
                if (list[i]->data && list[i]->type == 8) { mats[nm++] = list[i]; bytes += (size_t)list[i]->rows * list[i]->cols / 32 * 34; }
        }
        id<MTLBuffer> W = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        size_t *off = malloc(nm * sizeof *off), at = 0;
        for (size_t i = 0; i < nm; i++) {
            const size_t n = (size_t)mats[i]->rows * mats[i]->cols / 32 * 34;
            memcpy((uint8_t *)W.contents + at, mats[i]->data, n);
            off[i] = at;
            at += n;
        }
        id<MTLBuffer> X = [dev newBufferWithLength:4 * 16384 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Y = [dev newBufferWithLength:300000 * 4 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 16384; i++) ((float *)X.contents)[i] = (float)((i * 37) % 101) / 101.0f - 0.5f;
        double td = run(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:mv];
            for (size_t i = 0; i < nm; i++) {
                MvArgs a = {mats[i]->rows, mats[i]->cols, 0, 0, 16, 16384, 0, 0};
                [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:X offset:0 atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + per_tg - 1) / per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        printf("dense: %zu matrices, %.2f GB, %.2f ms, %.0f GB/s (%.1f us per dispatch if latency-bound)\n",
               nm, (double)bytes / 1e9, td * 1e3, (double)bytes / td / 1e9, td * 1e6 / (double)nm);
        /* the head */
        const size_t hb = (size_t)c->vocab * c->hidden / 32 * 34;
        id<MTLBuffer> H = [dev newBufferWithBytesNoCopy:(void *)((uintptr_t)m.output.data & ~(uintptr_t)16383)
                                                 length:(hb + ((uintptr_t)m.output.data & 16383) + 16383) & ~(size_t)16383
                                                options:MTLResourceStorageModeShared deallocator:nil];
        const size_t hoff = (uintptr_t)m.output.data & 16383;
        id<MTLBuffer> HY = [dev newBufferWithLength:(size_t)c->vocab * 4 options:MTLResourceStorageModeShared];
        double th = run(q, ^(id<MTLComputeCommandEncoder> enc) {
            MvArgs a = {c->vocab, c->hidden, 0, 0, 16, 16384, 0, 0};
            [enc setComputePipelineState:mv];
            [enc setBuffer:H offset:hoff atIndex:0]; [enc setBuffer:X offset:0 atIndex:1];
            [enc setBuffer:HY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c->vocab + per_tg - 1) / per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        printf("head: %.2f GB, %.2f ms, %.0f GB/s\n", (double)hb / 1e9, th * 1e3, (double)hb / th / 1e9);
        /* ten experts of every MoE block */
        uint32_t nl = 0;
        const M5Block **moe = malloc(64 * sizeof *moe);
        for (uint32_t b = 0; b < c->blocks; b++) if (c->ffn[b] == 'E') moe[nl++] = &m.b[b];
        const size_t b1 = (size_t)moe[0]->ex_w1.rows * moe[0]->ex_w1.cols / 32 * 17, b2 = (size_t)moe[0]->ex_w2.rows * moe[0]->ex_w2.cols / 32 * 17;
        id<MTLBuffer> E1 = [dev newBufferWithLength:b1 * 10 * nl options:MTLResourceStorageModeShared];
        id<MTLBuffer> E2 = [dev newBufferWithLength:b2 * 10 * nl options:MTLResourceStorageModeShared];
        for (uint32_t l = 0; l < nl; l++)
            for (uint32_t j = 0; j < 10; j++) {
                const uint32_t ex = (l * 37 + j * 51) % c->experts;
                memcpy((uint8_t *)E1.contents + (l * 10 + j) * b1, moe[l]->ex_w1.data + ex * b1, b1);
                memcpy((uint8_t *)E2.contents + (l * 10 + j) * b2, moe[l]->ex_w2.data + ex * b2, b2);
            }
        id<MTLBuffer> ids = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> slots = [dev newBufferWithLength:4096 * 4 options:MTLResourceStorageModeShared];
        for (uint32_t i = 0; i < 1024; i++) ((uint32_t *)slots.contents)[i] = i;
        id<MTLBuffer> Hh = [dev newBufferWithLength:10 * 4096 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> wts = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        double te = run(q, ^(id<MTLComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < nl; l++) {
                ExpArgs ua = {moe[0]->ex_w1.rows, moe[0]->ex_w1.cols, 10, l * 10, 16, 1, {0}};
                [enc setComputePipelineState:up];
                [enc setBuffer:E1 offset:0 atIndex:0]; [enc setBuffer:X offset:0 atIndex:1]; [enc setBuffer:Hh offset:0 atIndex:2];
                [enc setBuffer:ids offset:0 atIndex:3]; [enc setBuffer:slots offset:0 atIndex:4]; [enc setBytes:&ua length:sizeof ua atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ua.rows / 4, 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                ExpArgs da = {moe[0]->ex_w2.rows, moe[0]->ex_w2.cols, 10, l * 10, 16, 0, {0}};
                [enc setComputePipelineState:dn];
                [enc setBuffer:E2 offset:0 atIndex:0]; [enc setBuffer:Hh offset:0 atIndex:1]; [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBuffer:ids offset:0 atIndex:3]; [enc setBuffer:slots offset:0 atIndex:4]; [enc setBuffer:wts offset:0 atIndex:5];
                [enc setBytes:&da length:sizeof da atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(da.rows / 16, 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        const double eb = (double)(b1 + b2) * 10 * nl;
        printf("experts: %u blocks x 10, %.2f GB, %.2f ms, %.0f GB/s\n", nl, eb / 1e9, te * 1e3, eb / te / 1e9);
        printf("total of these reads: %.2f ms per token\n", (td + th + te) * 1e3);
        /* M5_KB_PREFILL=T: the prefill kernels for a command of T tokens: every dense Q8_0 matrix as a
         * GEMM (m5_mm_q8), and each MoE block's experts as grouped GEMMs (m5_expert_mm) for T tokens
         * routed to 10 of the first `pool` experts at random. Per token: GPU ms / T. */
        const char *pre = getenv("M5_KB_PREFILL");
        if (pre && atoi(pre) > 0) {
            const uint32_t T = (uint32_t)atoi(pre), U = 10, pool = 512;
            const char *kmm = getenv("M5_KB_MM") ? getenv("M5_KB_MM") : "m5_mm_q8";
            id<MTLComputePipelineState> mm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(kmm)] error:&e];
            if (!mm) { fprintf(stderr, "prefill kernel missing\n"); return 1; }
            typedef struct { uint32_t rows, cols, tokens, act, accumulate; float clamp; uint32_t ldx, ldy; } MmArgs;
            typedef struct { uint32_t rows, cols, groups, used; float clamp; uint32_t act, pad[2]; } GroupArgs;
            id<MTLBuffer> PX = [dev newBufferWithLength:(size_t)T * 16896 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> PY = [dev newBufferWithLength:(size_t)T * 16896 * 4 options:MTLResourceStorageModePrivate];
            double tdm = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:mm];
                for (size_t i = 0; i < nm; i++) {
                    MmArgs a = {mats[i]->rows, mats[i]->cols, T, 0, 0, 16, mats[i]->cols, mats[i]->rows};
                    [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:PX offset:0 atIndex:1];
                    [enc setBuffer:PY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + 31) / 32, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            /* routes: T tokens x U distinct experts of `pool`, grouped by expert; the experts' weights
             * are the first `pool` experts of block 0 (one block's worth, reused for every block) */
            const size_t eb1 = b1, eb2 = b2;
            id<MTLBuffer> PE1 = [dev newBufferWithBytesNoCopy:(void *)((uintptr_t)moe[0]->ex_w1.data & ~(uintptr_t)16383)
                                 length:((size_t)pool * eb1 + ((uintptr_t)moe[0]->ex_w1.data & 16383) + 16383) & ~(size_t)16383
                                 options:MTLResourceStorageModeShared deallocator:nil];
            id<MTLBuffer> PE2 = [dev newBufferWithBytesNoCopy:(void *)((uintptr_t)moe[0]->ex_w2.data & ~(uintptr_t)16383)
                                 length:((size_t)pool * eb2 + ((uintptr_t)moe[0]->ex_w2.data & 16383) + 16383) & ~(size_t)16383
                                 options:MTLResourceStorageModeShared deallocator:nil];
            const size_t o1 = (uintptr_t)moe[0]->ex_w1.data & 16383, o2 = (uintptr_t)moe[0]->ex_w2.data & 16383;
            uint32_t *cnt = calloc(pool, 4), *first = calloc(pool, 4), *fill = calloc(pool, 4);
            uint32_t *route = malloc((size_t)T * U * 4);
            srand(7);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t u = 0; u < U; u++) {
                    uint32_t ex, dup;
                    do { ex = (uint32_t)rand() % pool; dup = 0; for (uint32_t v = 0; v < u; v++) dup |= route[t * U + v] == ex; } while (dup);
                    route[t * U + u] = ex;
                    cnt[ex]++;
                }
            id<MTLBuffer> groups = [dev newBufferWithLength:(size_t)pool * 12 options:MTLResourceStorageModeShared];
            id<MTLBuffer> pairs = [dev newBufferWithLength:(size_t)T * U * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> pw = [dev newBufferWithLength:(size_t)T * U * 4 options:MTLResourceStorageModeShared];
            uint32_t ng = 0, at2 = 0;
            for (uint32_t ex = 0; ex < pool; ex++) {
                if (!cnt[ex]) continue;
                first[ex] = at2;
                ((uint32_t *)groups.contents)[ng * 3] = ex;
                ((uint32_t *)groups.contents)[ng * 3 + 1] = at2;
                ((uint32_t *)groups.contents)[ng * 3 + 2] = cnt[ex];
                at2 += cnt[ex];
                ng++;
            }
            for (uint32_t i = 0; i < T * U; i++) {
                const uint32_t ex = route[i];
                ((uint32_t *)pairs.contents)[first[ex] + fill[ex]++] = i;
                ((float *)pw.contents)[i] = 0.1f;
            }
            id<MTLBuffer> PH = [dev newBufferWithLength:(size_t)T * U * 4096 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> PL = [dev newBufferWithLength:(size_t)T * 768 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> PO = [dev newBufferWithLength:(size_t)T * U * 768 * 4 options:MTLResourceStorageModePrivate];
            printf("prefill T=%u: dense GEMMs %.1f ms (%.3f ms/token)\n", T, tdm * 1e3, tdm * 1e3 / T);
            const uint32_t F = moe[0]->ex_w1.rows, Lt = moe[0]->ex_w2.rows;
            /* the grouped GEMM: tiles of up to 32 pairs of one expert */
            id<MTLComputePipelineState> emm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_expert_mm"] error:&e];
            if (emm) {
                id<MTLBuffer> tiles = [dev newBufferWithLength:(size_t)(ng + T * U / 32 + 1) * 12 options:MTLResourceStorageModeShared];
                uint32_t nt = 0;
                for (uint32_t gi = 0; gi < ng; gi++) {
                    const uint32_t *gg = (const uint32_t *)groups.contents + gi * 3;
                    for (uint32_t at3 = 0; at3 < gg[2]; at3 += 32) {
                        uint32_t *tt = (uint32_t *)tiles.contents + nt * 3;
                        tt[0] = gg[0]; tt[1] = gg[1] + at3; tt[2] = gg[2] - at3 < 32 ? gg[2] - at3 : 32;
                        nt++;
                    }
                }
                double tem = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:emm];
                    for (uint32_t l = 0; l < nl; l++) {
                        GroupArgs ua = {F, Lt, nt, U, 16, 1, {0}};
                        [enc setBuffer:PE1 offset:o1 atIndex:0]; [enc setBuffer:PL offset:0 atIndex:1]; [enc setBuffer:PH offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3]; [enc setBuffer:pairs offset:0 atIndex:4]; [enc setBuffer:pw offset:0 atIndex:5];
                        [enc setBytes:&ua length:sizeof ua atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(F / 32, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        GroupArgs da = {Lt, F, nt, U, 16, 0, {0}};
                        [enc setBuffer:PE2 offset:o2 atIndex:0]; [enc setBuffer:PH offset:0 atIndex:1]; [enc setBuffer:PO offset:0 atIndex:2];
                        [enc setBytes:&da length:sizeof da atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(Lt / 32, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                });
                printf("prefill T=%u: experts as grouped GEMM, %u tiles: %.1f ms (%.3f ms/token)\n", T, nt, tem * 1e3, tem * 1e3 / T);
                /* the Neural Accelerators: dense GEMMs, then the experts as gather + up + down on sorted rows */
                id<MTLComputePipelineState> mmn = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_mm_nax_q8"] error:&e];
                id<MTLComputePipelineState> gat = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_expert_gather"] error:&e];
                id<MTLComputePipelineState> enx = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_expert_nax"] error:&e];
                if (mmn && gat && enx) {
                    double tdn = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:mmn];
                        for (size_t i = 0; i < nm; i++) {
                            MmArgs a = {mats[i]->rows, mats[i]->cols, T, 0, 0, 16, mats[i]->cols, mats[i]->rows};
                            [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:PX offset:0 atIndex:1];
                            [enc setBuffer:PY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    });
                    id<MTLBuffer> XS = [dev newBufferWithLength:(size_t)T * U * 768 * 4 options:MTLResourceStorageModePrivate];
                    double ten = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                        for (uint32_t l = 0; l < nl; l++) {
                            GroupArgs ga = {Lt, Lt, nt, U, 16, 0, {0}};
                            [enc setComputePipelineState:gat];
                            [enc setBuffer:PL offset:0 atIndex:0]; [enc setBuffer:XS offset:0 atIndex:1]; [enc setBuffer:pairs offset:0 atIndex:2];
                            [enc setBytes:&ga length:sizeof ga atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(Lt, T * U, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setComputePipelineState:enx];
                            GroupArgs ua = {F, Lt, nt, U, 16, 1, {0}};
                            [enc setBuffer:PE1 offset:o1 atIndex:0]; [enc setBuffer:XS offset:0 atIndex:1]; [enc setBuffer:PH offset:0 atIndex:2];
                            [enc setBuffer:tiles offset:0 atIndex:3]; [enc setBytes:&ua length:sizeof ua atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(F / 64, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            GroupArgs da = {Lt, F, nt, U, 16, 0, {0}};
                            [enc setBuffer:PE2 offset:o2 atIndex:0]; [enc setBuffer:PH offset:0 atIndex:1]; [enc setBuffer:PO offset:0 atIndex:2];
                            [enc setBytes:&da length:sizeof da atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Lt / 64, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    });
                    printf("prefill T=%u: Neural Accelerators: dense %.1f ms (%.3f ms/token), experts %.1f ms (%.3f ms/token)\n",
                           T, tdn * 1e3, tdn * 1e3 / T, ten * 1e3, ten * 1e3 / T);
                    id<MTLComputePipelineState> mmh = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_mm_naxh_q8"] error:&e];
                    if (mmh) {
                        double tdh = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:mmh];
                            for (size_t i = 0; i < nm; i++) {
                                MmArgs a = {mats[i]->rows, mats[i]->cols, T, 0, 0, 16, mats[i]->cols, mats[i]->rows};
                                [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:PX offset:0 atIndex:1];
                                [enc setBuffer:PY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        });
                        printf("prefill T=%u: Neural Accelerators, half operands: dense %.1f ms (%.3f ms/token)\n", T, tdh * 1e3, tdh * 1e3 / T);
                    }
                    id<MTLComputePipelineState> m128 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_mm_nax128_q8"] error:&e];
                    if (m128) {
                        double td8 = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:m128];
                            for (size_t i = 0; i < nm; i++) {
                                MmArgs a = {mats[i]->rows, mats[i]->cols, T, 0, 0, 16, mats[i]->cols, mats[i]->rows};
                                [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:PX offset:0 atIndex:1];
                                [enc setBuffer:PY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + 63) / 64, (T + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        });
                        printf("prefill T=%u: Neural Accelerators, 128 tokens per tile: dense %.1f ms (%.3f ms/token)\n", T, td8 * 1e3, td8 * 1e3 / T);
                        id<MTLComputePipelineState> n128 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"m5_mm_naxn128_q8"] error:&e];
                        if (n128) {
                            double tn8 = run(q, ^(id<MTLComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:n128];
                                for (size_t i = 0; i < nm; i++) {
                                    MmArgs a = {mats[i]->rows, mats[i]->cols, T, 0, 0, 16, mats[i]->cols, mats[i]->rows};
                                    [enc setBuffer:W offset:off[i] atIndex:0]; [enc setBuffer:PX offset:0 atIndex:1];
                                    [enc setBuffer:PY offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake((mats[i]->rows + 127) / 128, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            });
                            printf("prefill T=%u: Neural Accelerators, 128 rows per tile: dense %.1f ms (%.3f ms/token)\n", T, tn8 * 1e3, tn8 * 1e3 / T);
                        } else fprintf(stderr, "naxn128: %s\n", e.localizedDescription.UTF8String);
                    } else fprintf(stderr, "nax128: %s\n", e.localizedDescription.UTF8String);
                } else fprintf(stderr, "nax kernels missing: %s\n", e.localizedDescription.UTF8String);
            }
            free(cnt); free(first); free(fill); free(route);
        }
        m5_model_close(&m);
    }
    return 0;
}
