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
        m5_model_close(&m);
    }
    return 0;
}
