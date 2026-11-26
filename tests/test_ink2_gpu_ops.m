/* Metal kernels of the Inkling 2 decode against the C CPU ops (which passed G3).
 *   test_ink2_gpu_ops MODEL.gguf ink2.metallib
 * Dense matvecs (BF16) and routed experts (NVFP4 and MXFP8 layers) on the model's own weights,
 * random inputs; only the summation order differs, so the bound is a relative 1e-5. */
#import <Metal/Metal.h>
#include "ink2_model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint32_t rows, cols, type; } MatArgs;
typedef struct { uint32_t type, rows, cols, k; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertArgs;
typedef struct { uint32_t t, n, k, wtype, x_stride, y_stride; } GemmArgs;

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static GpuWeightStore *store;
static int failures;

static id<MTLBuffer> weight(const char *name, NSUInteger *offset) {
    const GgufBinding *b = gpu_weights_find(store, name);
    if (!b) { fprintf(stderr, "no binding for %s\n", name); exit(1); }
    *offset = b->offset;
    return (__bridge id<MTLBuffer>)gpu_weights_buffer(store, b);
}

static id<MTLBuffer> floats(const float *src, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n * sizeof(float));
    return b;
}

static void report(const char *what, const float *gpu, const float *cpu, size_t n) {
    float err = 0, scale = 0;
    for (size_t i = 0; i < n; i++) { err = fmaxf(err, fabsf(gpu[i] - cpu[i])); scale = fmaxf(scale, fabsf(cpu[i])); }
    float rel = err / fmaxf(scale, 1e-30f);
    int ok = rel < 1e-5f && isfinite(err);
    printf("%-44s max |gpu - cpu| %.3e, relative %.3e %s\n", what, err, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}

static void run(id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>), MTLSize grid, NSUInteger threads) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    bind(enc);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "command buffer: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) { fprintf(stderr, "usage: %s MODEL.gguf ink2.metallib\n", argv[0]); return 2; }
        Ink2Model m;
        char err[256];
        if (ink2_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&e];
        if (!lib) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_matvec"] error:&e];
        id<MTLComputePipelineState> pg = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_expert_gate_up"] error:&e];
        id<MTLComputePipelineState> pd = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_expert_down"] error:&e];
        id<MTLComputePipelineState> pgemm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_gemm"] error:&e];
        if (!pm || !pg || !pd || !pgemm) { fprintf(stderr, "pipelines: %s\n", e.localizedDescription.UTF8String); return 1; }
        store = gpu_weights_open((__bridge void *)dev, &m.g, 0);
        const Ink2Config *c = &m.c;
        uint32_t H = c->hidden, F = c->ffn, K = c->top_k;
        srand(1);
        float *x = malloc(H * 4 * sizeof *x), *cpu = malloc((size_t)c->vocab * sizeof *cpu);
        for (uint32_t i = 0; i < H * 4; i++) x[i] = (float)(rand() % 20001) / 10000.0f - 1.0f;
        uint32_t layers[3] = {0, 0, c->layers - 1};
        for (uint32_t i = 0; i < c->layers; i++) if (c->full[i]) { layers[1] = i; break; }
        for (int li = 0; li < 3; li++) {
            uint32_t i = layers[li];
            const Ink2Layer *y = &m.layer[i];
            struct { const char *suffix; const Ink2Mat *w; const float *in; } mats[] = {
                {"attn_q.weight", &y->q, x}, {"attn_output.weight", &y->o, x}, {"ffn_gate_inp.weight", &y->router, x}};
            /* prefill GEMM: T = 37 rows of x (partial tiles), the same matrices plus a K = rank one */
            const uint32_t T = 37;
            const Ink2Mat *rank_mat = c->loop_rank && i >= c->loop_start && i < c->loop_end ? &y->ctrl_forget[0] : NULL;
            struct { const char *name; const Ink2Mat *w; } gm[4] = {{"attn_q.weight", &y->q}, {"attn_output.weight", &y->o},
                {"attn_sink_proj.weight", &y->sink}, {"loop_q_ctrl_forget.weight", rank_mat}};
            for (int k = 0; k < 4; k++) {
                if (!gm[k].w) continue;
                char name[96], what[96];
                snprintf(name, sizeof name, "blk.%u.%s", i, gm[k].name);
                NSUInteger off;
                id<MTLBuffer> wb = weight(name, &off);
                uint32_t N = gm[k].w->rows, Kd = gm[k].w->cols;
                float *xt = malloc((size_t)T * Kd * sizeof *xt), *want = malloc((size_t)T * N * sizeof *want);
                for (size_t q = 0; q < (size_t)T * Kd; q++) xt[q] = (float)(rand() % 20001) / 10000.0f - 1.0f;
                for (uint32_t t = 0; t < T; t++) ink2_matvec(gm[k].w, xt + (size_t)t * Kd, want + (size_t)t * N);
                id<MTLBuffer> xb = floats(xt, (size_t)T * Kd), yb = floats(NULL, (size_t)T * N);
                GemmArgs ga = {T, N, Kd, gm[k].w->type, Kd, N};
                run(pgemm, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:wb offset:off atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof ga atIndex:3];
                }, MTLSizeMake((N + 63) / 64, (T + 31) / 32, 1), 128);
                snprintf(what, sizeof what, "gemm T=%u %s", T, name);
                report(what, yb.contents, want, (size_t)T * N);
                free(xt); free(want);
            }
            for (int k = 0; k < 3; k++) {
                char name[96], what[96];
                snprintf(name, sizeof name, "blk.%u.%s", i, mats[k].suffix);
                NSUInteger off;
                id<MTLBuffer> wb = weight(name, &off);
                id<MTLBuffer> xb = floats(mats[k].in, mats[k].w->cols), yb = floats(NULL, mats[k].w->rows);
                MatArgs a = {mats[k].w->rows, mats[k].w->cols, mats[k].w->type};
                run(pm, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:wb offset:off atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                }, MTLSizeMake(a.rows, 1, 1), 32);
                ink2_matvec(mats[k].w, mats[k].in, cpu);
                snprintf(what, sizeof what, "matvec %s", name);
                report(what, yb.contents, cpu, a.rows);
            }
            /* experts: the first K ids spread over the expert range, router weights 1/K */
            int ids[64];
            float wts[64];
            for (uint32_t k = 0; k < K; k++) { ids[k] = (int)((k * 37u + i) % c->experts); wts[k] = 1.0f / (float)K; }
            char gname[96], dname[96], what[96];
            snprintf(gname, sizeof gname, "blk.%u.ffn_gate_up_exps.weight", i);
            snprintf(dname, sizeof dname, "blk.%u.ffn_down_exps.weight", i);
            NSUInteger goff, doff, foff = 0, fdoff = 0;
            id<MTLBuffer> gw = weight(gname, &goff), dw = weight(dname, &doff), gf = nil, df = nil;
            if (y->gate_up.type == INK2_NVFP4) {
                snprintf(gname, sizeof gname, "blk.%u.ffn_gate_up_exps.scale", i);
                snprintf(dname, sizeof dname, "blk.%u.ffn_down_exps.scale", i);
                gf = weight(gname, &foff); df = weight(dname, &fdoff);
            }
            id<MTLBuffer> idb = [dev newBufferWithBytes:ids length:K * sizeof(int) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wtb = floats(wts, K), xb = floats(x, H), actb = floats(NULL, (size_t)K * F), outb = floats(NULL, H);
            uint64_t gbytes = (uint64_t)2 * F * (y->gate_up.type == INK2_NVFP4 ? H / 64 * 36 : H / 32 * 33);
            uint64_t dbytes = (uint64_t)H * (y->down.type == INK2_NVFP4 ? F / 64 * 36 : F / 32 * 33);
            ExpertArgs ga = {y->gate_up.type, 2 * F, H, K, gbytes, c->gate_softcap, c->up_softcap};
            ExpertArgs da = {y->down.type, H, F, K, dbytes, c->gate_softcap, c->up_softcap};
            run(pg, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:gw offset:goff atIndex:0]; [enc setBuffer:(gf ? gf : gw) offset:(gf ? foff : 0) atIndex:1];
                [enc setBuffer:idb offset:0 atIndex:2]; [enc setBuffer:xb offset:0 atIndex:3];
                [enc setBuffer:actb offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof ga atIndex:5];
            }, MTLSizeMake(F, K, 1), 32);
            run(pd, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:dw offset:doff atIndex:0]; [enc setBuffer:(df ? df : dw) offset:(df ? fdoff : 0) atIndex:1];
                [enc setBuffer:idb offset:0 atIndex:2]; [enc setBuffer:actb offset:0 atIndex:3];
                [enc setBuffer:wtb offset:0 atIndex:4]; [enc setBuffer:outb offset:0 atIndex:5];
                [enc setBytes:&da length:sizeof da atIndex:6];
            }, MTLSizeMake(H, 1, 1), 32);
            float *gu = malloc(2 * F * sizeof *gu), *act = malloc((size_t)K * F * sizeof *act), *ey = malloc(H * sizeof *ey);
            memset(cpu, 0, H * sizeof *cpu);
            for (uint32_t k = 0; k < K; k++) {
                ink2_expert_matvec(&y->gate_up, (uint32_t)ids[k], x, gu);
                for (uint32_t j = 0; j < F; j++) {
                    float g = gu[j], u = gu[F + j];
                    act[(size_t)k * F + j] = ink2_softcap(g, c->gate_softcap) * ink2_sigmoid(g) * ink2_softcap(u, c->up_softcap);
                }
                ink2_expert_matvec(&y->down, (uint32_t)ids[k], act + (size_t)k * F, ey);
                for (uint32_t r = 0; r < H; r++) cpu[r] += wts[k] * ey[r];
            }
            snprintf(what, sizeof what, "experts gate_up layer %u (%s)", i, y->gate_up.type == INK2_NVFP4 ? "NVFP4" : "MXFP8");
            report(what, actb.contents, act, (size_t)K * F);
            snprintf(what, sizeof what, "experts down layer %u", i);
            report(what, outb.contents, cpu, H);
            free(gu); free(act); free(ey);
        }
        gpu_weights_close(store);
        ink2_model_close(&m);
        free(x); free(cpu);
        if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
        printf("test_ink2_gpu_ops: ok\n");
    }
    return 0;
}
