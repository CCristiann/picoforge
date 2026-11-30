#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
typedef struct { uint32_t rows, cols, type; } MatArgs;
static int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
int main(int argc, char **argv) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue]; NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
    __unused id<MTLComputePipelineState> p8 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_matvec8"] error:&e];
    id<MTLComputePipelineState> p12 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ink2_matvec12"] error:&e];
    if (!p8 || !p12) { NSLog(@"%@", e); return 1; }
    const size_t R = 400000, C = 2304, N = R * C;
    MTLResourceOptions o = MTLResourceStorageModeShared;
    id<MTLBuffer> w = [dev newBufferWithLength:N * 2 options:o], hd = [dev newBufferWithLength:N / 32 options:o], dt = [dev newBufferWithLength:N / 8 * 12 options:o];
    id<MTLBuffer> x = [dev newBufferWithLength:C * 4 options:o], y8 = [dev newBufferWithLength:R * 4 options:o], y12 = [dev newBufferWithLength:R * 4 options:o];
    uint16_t *W = w.contents; uint8_t *H = hd.contents; uint32_t *D = dt.contents; float *X = x.contents;
    for (size_t i = 0; i < C; i++) X[i] = (float)drand48() - 0.5f;
    __block _Atomic size_t raw = 0; _Atomic size_t *rawp = &raw;
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    dispatch_apply(R, DISPATCH_APPLY_AUTO, ^(size_t r) {          /* normal weights, as the real ones */
        unsigned short s[3] = {(unsigned short)r, (unsigned short)(r >> 16), 7};
        for (size_t c = 0; c < C; c++) {
            float v = (float)(0.02 * sqrt(-2 * log(1 - erand48(s))) * cos(6.283185307 * erand48(s)));
            uint32_t b; memcpy(&b, &v, 4); W[r * C + c] = (uint16_t)(b >> 16);
        }
    });
    CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
    dispatch_apply(R, DISPATCH_APPLY_AUTO, ^(size_t r) {
        for (size_t b = 0; b < C / 32; b++) {
            const uint16_t *v = W + r * C + b * 32; uint32_t mx = 0, mn = 255;
            for (int i = 0; i < 32; i++) { uint32_t ex = (v[i] >> 7) & 255; mx = ex > mx ? ex : mx; mn = ex < mn ? ex : mn; }
            int ok = mn > 0 && mx - mn <= 15;
            H[r * (C / 32) + b] = ok ? (uint8_t)mx : 0;
            if (!ok) { atomic_fetch_add_explicit(rawp, 1, memory_order_relaxed); continue; }
            for (int g = 0; g < 4; g++) {
                uint32_t *d = D + ((r * C + b * 32) / 8 + (size_t)g) * 3; d[0] = d[1] = d[2] = 0;
                for (int i = 0; i < 8; i++) {
                    uint16_t u = v[g * 8 + i];
                    d[i / 4] |= (uint32_t)(((u >> 8) & 0x80) | (u & 0x7F)) << (8 * (i % 4));
                    d[2] |= (mx - ((u >> 7) & 255)) << (4 * i);
                }
            }
        }
    });
    CFAbsoluteTime t2 = CFAbsoluteTimeGetCurrent();
    printf("weights %.2f GB, packed %.2f GB (%.1f%%); generate %.1f s, pack %.2f s; raw blocks %.3f%%\n", N * 2 / 1e9, (N / 8 * 12 + N / 32) / 1e9,
           100.0 * (N / 8 * 12 + N / 32) / (N * 2), t1 - t0, t2 - t1, 100.0 * raw / (N / 32));
    enum { REP = 15, MAXN = 8 }; const int Ns[] = {1, 2, 3, 4, 6, 8}; enum { KINDS = 6 };
    MatArgs a = {(uint32_t)R, (uint32_t)C, 30};
    id<MTLBuffer> xs = [dev newBufferWithLength:MAXN * C * 4 options:o], ys = [dev newBufferWithLength:MAXN * R * 4 options:o], y1 = [dev newBufferWithLength:R * 4 options:o];
    float *XS = xs.contents; for (size_t i = 0; i < MAXN * C; i++) XS[i] = (float)drand48() - 0.5f;
    __strong id<MTLComputePipelineState> *ps = (__strong id<MTLComputePipelineState> *)calloc(KINDS, sizeof(id));
    for (int k = 0; k < KINDS; k++) {
        NSString *n = Ns[k] == 1 ? @"ink2_matvec12" : [NSString stringWithFormat:@"ink2_matvec12_%d", Ns[k]];
        ps[k] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e]; if (!ps[k]) { NSLog(@"%@ %@", n, e); return 1; }
        printf("%s: max %lu threads per threadgroup\n", n.UTF8String, (unsigned long)ps[k].maxTotalThreadsPerThreadgroup);
    }
    double (*t)[REP] = calloc(KINDS, sizeof *t);
    double (^go)(int, NSUInteger, id<MTLBuffer>) = ^(int k, NSUInteger xoff, id<MTLBuffer> out) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:ps[k]]; [en setBuffer:hd offset:0 atIndex:0]; [en setBuffer:dt offset:0 atIndex:1]; [en setBuffer:w offset:0 atIndex:2];
        [en setBuffer:xs offset:xoff atIndex:3]; [en setBuffer:out offset:0 atIndex:4]; [en setBytes:&a length:sizeof a atIndex:5];
        [en dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; };
    for (int i = -2; i < REP; i++) for (int j = 0; j < KINDS; j++) { int k = i & 1 ? KINDS - 1 - j : j; double ms = go(k, 0, ys); if (i >= 0) t[k][i] = ms; }
    for (int k = 0; k < KINDS; k++) {
        size_t diff = 0; go(k, 0, ys);
        for (int n = 0; n < Ns[k]; n++) { go(0, (NSUInteger)n * C * 4, y1); diff += memcmp((char *)ys.contents + (size_t)n * R * 4, y1.contents, R * 4) != 0; }
        qsort(t[k], REP, 8, cmp);
        printf("N %d: median %6.2f ms, %.2fx one token, %.2f ms per token; %s\n", Ns[k], t[k][REP / 2], t[k][REP / 2] / t[0][REP / 2], t[k][REP / 2] / Ns[k], diff ? "DIFFERENT" : "same bits as one token at a time");
    }
} return 0; }
