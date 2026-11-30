/* bench METALLIB POS0 T AQ [REPS [STEP]] (STEP > 0: keep the scores, STEP tokens per dispatch): prefill attention of one full layer (24 heads, 8 KV, 128 dims) on random data */
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
static uint64_t seed = 88172645463325252ull;
static float rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (float)(seed % 2001) / 1000.0f - 1.0f; }
static uint32_t cap_of(char **v) { return atoi(v[2]) + atoi(v[3]); }
int main(int argc, char **argv) { @autoreleasepool {
    uint32_t pos0 = atoi(argv[2]), T = atoi(argv[3]), AQ = atoi(argv[4]); int reps = argc > 5 ? atoi(argv[5]) : 3; uint32_t step = argc > 6 ? atoi(argv[6]) : 0; uint32_t keep = step ? (cap_of(argv) + 63) / 64 * 64 : 0, most = step ? (uint32_t)(56623104ul / 24 / step / 64 * 64) : 0; if (keep > most) keep = most;
    enum { H = 24, KV = 8, HD = 128, REL = 16, EXT = 1024 };
    uint32_t cap = pos0 + T; NSError *e = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:AQ == 32 ? @"ink2_attend_mm" : @"ink2_attend_mm64"] error:&e];
    if (!p) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return 1; }
    size_t n[6] = {(size_t)T * H * HD, (size_t)cap * KV * HD, (size_t)cap * KV * HD, (size_t)T * H * REL, 0, (size_t)T * H};
    id<MTLBuffer> b[6];
    for (int i = 0; i < 6; i++) { if (i == 4) continue; b[i] = [dev newBufferWithLength:n[i] * 4 options:0]; float *f = b[i].contents;
        for (size_t j = 0; j < n[i]; j++) f[j] = rnd() * (i == 0 ? 0.3f : 1.0f); }
    b[4] = [dev newBufferWithLength:REL * EXT * 2 options:0];
    for (int j = 0; j < REL * EXT; j++) ((uint16_t *)b[4].contents)[j] = (uint16_t)((rand() & 1) << 15 | (123 + rand() % 4) << 7 | (rand() & 127));
    id<MTLBuffer> out = [dev newBufferWithLength:n[0] * 4 options:0], kept = [dev newBufferWithLength:step ? (size_t)step * H * keep * 4 : 64 options:MTLResourceStorageModePrivate];
    struct { uint32_t heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim, t, t_first, stride; } a = {H, KV, HD, pos0, 1024, 1, cap, EXT, REL, T, 0, keep};
    double best = 1e9, all[32];
    for (int r = 0; r < reps; r++) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        for (int i = 0; i < 6; i++) [enc setBuffer:b[i] offset:0 atIndex:i];
        [enc setBuffer:out offset:0 atIndex:6]; [enc setBuffer:kept offset:0 atIndex:7]; 
        for (a.t_first = 0; a.t_first < T; a.t_first += step ? step : T) {
            uint32_t n = T - a.t_first; if (step && n > step) n = step;
            [enc setBytes:&a length:sizeof a atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(H, (n + AQ - 1) / AQ, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        all[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (all[r] < best) best = all[r];
    }
    uint64_t h = 1469598103934665603ull; const uint32_t *w = out.contents; int bad = 0;
    for (size_t i = 0; i < n[0]; i++) { h = (h ^ w[i]) * 1099511628211ull; bad += !isfinite(((float *)out.contents)[i]); }
    printf("step %4u keep %5u pos0 %u T %u AQ %u: best %.1f ms (", step, keep, pos0, T, AQ, best); for (int r = 0; r < reps; r++) printf("%s%.1f", r ? " " : "", all[r]);
    printf("), bits %016llx, %d not finite, tg memory %lu\n", h, bad, (unsigned long)p.staticThreadgroupMemoryLength);
} return 0; }
