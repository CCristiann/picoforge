/* Conservative FP32 stages. No half cache, fast math or per-tile normalization. */
#include <metal_stdlib>
using namespace metal;
#include "qwen4_attention_internal.h"
static void fail(device atomic_uint *e, uint bit) {
    atomic_fetch_or_explicit(e,bit,memory_order_relaxed);
}
kernel void qw4d_rope_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    constant float *frequencies [[buffer(8)]],
    uint h [[thread_position_in_grid]]) {
    for (uint d=0;d<a.d;++d) {
        float value=x[h*a.d+d];
        if (!isfinite(value)) { fail(error,1); return; }
        if (d<a.r) {
            uint i=d%(a.r/2); float frequency=frequencies[i];
            float angle=float(a.pos)*frequency;
            float other=x[h*a.d+(d<a.r/2 ? d+a.r/2 : d-a.r/2)];
            value=value*cos(angle)+(d<a.r/2 ? -other : other)*sin(angle);
        }
        if (!isfinite(value)) { fail(error,1); return; }
        y[h*a.d+d]=value;
    }
}
static inline void pool(device const float *x, device float *y, constant QW4DGpuArgs &a,
    device atomic_uint *error, uint d) {
    float sum=0;
    for (uint t=0;t<a.n;++t) {
        float x0=x[t*a.d+d]; if (!isfinite(x0)) { fail(error,1); return; } sum+=x0;
    }
    float v=sum/float(a.n); if (!isfinite(v)) { fail(error,1); return; } y[d]=v;
}
kernel void qw4d_pool_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint d [[thread_position_in_grid]]) {
    pool(x,y,a,error,d);
}
kernel void qw4d_scores_gpu(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device float *out [[buffer(2)]], constant QW4DGpuArgs &a [[buffer(6)]],
    device atomic_uint *error [[buffer(7)]], uint b [[thread_position_in_grid]]) {
    float score=0;
    for (uint h=0;h<a.h;++h) {
        float dot=0;
        for (uint d=0;d<a.d;++d) {
            float x=q[h*a.d+d],y=k[b*a.d+d];
            if (!isfinite(x)||!isfinite(y)) { fail(error,1); return; } dot+=x*y;
        }
        if (!isfinite(dot)) { fail(error,1); return; } score+=max(0.0f,dot);
    }
    if (!isfinite(score)) { fail(error,1); return; } out[b]=score;
}
kernel void qw4d_attend_scalar_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint h [[thread_position_in_grid]]) {
    for (uint i=0;i<a.m;++i)
        if (ids[i]>=a.n || (i && ids[i]<=ids[i-1])) { fail(error,2); return; }
    float acc[256],logits[16],maximum=-INFINITY,denominator=0;
    for (uint d=0;d<a.d;++d) {
        float x=q[h*a.d+d],g=gate[h*a.d+d];
        if (!isfinite(x)||!isfinite(g)) { fail(error,1); return; }
        if (g<0 || g>1) { fail(error,2); return; } acc[d]=0;
    }
    float scale=1.0f/sqrt(float(a.d));
    for (uint base=0;base<a.m;base+=16) {
        uint tile=min(16u,a.m-base); float next=maximum;
        for (uint i=0;i<tile;++i) {
            uint at=(ids[base+i]*a.j+h/(a.h/a.j))*a.d; float dot=0;
            for (uint d=0;d<a.d;++d) {
                float key=k[at+d]; if (!isfinite(key)) { fail(error,1); return; }
                dot+=q[h*a.d+d]*key;
            }
            logits[i]=dot*scale;
            if (!isfinite(logits[i])) { fail(error,1); return; } next=max(next,logits[i]);
        }
        float rescale=denominator==0 ? 0 : exp(maximum-next);
        denominator*=rescale;
        for (uint d=0;d<a.d;++d) acc[d]*=rescale;
        for (uint i=0;i<tile;++i) {
            float weight=exp(logits[i]-next); denominator+=weight;
            uint at=(ids[base+i]*a.j+h/(a.h/a.j))*a.d;
            for (uint d=0;d<a.d;++d) {
                float value=v[at+d]; if (!isfinite(value)) { fail(error,1); return; }
                acc[d]+=weight*value;
            }
        }
        maximum=next;
    }
    if (!isfinite(denominator)||denominator<=0) { fail(error,1); return; }
    for (uint d=0;d<a.d;++d) {
        float y=acc[d]/denominator*gate[h*a.d+d];
        if (!isfinite(y)) { fail(error,1); return; } out[h*a.d+d]=y;
    }
}
/* One threadgroup per head, one accumulator per feature. Products and the 16 dots are
 * parallel; each dot is summed in the original increasing-d order. Online
 * softmax tiles, denominator and per-feature accumulation retain that exact
 * FP32 order. No narrowing, tree reduction or private 256-float accumulator. */
kernel void qw4d_attend_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    threadgroup float products[16*256], weights[16], rescale, denominator;
    threadgroup atomic_uint invalid;
    if (!d) {
        atomic_store_explicit(&invalid,0,memory_order_relaxed); denominator=0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=d;i<a.m;i+=256)
        if (ids[i]>=a.n || (i && ids[i]<=ids[i-1])) atomic_store_explicit(&invalid,1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&invalid,memory_order_relaxed)) { if (!d) fail(error,2); return; }
    float query=d<a.d ? q[h*a.d+d] : 0, g=d<a.d ? gate[h*a.d+d] : 0,acc=0;
    if (!isfinite(query) || !isfinite(g)) fail(error,1);
    if (g<0 || g>1) fail(error,2);
    float maximum=-INFINITY,scale=1.0f/sqrt(float(a.d));
    for (uint base=0;base<a.m;base+=16) {
        uint tile=min(16u,a.m-base);
        for (uint i=0;i<tile;i++) if (d<a.d) {
            uint at=(ids[base+i]*a.j+h/(a.h/a.j))*a.d+d;
            float key=k[at]; if (!isfinite(key)) fail(error,1);
            products[d*16+i]=query*key;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d<tile) {
            float dot=0;
            for (uint feature=0;feature<a.d;feature++) dot+=products[feature*16+d];
            weights[d]=dot*scale;
            if (!isfinite(weights[d])) fail(error,1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!d) {
            float next=maximum;
            for (uint i=0;i<tile;i++) next=max(next,weights[i]);
            rescale=denominator==0 ? 0 : exp(maximum-next); denominator*=rescale;
            for (uint i=0;i<tile;i++) { weights[i]=exp(weights[i]-next); denominator+=weights[i]; }
            maximum=next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d<a.d) {
            acc*=rescale;
            for (uint i=0;i<tile;i++) {
                uint at=(ids[base+i]*a.j+h/(a.h/a.j))*a.d+d;
                float value=v[at]; if (!isfinite(value)) fail(error,1);
                acc+=weights[i]*value;
            }
        }
        // Every reader must finish before lane 0 overwrites weights next tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!isfinite(denominator) || denominator<=0) { if (!d) fail(error,1); return; }
    if (d<a.d) {
        float y=acc/denominator*g; if (!isfinite(y)) fail(error,1);
        out[h*a.d+d]=y;
    }
}
/* R2.1 fast decode attention, split over the selected keys ("flash decoding"; the
 * layout follows ds4 fc80bd6, MIT, metal/qwen4.metal:kernel_qwen4_attn_decode and
 * kernel_qwen4_attn_merge, rewritten for the FP32 cache). The oracle above runs one
 * threadgroup per head over all m keys in tiles of 16 with four barriers each: 24
 * threadgroups and a serial chain, 2.4 ms per layer at 8K. Here threadgroup (s, kv)
 * owns keys [s*w, min(m, s*w+w)) of one KV head (a.r = w keys per split, a.pos =
 * split count, both functions of m only, so every token, chunk and MTP row adds in
 * the same order). Its 4 simdgroups share the K/V rows and own disjoint query heads
 * of the group (<= 4 each); lane l owns features l*P..l*P+P-1, P = d/32 <= 8. Per
 * key: P products in increasing feature order, simd_sum, the oracle's scale, then
 * online softmax per key (the oracle rescales per tile of 16: rounding differs, see
 * attend_fast in tests/qwen4_kernel_tolerances.json). One split writes acc/l*gate
 * like the oracle; more write (max, sum, acc[d]) partials that the merge combines in
 * split order. Same error bits as the oracle (1 nonfinite, 2 ids or gate range). */
#define QW4D_SPLIT_HEADS 4
/* Body shared with the R3.3 batch kernel: QW4DSplit carries the per-call m, n,
 * keys per split (r) and split count (pos) that a.* holds for one token. */
struct QW4DSplit { uint h, j, d, n, m, r, pos; };
static inline void attend_split(device const float *q, device const float *gate, device const float *k,
    device const float *v, device const uint *ids, device float *out, QW4DSplit a, device atomic_uint *error,
    device float *part, uint2 tg, ushort sg, ushort lane) {
    const uint group=a.h/a.j, hps=(group+3)/4, g0=sg*hps, P=a.d/32, kv=tg.y;
    /* An invalid id anywhere: the oracle sets bit 2 alone and writes nothing (R2 review I1). */
    bool invalid=false;
    for (uint i=lane;i<a.m;i+=32) invalid|=ids[i]>=a.n || (i && ids[i]<=ids[i-1]);
    if (simd_any(invalid)) { if (!tg.x && !tg.y && !sg && !lane) fail(error,2); return; }
    if (g0>=group) return;
    const uint ng=min(hps,group-g0), k0=tg.x*a.r, k1=min(a.m,k0+a.r);
    const float scale=1.0f/sqrt(float(a.d));
    float qv[QW4D_SPLIT_HEADS][8], acc[QW4D_SPLIT_HEADS][8], mx[QW4D_SPLIT_HEADS], l[QW4D_SPLIT_HEADS];
    bool bad=false, range=false;
    for (uint g=0;g<QW4D_SPLIT_HEADS;g++) {
        uint h=kv*group+g0+min(g,ng-1);
        for (uint i=0;i<8;i++) {
            float x=i<P ? q[h*a.d+lane*P+i] : 0, gt=i<P ? gate[h*a.d+lane*P+i] : 0;
            bad|=!isfinite(x) || !isfinite(gt); range|=gt<0 || gt>1;
            qv[g][i]=x; acc[g][i]=0;
        }
        mx[g]=-INFINITY; l[g]=0;
    }
    for (uint idx=k0;idx<k1;idx++) {
        uint id=ids[idx];
        if (id>=a.n || (idx && id<=ids[idx-1])) continue; /* excluded above */
        uint at=(id*a.j+kv)*a.d+lane*P;
        float kx[8], vx[8];
        for (uint i=0;i<8;i++) {
            kx[i]=i<P ? k[at+i] : 0; vx[i]=i<P ? v[at+i] : 0;
            bad|=!isfinite(kx[i]) || !isfinite(vx[i]);
        }
        for (uint g=0;g<QW4D_SPLIT_HEADS;g++) if (g<ng) {   /* uniform per simdgroup */
            float dot=0;
            for (uint i=0;i<8;i++) if (i<P) dot+=qv[g][i]*kx[i];
            float logit=simd_sum(dot)*scale; bad|=!isfinite(logit);
            float next=max(mx[g],logit), rescale=l[g]==0 ? 0 : exp(mx[g]-next), weight=exp(logit-next);
            l[g]=l[g]*rescale+weight;
            for (uint i=0;i<8;i++) acc[g][i]=acc[g][i]*rescale+weight*vx[i];
            mx[g]=next;
        }
    }
    for (uint g=0;g<QW4D_SPLIT_HEADS;g++) if (g<ng) {   /* constant bounds keep the arrays in registers */
        uint h=kv*group+g0+g;
        if (a.pos==1) {
            bad|=!isfinite(l[g]) || l[g]<=0;
            for (uint i=0;i<8;i++) if (i<P) {
                float y=acc[g][i]/l[g]*gate[h*a.d+lane*P+i]; bad|=!isfinite(y);
                out[h*a.d+lane*P+i]=y;
            }
        } else {
            device float *p=part+((size_t)tg.x*a.h+h)*(a.d+2);
            if (!lane) { p[0]=mx[g]; p[1]=l[g]; }
            for (uint i=0;i<8;i++) if (i<P) p[2+lane*P+i]=acc[g][i];
        }
    }
    if (bad) fail(error,1);
    if (range) fail(error,2);
}
kernel void qw4d_attend_split_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    attend_split(q,gate,k,v,ids,out,QW4DSplit{a.h,a.j,a.d,a.n,a.m,a.r,a.pos},error,part,tg,sg,lane);
}
/* Threadgroup h, thread f: combine the a.pos split partials of head h in split order. */
static inline void attend_merge(device const float *gate, device const uint *ids, device float *out,
    QW4DSplit a, device atomic_uint *error, device const float *part, uint h, uint f, uint tn,
    threadgroup atomic_uint &invalid) {   /* the split kernel set bit 2 alone and wrote no partials */
    if (!f) atomic_store_explicit(&invalid,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=f;i<a.m;i+=tn)
        if (ids[i]>=a.n || (i && ids[i]<=ids[i-1])) atomic_store_explicit(&invalid,1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&invalid,memory_order_relaxed) || f>=a.d) return;
    const size_t stride=(size_t)a.h*(a.d+2);
    device const float *p=part+(size_t)h*(a.d+2);
    float mx=-INFINITY, l=0, o=0;
    for (uint s=0;s<a.pos;s++) mx=max(mx,p[s*stride]);
    for (uint s=0;s<a.pos;s++) {
        float c=exp(p[s*stride]-mx);
        l=l+p[s*stride+1]*c; o=o+p[s*stride+2+f]*c;
    }
    if (!isfinite(l) || l<=0) { fail(error,1); return; }
    float y=o/l*gate[h*a.d+f]; if (!isfinite(y)) fail(error,1);
    out[h*a.d+f]=y;
}
kernel void qw4d_attend_merge_gpu(device const float *gate [[buffer(1)]], device const uint *ids [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device const float *part [[buffer(8)]], uint h [[threadgroup_position_in_grid]],
    uint f [[thread_index_in_threadgroup]], uint tn [[threads_per_threadgroup]]) {
    threadgroup atomic_uint invalid;
    attend_merge(gate,ids,out,QW4DSplit{a.h,a.j,a.d,a.n,a.m,a.r,a.pos},error,part,h,f,tn,invalid);
}
/* Device block selection, equivalent to qw4d_select: block b is kept when
 * fewer than a.m blocks beat it (higher score, or equal score and smaller ID).
 * Kept blocks are then expanded in time order, followed by the causal tail. */
kernel void qw4d_rank_gpu(device const float *scores [[buffer(0)]], device uint *keep [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint b [[thread_position_in_grid]]) {
    if (b>=a.n) return;
    keep[b]=0;
    float s=scores[b]; uint rank=0;
    for (uint c=0;c<a.n;++c) {
        float o=scores[c];
        /* Every lane checks the same scores. NaN must not inflate the kept
         * set beyond the admitted ID capacity or reuse an old keep flag. */
        if (!isfinite(o)) { fail(error,1); return; }
        rank+=(o>s || (o==s && c<b)) ? 1u : 0u;
    }
    keep[b]=rank<a.m ? 1u : 0u;
}
kernel void qw4d_compact_gpu(device const uint *keep [[buffer(0)]], device uint *ids [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint b [[thread_position_in_grid]]) {
    if (b>=a.n || !keep[b]) return;
    uint slot=0;
    for (uint c=0;c<b;++c) slot+=keep[c];
    if (slot>=a.m) { fail(error,2); return; }
    for (uint r=0;r<a.r;++r) ids[slot*a.r+r]=b*a.r+r;
}
/* R2.2 exact fast variants of scores, rank and compact: same results, bit for bit
 * (scores keep every dot's increasing-d order and the head order of the sum; rank and
 * slot are integer counts). The oracles are latency bound at 8K: one thread per block
 * runs a 512-step dependent chain (scores) or a 2048-step loop over device memory (rank),
 * 0.8 ms per layer for 2048 blocks. Scores (R2.8): QW4D_SCORE_LANES threads per block,
 * lane h runs head h's dot (a 128-step chain instead of the R2.2 kernel's 4 interleaved
 * ones in one thread: 31 us even at 3 blocks), then the block's first lane adds the
 * clamped dots in head order. Rank and compact: one simdgroup per block, lanes count
 * strided candidates, simd_sum adds them. */
static inline void scores_fast(device const float *q, device const float *k, device float *out,
    QW4DSplit a, device atomic_uint *error, uint i, uint lane) {
    const uint b=i/QW4D_SCORE_LANES, h=i%QW4D_SCORE_LANES, first=lane-h;
    float dot=0; bool bad=false;
    if (b<a.n && h<a.h)
        for (uint d=0;d<a.d;++d) {
            float x=q[h*a.d+d],y=k[b*a.d+d];
            bad|=!isfinite(x)||!isfinite(y); dot+=x*y;
        }
    bad|=!isfinite(dot);
    float score=0;
    for (uint g=0;g<QW4D_SCORE_LANES;++g) { /* every lane shuffles: uniform control */
        float v=simd_shuffle(dot,ushort(first+g)); uint w=simd_shuffle(uint(bad),ushort(first+g));
        if (g<a.h) { score+=max(0.0f,v); bad|=w!=0; }
    }
    if (h || b>=a.n) return;
    if (bad || !isfinite(score)) { fail(error,1); return; }
    out[b]=score;
}
kernel void qw4d_scores_fast_gpu(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device float *out [[buffer(2)]], constant QW4DGpuArgs &a [[buffer(6)]],
    device atomic_uint *error [[buffer(7)]], uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    scores_fast(q,k,out,QW4DSplit{a.h,a.j,a.d,a.n,a.m,a.r,a.pos},error,i,lane);
}
/* R2.8: qw4d_rope_gpu with one thread per element instead of one per head (24 threads
 * each running 256 precise cos/sin in series: 33 us per call at any context). Each
 * element's arithmetic is the oracle's, so y is bit-identical; on a nonfinite value the
 * other elements are still written (outputs are unspecified once the word is set). */
static inline void rope_fast(device const float *x, device float *y, constant QW4DGpuArgs &a, uint pos,
    device atomic_uint *error, constant float *frequencies, uint e) {
    if (e>=a.h*a.d) return;
    uint h=e/a.d, d=e%a.d;
    float value=x[h*a.d+d];
    if (!isfinite(value)) { fail(error,1); return; }
    if (d<a.r) {
        uint i=d%(a.r/2); float frequency=frequencies[i];
        float angle=float(pos)*frequency;
        float other=x[h*a.d+(d<a.r/2 ? d+a.r/2 : d-a.r/2)];
        value=value*cos(angle)+(d<a.r/2 ? -other : other)*sin(angle);
    }
    if (!isfinite(value)) { fail(error,1); return; }
    y[h*a.d+d]=value;
}
kernel void qw4d_rope_fast_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    constant float *frequencies [[buffer(8)]], uint e [[thread_position_in_grid]]) {
    rope_fast(x,y,a,a.pos,error,frequencies,e);
}
/* Long-context block selection, O(n) per row (the R2.2 rank/compact pair compared
 * every block with every other: n^2, hours of prefill at 100K tokens). Same keep
 * flags and IDs as qw4d_rank/qw4d_compact, bit for bit, from one threadgroup per row:
 *  1. scores become unsigned keys with the same order (qw4d_order), and a radix
 *     select, four passes of 8 bits over a 256-bin histogram, finds T, the key of
 *     the m-th best block;
 *  2. blocks above T are kept, and of the blocks equal to T the first m - #above
 *     by ID: "higher score, or equal score and smaller ID, wins", as in rank;
 *  3. an ordered prefix scan writes keep[] and the kept blocks' token IDs in time order.
 * A non-finite score keeps nothing and sets bit 1, as rank does. */
static inline uint qw4d_order(float s) {
    const uint u=as_type<uint>(s==0.0f ? 0.0f : s);          /* -0 ties with +0, as the float compare */
    return (u&0x80000000u) ? ~u : (u|0x80000000u);           /* negatives reversed below positives */
}
/* Exclusive prefix sum of v over the threadgroup (tn = 32 * groups); *total = the sum. */
static inline uint qw4d_tg_scan(uint v, threadgroup uint *sums, uint sg, uint lane, uint groups, thread uint &total) {
    const uint before=simd_prefix_exclusive_sum(v), all=simd_sum(v);
    if (lane==0) sums[sg]=all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        const uint x=lane<groups ? sums[lane] : 0u, ex=simd_prefix_exclusive_sum(x), sum=simd_sum(x);
        if (lane<groups) sums[lane]=ex;
        if (lane==0) sums[32]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r=before+sums[sg]; total=sums[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
struct QW4DSelectMem { threadgroup atomic_uint *hist; threadgroup uint *sums, *pick; threadgroup atomic_uint *bad; };
static inline void select_row(device const float *scores, device uint *keep, device uint *ids, uint n, uint m, uint r,
    device atomic_uint *error, uint t, uint tn, uint sg, uint lane, QW4DSelectMem mem) {
    const uint groups=tn/32u;
    if (t==0) atomic_store_explicit(mem.bad,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool bad=false;
    for (uint b=t;b<n;b+=tn) bad|=!isfinite(scores[b]);
    if (simd_any(bad) && lane==0) atomic_store_explicit(mem.bad,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(mem.bad,memory_order_relaxed)) {
        for (uint b=t;b<n;b+=tn) keep[b]=0u;
        if (t==0) fail(error,1);
        return;
    }
    uint prefix=0u, mask=0u, want=m;   /* keys matching prefix under mask hold the m-th; want of them are kept */
    for (int shift=24;m<n && shift>=0;shift-=8) {
        for (uint i=t;i<256u;i+=tn) atomic_store_explicit(&mem.hist[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b=t;b<n;b+=tn) {
            const uint k=qw4d_order(scores[b]);
            if ((k&mask)==prefix) atomic_fetch_add_explicit(&mem.hist[(k>>shift)&255u],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t==0) {      /* from the top bin down, until the bins cover `want` keys */
            uint above=0u, bin=255u, c;
            while (above+(c=atomic_load_explicit(&mem.hist[bin],memory_order_relaxed))<want) { above+=c; bin--; }
            mem.pick[0]=bin; mem.pick[1]=want-above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix|=mem.pick[0]<<uint(shift); mask|=255u<<uint(shift); want=mem.pick[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint equal_seen=0u, kept_seen=0u, total;
    for (uint base=0;base<n;base+=tn) {
        const uint b=base+t; const bool live=b<n;
        const uint k=live ? qw4d_order(scores[b]) : 0u;
        const bool equal=live && m<n && k==prefix, above=live && (m>=n || k>prefix);
        const uint equal_before=equal_seen+qw4d_tg_scan(equal ? 1u : 0u,mem.sums,sg,lane,groups,total);
        equal_seen+=total;
        const bool kept=above || (equal && equal_before<want);
        const uint slot=kept_seen+qw4d_tg_scan(kept ? 1u : 0u,mem.sums,sg,lane,groups,total);
        kept_seen+=total;
        if (live) keep[b]=kept ? 1u : 0u;
        if (kept && slot>=m) fail(error,2);
        else if (kept) for (uint i=0;i<r;i++) ids[slot*r+i]=b*r+i;
    }
}
#define QW4D_SELECT_MEMORY threadgroup atomic_uint hist[256], bad; threadgroup uint sums[33], pick[2]; \
    const QW4DSelectMem mem={hist,sums,pick,&bad}
kernel void qw4d_select_gpu(device const float *scores [[buffer(0)]], device uint *keep [[buffer(1)]],
    device uint *ids [[buffer(2)]], constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint tn [[threads_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    QW4D_SELECT_MEMORY;
    select_row(scores,keep,ids,a.n,a.m,a.r,error,t,tn,sg,lane,mem);
}
/* a.m = first tail slot, a.n = first tail token, a.pos = last visible token. */
kernel void qw4d_tail_gpu(device uint *ids [[buffer(0)]], constant QW4DGpuArgs &a [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if (a.n+i<=a.pos) ids[a.m+i]=a.n+i;
}
kernel void qw4d_copy_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    if (i>=a.n) return;
    float v=x[i];
    if (!isfinite(v)) fail(error,1);
    y[i]=v;
}

/* ---- R3.3 batched QSA prefill. The per-token loop of qw4d_layer_encode ran
 * ~9.5 dispatches per token, each behind a barrier. Here every stage covers
 * the whole append: grid z is the token (or the completed block), and each
 * kernel derives the token's position, visible blocks n, selection sel and
 * tail exactly as the host loop does, then runs the same inline body as the
 * per-token kernel: the bits are the loop's. Causality holds because a token
 * reads only keys <= p and blocks < (p+1)/ratio, all written by earlier stages. */
#define QW4D_MAX_SPLITS 64u /* mirror of qwen4_attention_internal.h */
struct QW4DBatch { uint pos0, step, x_stride, y_stride, ratio, budget, scores_stride, ids_stride, first, count; };
static inline uint qw4d_visible_blocks(constant QW4DBatch &b, uint z) { return (b.pos0+z+1)/b.ratio; }
static inline uint qw4d_selected(constant QW4DBatch &b, uint z) {
    const uint n=qw4d_visible_blocks(b,z), kb=b.budget/b.ratio; return n<kb ? n : kb;
}
kernel void qw4d_rope_batch_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    constant float *frequencies [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]],
    uint2 i [[thread_position_in_grid]]) {
    if (i.y>=b.count) return;
    rope_fast(x+(ulong)i.y*b.x_stride,y+(ulong)i.y*b.y_stride,a,b.pos0+i.y*b.step,error,frequencies,i.x);
}
kernel void qw4d_pool_batch_gpu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    constant QW4DBatch &b [[buffer(9)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x>=a.d || i.y>=b.count) return;
    pool(x+(ulong)i.y*b.x_stride,y+(ulong)i.y*b.y_stride,a,error,i.x);
}
/* P5.3: the batch scores as tiles of 32 blocks x 8 tokens (one simdgroup per token, one lane per
 * block), q and k staged in threadgroup memory 32 features at a time. scores_fast ran 8 lanes per
 * block for 4 heads (half idle), each a 128-step chain reading k from device memory at a 512-byte
 * stride across lanes. Every dot still adds its products in increasing feature order and the
 * clamped head dots in head order from 0, as scores_fast and the oracle: the same bits, the same
 * error bit (1 for a nonfinite q, k, dot or score of a visible block). */
kernel void qw4d_scores_batch_gpu(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device float *out [[buffer(2)]], constant QW4DGpuArgs &a [[buffer(6)]],
    device atomic_uint *error [[buffer(7)]], constant QW4DBatch &b [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float kt[32u*33u], qt[8u*QW4D_SCORE_LANES*32u];   /* k rows padded: no bank conflicts */
    const uint t=sg*32u+lane, blk=tg.x*32u+lane, z=tg.y*8u+sg, z1=min(tg.y*8u+7u,b.count-1u);
    const uint nt=qw4d_visible_blocks(b,z1);          /* blocks the tile's last token sees: the most */
    const bool live=z<b.count && blk<qw4d_visible_blocks(b,z);
    float dot[QW4D_SCORE_LANES]; bool bad=false;
    for (uint h=0;h<QW4D_SCORE_LANES;h++) dot[h]=0.0f;
    for (uint d0=0;d0<a.d;d0+=32u) {
        const uint w=min(32u,a.d-d0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=t;i<32u*32u;i+=256u) {
            const uint r=i/32u, c=i%32u, bb=tg.x*32u+r;
            kt[r*33u+c]=bb<nt && c<w ? k[(ulong)bb*a.d+d0+c] : 0.0f;
        }
        for (uint i=t;i<8u*QW4D_SCORE_LANES*32u;i+=256u) {
            const uint zz=i/(QW4D_SCORE_LANES*32u), h=(i/32u)%QW4D_SCORE_LANES, c=i%32u, tz=tg.y*8u+zz;
            qt[i]=tz<b.count && h<a.h && c<w ? q[(ulong)tz*b.x_stride+h*a.d+d0+c] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) for (uint c=0;c<w;c++) {
            const float y=kt[lane*33u+c]; bad|=!isfinite(y);
            for (uint h=0;h<QW4D_SCORE_LANES;h++) if (h<a.h) {
                const float x=qt[(sg*QW4D_SCORE_LANES+h)*32u+c]; bad|=!isfinite(x); dot[h]+=x*y;
            }
        }
    }
    if (!live) return;
    float score=0.0f;
    for (uint h=0;h<QW4D_SCORE_LANES;h++) if (h<a.h) { bad|=!isfinite(dot[h]); score+=max(0.0f,dot[h]); }
    if (bad || !isfinite(score)) { fail(error,1); return; }
    out[(ulong)z*b.scores_stride+blk]=score;
}
/* One row (token) per threadgroup: token z sees blocks 0 .. (pos0+z+1)/ratio - 1. */
kernel void qw4d_select_batch_gpu(device const float *scores [[buffer(0)]], device uint *keep [[buffer(1)]],
    device uint *ids [[buffer(2)]], constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    constant QW4DBatch &b [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
    uint2 t [[thread_position_in_threadgroup]], uint2 tn [[threads_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (g.y>=b.count) return;
    QW4D_SELECT_MEMORY;
    select_row(scores+(ulong)g.y*b.scores_stride,keep+(ulong)g.y*b.scores_stride,ids+(ulong)g.y*b.ids_stride,
               qw4d_visible_blocks(b,g.y),qw4d_selected(b,g.y),b.ratio,error,t.x,tn.x,sg,lane,mem);
}
/* The causal tail after the selected blocks: as qw4d_tail_gpu with m = sel*ratio, n = blocks*ratio. */
kernel void qw4d_tail_batch_gpu(device uint *ids [[buffer(0)]], constant QW4DBatch &b [[buffer(9)]],
    uint2 i [[thread_position_in_grid]]) {
    if (i.y>=b.count) return;
    const uint visible=b.pos0+i.y+1, n=visible/b.ratio;
    if (n*b.ratio+i.x<=visible-1) ids[(ulong)i.y*b.ids_stride+qw4d_selected(b,i.y)*b.ratio+i.x]=n*b.ratio+i.x;
}
/* Split attention of tokens first .. first+count-1 (grid z, one part slab each). */
static inline QW4DSplit qw4d_token_split(constant QW4DGpuArgs &a, constant QW4DBatch &b, uint z) {
    const uint visible=b.pos0+z+1, m=qw4d_selected(b,z)*b.ratio+visible%b.ratio;
    uint s=(m+31)/32; s=s<1 ? 1 : (s>QW4D_MAX_SPLITS ? QW4D_MAX_SPLITS : s); /* qw4d_attend_splits */
    const uint keys=(m+s-1)/s;
    return QW4DSplit{a.h,a.j,a.d,visible,m,keys,(m+keys-1)/keys};
}
kernel void qw4d_split_batch_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint z=b.first+tg.z;
    if (tg.z>=b.count) return;
    const QW4DSplit s=qw4d_token_split(a,b,z);
    if (tg.x>=s.pos) return;
    const ulong row=(ulong)z*a.h*a.d;
    attend_split(q+row,gate+row,k,v,ids+(ulong)z*b.ids_stride,out+row,s,error,
                 part+(ulong)tg.z*QW4D_MAX_SPLITS*a.h*(a.d+2),tg.xy,sg,lane);
}
kernel void qw4d_merge_batch_gpu(device const float *gate [[buffer(1)]], device const uint *ids [[buffer(4)]],
    device float *out [[buffer(5)]], constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device const float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint2 h [[threadgroup_position_in_grid]],
    uint f [[thread_index_in_threadgroup]], uint2 tn [[threads_per_threadgroup]]) {
    threadgroup atomic_uint invalid;
    const uint z=b.first+h.y;
    if (h.y>=b.count) return;
    const QW4DSplit s=qw4d_token_split(a,b,z);
    if (s.pos==1) return; /* one split wrote out itself */
    const ulong row=(ulong)z*a.h*a.d;
    attend_merge(gate+row,ids+(ulong)z*b.ids_stride,out+row,s,error,part+(ulong)h.y*QW4D_MAX_SPLITS*a.h*(a.d+2),
                 h.x,f,tn.x,invalid);
}

/* ---- P5.1 split attention on simdgroup matrices (FP32 MMA, no reduced precision).
 * attend_split runs one key at a time: per key and head a 256-term dot as 8 products
 * per lane plus a simd_sum, then a rescale of the accumulator: ~0.75 TFLOPS, 5.7 s of
 * the 8K prefill. Here one threadgroup (4 simdgroups) is still one split of one KV
 * head, but its G query heads (8 <= G <= 16) are the rows of two 8x8 tiles, A = rows
 * 0..7 and B = rows G-8..G-1 (they overlap when G < 16, never past the group), loaded
 * straight from q; each simdgroup owns one quarter (64) of the d = 256 features:
 *   1. per chunk of 8 keys: S = Q K^T over the quarter (K staged by the simdgroup),
 *      the four partial tiles added by one thread per element into the logits;
 *   2. one thread per (row, 8 columns): scale, row max over the whole split, exp
 *      weights and their sum: no per-key rescale;
 *   3. O = P V, each simdgroup its 64 columns (V staged like K), stored straight to
 *      the partials (or to out, then scaled in place by 1/l and the gate).
 * 13 KB of threadgroup memory (a first version staged Q and O there, 29 KB, and was
 * slower than attend_split: one threadgroup per core). Same partials (max, sum, acc),
 * split layout and error bits as attend_split; the sums run in another order (8-term
 * MMA steps, four quarters), so the gate is the attend_fast tolerance, not its bits.
 * QW4D_MMA_D (256) and QW4D_MMA_KEYS (40 = 5 chunks of 8) come from qwen4_attention_internal.h. */
/* P5.2: one threadgroup now covers QW4D_MMA_GROUP (2) consecutive R2.1 splits, one
 * sub-block of r keys at a time with an online softmax: per sub-block the row max M
 * grows, O is rescaled by exp(M_old - M) with an MMA against a diagonal tile, then
 * O += P V. The merge reads 2x fewer partials (it was ~0.84 s at 8K) and the fixed cost
 * of a threadgroup (id scan, Q tiles, barriers) is paid once per 2 splits. 4 splits saved
 * 0.4 s more of the 8K prefill but cost 1 ms per decoded token at 8K: the decode is
 * latency bound and the sub-blocks of a threadgroup run in series. Still a function of
 * m only, so prefill, replay and decode share the bits. */
#define QW4D_MMA_FLOATS (4u*512u + 512u + 16u*QW4D_MMA_KEYS + 36u + 128u)
static inline void attend_split_mma(device const float *q, device const float *gate, device const float *k,
    device const float *v, device const uint *ids, device float *out, QW4DSplit a, device atomic_uint *error,
    device float *part, uint2 tg, ushort sg, ushort lane, threadgroup float *mem) {
    const uint group=a.h/a.j, kv=tg.y, t=sg*32u+lane, c0=sg*64u, rb=group-8u;
    threadgroup float *own=mem+sg*512u;             /* 8 keys x 64 features of K, then of V */
    threadgroup float *sp=mem+2048u;                /* [4 quarters][16 rows][8] partial S of a chunk */
    threadgroup float *pw=sp+512u;                  /* [16][KEYS] logits, then weights, of a sub-block */
    threadgroup float *st=pw+16u*QW4D_MMA_KEYS;     /* [16] row max, [16] row sum, [4] invalid flags */
    threadgroup float *dg=st+36u;                   /* two 8x8 diagonal rescale tiles (rows A, rows B) */
    bool invalid=false;   /* the 128 threads share the id scan; the flags make the return uniform */
    for (uint i=t;i<a.m;i+=128u) invalid|=ids[i]>=a.n || (i && ids[i]<=ids[i-1]);
    invalid=simd_any(invalid);
    if (!lane) st[32u+sg]=invalid ? 1.0f : 0.0f;
    dg[t]=0.0f;                                     /* off-diagonal zeros, written once */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st[32u]+st[33u]+st[34u]+st[35u]!=0.0f) { if (!tg.x && !tg.y && !t) fail(error,2); return; }
    const uint groups=(a.pos+QW4D_MMA_GROUP-1u)/QW4D_MMA_GROUP;
    const uint b0=tg.x*QW4D_MMA_GROUP*a.r, b1=min(a.m,b0+QW4D_MMA_GROUP*a.r);
    bool bad=false, range=false;
    device const float *qg=q+(ulong)kv*group*a.d+c0;
    for (uint i=lane;i<group*64u;i+=32) bad|=!isfinite(qg[(i/64u)*a.d+i%64u]);
    simdgroup_float8x8 qa[8], qb[8], oa[8], ob[8];
    for (uint ks=0;ks<8;ks++) { simdgroup_load(qa[ks],qg+ks*8u,a.d); simdgroup_load(qb[ks],qg+(ulong)rb*a.d+ks*8u,a.d); }
    for (uint ct=0;ct<8;ct++) { oa[ct]=make_filled_simdgroup_matrix<float,8,8>(0.0f); ob[ct]=oa[ct]; }
    float M=-INFINITY, L=0.0f;                      /* row t/8's running max and sum */
    for (uint k0=b0;k0<b1;k0+=a.r) {
    const uint nk=min(b1,k0+a.r)-k0, chunks=(nk+7)/8;
    for (uint c=0;c<chunks;c++) {                   /* 1. logits, chunk of 8 keys */
        for (uint i=lane;i<512u;i+=32) {            /* 8 keys x 64 features, missing keys zero */
            const uint r=c*8u+i/64u; float x=0.0f;
            if (r<nk) { x=k[((ulong)ids[k0+r]*a.j+kv)*a.d+c0+i%64u]; bad|=!isfinite(x); }
            own[i]=x;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0=make_filled_simdgroup_matrix<float,8,8>(0.0f), s1=s0;
        for (uint ks=0;ks<8;ks++) {
            simdgroup_float8x8 kt; simdgroup_load(kt,own+ks*8u,64,ulong2(0,0),true);
            simdgroup_multiply_accumulate(s0,qa[ks],kt,s0);
            simdgroup_multiply_accumulate(s1,qb[ks],kt,s1);
        }
        simdgroup_store(s0,sp+sg*128u,8); simdgroup_store(s1,sp+sg*128u+rb*8u,8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t/8u<group) {                           /* row t/8, key t%8: quarters in order */
            const uint r=t/8u, col=t%8u;
            pw[r*QW4D_MMA_KEYS+c*8u+col]=((sp[r*8u+col]+sp[128u+r*8u+col])+sp[256u+r*8u+col])+sp[384u+r*8u+col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {                                               /* 2. thread t: row t/8, columns t%8 + 8i */
        const uint r=t/8u, c=t%8u; const float scale=1.0f/sqrt(float(a.d));
        float x[QW4D_MMA_KEYS/8u], mb=-INFINITY, l=0.0f;
        for (uint i=0;i<QW4D_MMA_KEYS/8u;i++) {
            const uint col=c+8u*i; x[i]=-INFINITY;
            if (col<nk && r<group) { const float s=pw[r*QW4D_MMA_KEYS+col]*scale; bad|=!isfinite(s); x[i]=s; mb=max(mb,s); }
        }
        for (ushort o=1;o<8;o<<=1) mb=max(mb,simd_shuffle_xor(mb,o));
        const float mn=max(M,mb), alpha=M==-INFINITY ? 0.0f : exp(M-mn);
        for (uint i=0;i<QW4D_MMA_KEYS/8u;i++) {
            const uint col=c+8u*i; const float w=col<nk && r<group ? exp(x[i]-mn) : 0.0f;
            pw[r*QW4D_MMA_KEYS+col]=w; l+=w;
        }
        for (ushort o=1;o<8;o<<=1) l+=simd_shuffle_xor(l,o);
        L=L*alpha+l; M=mn;
        if (!c && r<8u) dg[r*9u]=alpha;
        if (!c && r>=rb && r<rb+8u) dg[64u+(r-rb)*9u]=alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0!=b0) {                                   /* O *= exp(M_old - M) per row */
        simdgroup_float8x8 da, db; simdgroup_load(da,dg,8); simdgroup_load(db,dg+64u,8);
        for (uint ct=0;ct<8;ct++) { simdgroup_multiply(oa[ct],da,oa[ct]); simdgroup_multiply(ob[ct],db,ob[ct]); }
    }
    for (uint c=0;c<chunks;c++) {                   /* 3. O += P V, chunk of 8 keys */
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=lane;i<512u;i+=32) {
            const uint r=c*8u+i/64u; float x=0.0f;
            if (r<nk) { x=v[((ulong)ids[k0+r]*a.j+kv)*a.d+c0+i%64u]; bad|=!isfinite(x); }
            own[i]=x;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pa, pb;
        simdgroup_load(pa,pw+c*8u,QW4D_MMA_KEYS); simdgroup_load(pb,pw+rb*QW4D_MMA_KEYS+c*8u,QW4D_MMA_KEYS);
        for (uint ct=0;ct<8;ct++) {
            simdgroup_float8x8 vt; simdgroup_load(vt,own+ct*8u,64);
            simdgroup_multiply_accumulate(oa[ct],pa,vt,oa[ct]);
            simdgroup_multiply_accumulate(ob[ct],pb,vt,ob[ct]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  /* pw and dg are rewritten by the next sub-block */
    }
    if (t%8u==0u) { st[t/8u]=M; st[16u+t/8u]=L; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pitch=groups==1u ? a.d : a.d+2;      /* acc rows of the group: out, or the partials */
    device float *dst=groups==1u ? out+(ulong)kv*group*a.d : part+((ulong)tg.x*a.h+kv*group)*(a.d+2)+2;
    for (uint ct=0;ct<8;ct++) {                     /* B after A: shared rows get the same values */
        simdgroup_store(oa[ct],dst+c0+ct*8u,pitch); simdgroup_store(ob[ct],dst+(ulong)rb*pitch+c0+ct*8u,pitch);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i=t;i<group*a.d;i+=128u) {
        const uint r=i/a.d, f=i%a.d, h=kv*group+r;
        const float gt=gate[h*a.d+f], l=st[16u+r];
        bad|=!isfinite(gt); range|=gt<0 || gt>1;
        if (groups==1u) {
            bad|=!isfinite(l) || l<=0;
            const float y=out[h*a.d+f]/l*gt; bad|=!isfinite(y);
            out[h*a.d+f]=y;
        } else if (!f) {
            device float *p=part+((ulong)tg.x*a.h+h)*(a.d+2);
            p[0]=st[r]; p[1]=l;
        }
    }
    if (bad) fail(error,1);
    if (range) fail(error,2);
}
kernel void qw4d_attend_split_mma_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float mem[QW4D_MMA_FLOATS];
    attend_split_mma(q,gate,k,v,ids,out,QW4DSplit{a.h,a.j,a.d,a.n,a.m,a.r,a.pos},error,part,tg,sg,lane,mem);
}
kernel void qw4d_split_mma_batch_gpu(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
    constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float mem[QW4D_MMA_FLOATS];
    const uint z=b.first+tg.z;
    if (tg.z>=b.count) return;
    const QW4DSplit s=qw4d_token_split(a,b,z);
    if (tg.x>=(s.pos+QW4D_MMA_GROUP-1u)/QW4D_MMA_GROUP) return;
    const ulong row=(ulong)z*a.h*a.d;
    attend_split_mma(q+row,gate+row,k,v,ids+(ulong)z*b.ids_stride,out+row,s,error,
                     part+(ulong)tg.z*(QW4D_MAX_SPLITS/QW4D_MMA_GROUP)*a.h*(a.d+2),tg.xy,sg,lane,mem);
}
/* The merge of the P5.2 MMA split: as qw4d_merge_batch_gpu over its ceil(splits/4) partials. */
kernel void qw4d_merge_mma_batch_gpu(device const float *gate [[buffer(1)]], device const uint *ids [[buffer(4)]],
    device float *out [[buffer(5)]], constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device const float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint2 h [[threadgroup_position_in_grid]],
    uint f [[thread_index_in_threadgroup]], uint2 tn [[threads_per_threadgroup]]) {
    threadgroup atomic_uint invalid;
    const uint z=b.first+h.y;
    if (h.y>=b.count) return;
    QW4DSplit s=qw4d_token_split(a,b,z);
    s.pos=(s.pos+QW4D_MMA_GROUP-1u)/QW4D_MMA_GROUP;
    if (s.pos==1) return; /* one threadgroup wrote out itself */
    const ulong row=(ulong)z*a.h*a.d;
    attend_merge(gate+row,ids+(ulong)z*b.ids_stride,out+row,s,error,part+(ulong)h.y*(QW4D_MAX_SPLITS/QW4D_MMA_GROUP)*a.h*(a.d+2),
                 h.x,f,tn.x,invalid);
}

/* ---- Prefill-gap: materialized attention for the prefill batch, on the Neural
 * Accelerators with FP32 operands (matmul2d float x float: FP32 accuracy, 7.9 TFLOPS
 * in tools/probe). The split kernels above walk 8 keys at a time with three barriers
 * and an online rescale (~1 TFLOPS at 8K). Here, per token and KV head, the G <= 16
 * query heads are the rows of one 16-row tile and the whole selection is done in
 * three passes over a scratch S [token][kv][16][sp] (sp = the id stride rounded up to
 * 64; it lives in the split-partials buffer):
 *   1. qw4d_mat_scores_gpu: S = Q K^T over 64-key chunks, d in four 64-wide quarters;
 *   2. qw4d_mat_softmax_gpu: per row, s * 1/sqrt(d), max, exp(s - max) in place, sum;
 *   3. qw4d_mat_pv_gpu: O = P V per quarter of d, then out = O / l * gate.
 * Same inputs, outputs and error bits as split + merge; the sums run in another order
 * (attend tolerance), and prefill no longer shares the decode kernel's bits, as the
 * GEMMs from 32 rows already do. Keys are staged per chunk (gathered by id). */
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define QM_ROWS 16u
#define QM_KEYS 64u
#define QM_QUARTER 64u
using QmMatmul = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;
using QmMatmulNT = mpp::tensor_ops::matmul2d<   /* right operand stored [k][n]: V as [key][dim] */
    mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, false, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;
static inline uint qm_stride(constant QW4DBatch &b) { return (b.ids_stride + QM_KEYS - 1u) / QM_KEYS * QM_KEYS; }
kernel void qw4d_mat_scores_gpu(device const float *q [[buffer(0)]], device const float *k [[buffer(2)]],
    device const uint *ids [[buffer(4)]], constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ks[QM_KEYS * QM_QUARTER];
    const uint z = b.first + tg.z, kv = tg.y, group = a.h / a.j;
    if (tg.z >= b.count) return;
    const QW4DSplit s = qw4d_token_split(a, b, z);
    const uint k0 = tg.x * QM_KEYS;
    if (k0 >= s.m) return;
    const uint nk = min(QM_KEYS, s.m - k0), sp = qm_stride(b);
    device const uint *id = ids + (ulong)z * b.ids_stride;
    if (tid < nk && (id[k0 + tid] >= s.n || (k0 + tid && id[k0 + tid] <= id[k0 + tid - 1]))) fail(error, 2);
    /* Q straight from device memory: the group's rows are contiguous; rows past the group
     * are outside the tensor's extents (the op reads them as zeros). */
    auto tq = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *)(q + (ulong)z * a.h * a.d + (ulong)kv * group * a.d), dextents<int32_t, 2>(int(a.d), int(group)),
        array<int32_t, 2>({1, int(a.d)}));
    auto tk = tensor(ks, dextents<int32_t, 2>(QM_QUARTER, QM_KEYS));
    QmMatmul mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint d0 = 0; d0 < a.d; d0 += QM_QUARTER) {
        for (uint i = tid; i < QM_KEYS * QM_QUARTER / 4; i += 128) {
            const uint r = i / (QM_QUARTER / 4), c = (i % (QM_QUARTER / 4)) * 4;
            float4 v = float4(0.0f);
            if (r < nk) { const uint key = min(id[k0 + r], s.n - 1u); v = *(device const float4 *)(k + ((ulong)key * a.j + kv) * a.d + d0 + c); }
            *(threadgroup float4 *)(ks + r * QM_QUARTER + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < QM_QUARTER; kk += 32) {
            auto sq = tq.slice(int(d0 + kk), 0); auto sk = tk.slice(int(kk), 0);
            mm.run(sq, sk, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *dst = part + ((ulong)(tg.z * a.j + kv) * QM_ROWS) * sp + k0;
    auto td = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int(QM_KEYS), int(QM_ROWS)),
        array<int32_t, 2>({1, int(sp)}));
    auto sd = td.slice(0, 0);
    acc.store(sd);
}
kernel void qw4d_mat_softmax_gpu(constant QW4DGpuArgs &a [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    const uint z = b.first + tg.z, kv = tg.y, r = tg.x;
    if (tg.z >= b.count || r >= a.h / a.j) return;
    const QW4DSplit s = qw4d_token_split(a, b, z);
    const uint sp = qm_stride(b);
    device float *row = part + ((ulong)(tg.z * a.j + kv) * QM_ROWS + r) * sp;
    const float scale = 1.0f / sqrt(float(a.d));
    float mx = -INFINITY; bool bad = false;
    for (uint i = tid; i < s.m; i += 256) { const float v = row[i] * scale; bad = bad || !isfinite(v); mx = max(mx, v); }
    mx = simd_max(mx); if (!lane) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0]; for (uint i = 1; i < 8; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0.0f;
    for (uint i = tid; i < s.m; i += 256) { const float w = exp(row[i] * scale - mx); row[i] = w; l += w; }
    l = simd_sum(l); if (!lane) red[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        float t = 0.0f; for (uint i = 0; i < 8; i++) t += red[i];
        part[((ulong)b.count * a.j * QM_ROWS) * sp + (ulong)(tg.z * a.j + kv) * QM_ROWS + r] = t;
        if (!isfinite(t) || t <= 0.0f) bad = true;
    }
    if (bad) fail(error, 1);
}
kernel void qw4d_mat_pv_gpu(device const float *gate [[buffer(1)]], device const float *v [[buffer(3)]],
    device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]], constant QW4DGpuArgs &a [[buffer(6)]],
    device atomic_uint *error [[buffer(7)]], device float *part [[buffer(8)]], constant QW4DBatch &b [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ps[QM_ROWS * QM_KEYS], vs[QM_QUARTER * QM_KEYS];
    const uint z = b.first + tg.z, kv = tg.y, d0 = tg.x * QM_QUARTER, group = a.h / a.j;
    if (tg.z >= b.count || d0 >= a.d) return;
    const QW4DSplit s = qw4d_token_split(a, b, z);
    const uint sp = qm_stride(b);
    device const uint *id = ids + (ulong)z * b.ids_stride;
    device const float *prow = part + ((ulong)(tg.z * a.j + kv) * QM_ROWS) * sp;
    /* P straight from S: extents (m keys, group rows), so columns past m and rows past the
     * group read as zeros. */
    auto tp = tensor<device float, dextents<int32_t, 2>, tensor_inline>((device float *)prow,
        dextents<int32_t, 2>(int(s.m), int(group)), array<int32_t, 2>({1, int(sp)}));
    auto tv = tensor(vs, dextents<int32_t, 2>(QM_QUARTER, QM_KEYS));   /* [key][dim]: extents (dims, keys) */
    QmMatmulNT mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    bool bad = false;
    for (uint k0 = 0; k0 < s.m; k0 += QM_KEYS) {
        const uint nk = min(QM_KEYS, s.m - k0);
        for (uint i = tid; i < QM_KEYS * QM_QUARTER / 4; i += 128) {   /* V rows of the selected keys */
            const uint key = i / (QM_QUARTER / 4), c = (i % (QM_QUARTER / 4)) * 4;
            float4 x = float4(0.0f);
            if (key < nk) { const uint kid = min(id[k0 + key], s.n - 1u); x = *(device const float4 *)(v + ((ulong)kid * a.j + kv) * a.d + d0 + c); }
            bad = bad || !all(isfinite(x));
            *(threadgroup float4 *)(vs + key * QM_QUARTER + c) = x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < QM_KEYS; kk += 32) {
            auto sp2 = tp.slice(int(k0 + kk), 0); auto sv = tv.slice(0, int(kk));
            mm.run(sp2, sv, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tc = tensor(ps, dextents<int32_t, 2>(QM_QUARTER, QM_ROWS));   /* the 16 x 64 result reuses ps */
    auto sc = tc.slice(0, 0);
    acc.store(sc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *lsum = part + ((ulong)b.count * a.j * QM_ROWS) * sp + (ulong)(tg.z * a.j + kv) * QM_ROWS;
    bool range = false;
    for (uint i = tid; i < group * QM_QUARTER; i += 128) {
        const uint r = i / QM_QUARTER, c = i % QM_QUARTER, h = kv * group + r;
        const ulong o = (ulong)z * a.h * a.d + (ulong)h * a.d + d0 + c;
        const float gt = gate[o], l = lsum[r];
        bad = bad || !isfinite(gt); range = range || gt < 0 || gt > 1;
        const float y = ps[r * QM_QUARTER + c] / l * gt;
        bad = bad || !isfinite(y);
        out[o] = y;
    }
    if (bad) fail(error, 1);
    if (range) fail(error, 2);
}

/* Decode VIII: the preparation of one decode token in one dispatch: per head RMSNorm of q, k and
 * the index query (qw4c_rms_fast's expressions: 256 threads, squares summed by simdgroup and the
 * simdgroup sums in order), then RoPE of the normalized head (rope_fast's), the sigmoid gate
 * (qw4c_activate_fast's) and the raw V and index-key copies into the caches (qw4d_copy_gpu's).
 * Same bits as the nine dispatches it replaces. Threadgroups: q heads, k heads, index heads, then
 * one for the gate and the copies. A nonfinite value sets bit 1; outputs are then unspecified. */
struct QW4DPrep1 { uint h, j, d, hi, di, r, pos, pad; float eps; };
static float prep_sigmoid(float x) {   /* qwen4_recurrent.metal's sigmoid */
    if (x>=0.0f) return 1.0f/(1.0f+exp(-x));
    float z=exp(x); return z/(1.0f+z);
}
kernel void qw4d_prep1_gpu(device const float *qg [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device const float *iq [[buffer(3)]], device const float *ik [[buffer(4)]],
    device const float *gq [[buffer(5)]], device const float *gk [[buffer(6)]], device const float *giq [[buffer(7)]],
    device float *qr [[buffer(8)]], device float *gate [[buffer(9)]], device float *kc [[buffer(10)]],
    device float *vc [[buffer(11)]], device float *iqr [[buffer(12)]], device float *ic [[buffer(13)]],
    constant QW4DPrep1 &a [[buffer(14)]], device atomic_uint *error [[buffer(15)]],
    constant float *frequencies [[buffer(16)]], uint unit [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[256 / 32 + 1];
    threadgroup float ys[256];
    const bool skip=atomic_load_explicit(error,memory_order_relaxed)!=0;
    const uint heads=a.h+a.j+a.hi;
    if (unit>=heads) {   /* the gate and the two copies */
        bool bad=false;
        for (uint e=tid;e<a.h*a.d;e+=256) {
            const uint hh=e/a.d, dd=e%a.d;
            const float x=qg[hh*2*a.d+a.d+dd];
            if (!isfinite(x)) { bad=true; continue; }
            if (skip) continue;
            float y=prep_sigmoid(x/float(1u));
            y*=float(1u);
            if (!isfinite(y)) { bad=true; continue; }
            gate[e]=y;
        }
        for (uint e=tid;e<a.j*a.d;e+=256) { const float x=v[e]; bad=bad || !isfinite(x); vc[e]=x; }
        for (uint e=tid;e<a.di;e+=256) { const float x=ik[e]; bad=bad || !isfinite(x); ic[e]=x; }
        if (bad) fail(error,1);
        return;
    }
    /* one head: source, gain, width, destination */
    device const float *x; device const float *g; device float *dst; uint width;
    if (unit<a.h) { x=qg+unit*2*a.d; g=gq; dst=qr+unit*a.d; width=a.d; }
    else if (unit<a.h+a.j) { const uint u=unit-a.h; x=k+u*a.d; g=gk; dst=kc+u*a.d; width=a.d; }
    else { const uint u=unit-a.h-a.j; x=iq+u*a.di; g=giq; dst=iqr+u*a.di; width=a.di; }
    bool bad=false;
    float sum=0;
    for (uint jj=tid;jj<width;jj+=256) { const float xv=x[jj]; bad|=!isfinite(xv); sum+=xv*xv; }
    sum=simd_sum(sum);
    if (!lane) partial[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) { float s=0; for (uint kk=0;kk<256/32;++kk) s+=partial[kk]; partial[256/32]=s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total=partial[256/32], variance=total/float(width)+a.eps;
    const bool ok=!skip && isfinite(total) && isfinite(variance);
    if (!skip && !tid && !ok) fail(error,1);
    const float scale=1.0f/sqrt(variance);
    for (uint jj=tid;jj<width;jj+=256) {
        const float gv=g[jj];
        bad|=!isfinite(gv);
        const float y=(x[jj]*scale)*gv;
        if (ok && !isfinite(y)) fail(error,1);
        ys[jj]=y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dd=tid;dd<width;dd+=256) {   /* rope_fast on the normalized head */
        float value=ys[dd];
        if (!isfinite(value)) { bad=true; continue; }
        if (dd<a.r) {
            uint i=dd%(a.r/2); float frequency=frequencies[i];
            float angle=float(a.pos)*frequency;
            float other=ys[dd<a.r/2 ? dd+a.r/2 : dd-a.r/2];
            value=value*cos(angle)+(dd<a.r/2 ? -other : other)*sin(angle);
        }
        if (!isfinite(value)) { bad=true; continue; }
        if (ok) dst[dd]=value;
    }
    if (bad) fail(error,1);
}
