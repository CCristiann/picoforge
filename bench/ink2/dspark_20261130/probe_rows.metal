// appended to src/ink2.metal at ec55fccf (it uses MatArgs), compiled with the flags of tools/ink2.mk
/* ink2_matvec12 for N tokens: each weight is read and unpacked once; token t keeps its own sum, in the
 * single-token order, so y[t] has the bits of ink2_matvec12 on x[t]. y: [N, rows], x: [N, cols]. */
#define MATVEC12_ROWS(name, N)                                                                                      \
kernel void name(device const uchar *head [[buffer(0)]], device const packed_uint3 *data [[buffer(1)]],            \
                 device const ushort *raw [[buffer(2)]], device const float *x [[buffer(3)]],                      \
                 device float *y [[buffer(4)]], constant MatArgs &a [[buffer(5)]],                                 \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {             \
    uint lane = tid % 32, row = tg * 4 + tid / 32;                                                                 \
    if (row >= a.rows) return;                                                                                     \
    device const uchar *h = head + ulong(row) * (a.cols / 32);                                                     \
    device const packed_uint3 *d = data + ulong(row) * (a.cols / 8);                                               \
    float acc[N];                                                                                                  \
    for (uint t = 0; t < N; t++) acc[t] = 0;                                                                       \
    for (uint c = lane * 8; c < a.cols; c += 256) {                                                                \
        float4 w0, w1;                                                                                             \
        uint e = h[c / 32];                                                                                        \
        if (e) {                                                                                                   \
            uint3 p = uint3(d[c / 8]);                                                                             \
            uint4 b0 = uint4(as_type<uchar4>(p.x)), b1 = uint4(as_type<uchar4>(p.y));                              \
            uint4 o0 = (uint4(p.z) >> uint4(0, 4, 8, 12)) & 15u, o1 = (uint4(p.z) >> uint4(16, 20, 24, 28)) & 15u; \
            w0 = as_type<float4>(((b0 & 0x80u) << 24) | ((e - o0) << 23) | ((b0 & 0x7Fu) << 16));                  \
            w1 = as_type<float4>(((b1 & 0x80u) << 24) | ((e - o1) << 23) | ((b1 & 0x7Fu) << 16));                  \
        } else {                                                                                                   \
            device const ushort4 *r = (device const ushort4 *)(raw + ulong(row) * a.cols + c);                     \
            w0 = as_type<float4>(uint4(r[0]) << 16);                                                               \
            w1 = as_type<float4>(uint4(r[1]) << 16);                                                               \
        }                                                                                                          \
        for (uint t = 0; t < N; t++) {                                                                             \
            float4 x0 = *(device const float4 *)(x + ulong(t) * a.cols + c);                                       \
            float4 x1 = *(device const float4 *)(x + ulong(t) * a.cols + c + 4);                                   \
            acc[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w                                        \
                    + w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;                                       \
        }                                                                                                          \
    }                                                                                                              \
    for (uint t = 0; t < N; t++) {                                                                                 \
        float s = simd_sum(acc[t]);                                                                                \
        if (lane == 0) y[ulong(t) * a.rows + row] = s;                                                             \
    }                                                                                                              \
}
MATVEC12_ROWS(ink2_matvec12_2, 2)
MATVEC12_ROWS(ink2_matvec12_3, 3)
MATVEC12_ROWS(ink2_matvec12_4, 4)
MATVEC12_ROWS(ink2_matvec12_6, 6)
MATVEC12_ROWS(ink2_matvec12_8, 8)
