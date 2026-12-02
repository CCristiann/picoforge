"""The rounding functions that quality8.py and formats.py compare: a float32 tensor whose last
dimension is a multiple of 32 -> the same tensor rounded block by block."""
import torch


def blocks(t):
    return t.reshape(-1, 32)


def i8(t):
    b = blocks(t)
    s = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 127
    return (torch.round(b / s) * s).reshape(t.shape)


def mxfp8(t):
    b = blocks(t)
    top = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.ceil(torch.log2(top / 448)))            # the largest value fits E4M3's 448
    v = b / s
    e = torch.floor(torch.log2(v.abs().clamp_min(1e-30))).clamp(-6, 8)
    step = torch.exp2(e - 3)                                     # 3 mantissa bits; 2^-9 under 2^-6
    return ((torch.round(v / step) * step).clamp(-448, 448) * s).reshape(t.shape)


def fmo(t, m):
    """1 sign, 7 - m bits of exponent distance from the block's largest exponent, m mantissa bits; the
    largest distance is the subnormal range. Round to nearest; a weight that rounds up past the top
    binade is clamped to the largest value the block can hold."""
    b = blocks(t)
    last = (1 << (7 - m)) - 1                                     # the largest distance
    top = torch.floor(torch.log2(b.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)))
    e = torch.floor(torch.log2(b.abs().clamp_min(1e-30)))
    low = top - last + 1                                          # exponent of the subnormal range's step base
    e = torch.maximum(e, low) if last else top + 1 + 0 * e         # o0: one linear range under 2^(top + 1)
    step = torch.exp2(e - m)
    big = (2 - 2.0 ** -m) * torch.exp2(top) if last else (2 ** m - 1) * torch.exp2(top + 1 - m)
    r = torch.round(b / step) * step
    return torch.maximum(torch.minimum(r, big), -big).reshape(t.shape)
