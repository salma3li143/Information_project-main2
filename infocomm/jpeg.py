"""Baseline JPEG pipeline implemented from scratch with NumPy.

Encoder:
  RGB -> YCbCr -> (optional 4:2:0 chroma subsampling) -> level shift (-128)
  -> 8x8 blocks -> 2-D DCT -> quantization (standard tables, quality scaled)
  -> zigzag -> DC differential coding + AC run-length coding
  -> Huffman entropy coding (optimised Huffman tables, one DC + one AC table
     for luminance and one DC + one AC table for chrominance)

Decoder: exactly the reverse.  The entropy decoder is robust to bit errors so
it can decode the noisy bitstream that comes out of the channel.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .source_coding import PrefixDecoder, huffman_code

# Standard JPEG quantization tables (ITU-T T.81, Annex K)
Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
])
Q_CHROMA = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
])

# Zigzag scan order: flat indices of an 8x8 block
ZIGZAG = np.array(sorted(
    ((r, c) for r in range(8) for c in range(8)),
    key=lambda rc: (rc[0] + rc[1], rc[0] if (rc[0] + rc[1]) % 2 else rc[1]),
))
ZIGZAG = ZIGZAG[:, 0] * 8 + ZIGZAG[:, 1]

# Orthonormal 8-point DCT-II matrix:  C[k, n] = a(k) cos((2n+1) k pi / 16)
_k = np.arange(8)[:, None]
_n = np.arange(8)[None, :]
DCT_MATRIX = np.sqrt(2 / 8) * np.cos((2 * _n + 1) * _k * np.pi / 16)
DCT_MATRIX[0, :] = np.sqrt(1 / 8)

EOB = (0, 0)   # end of block
ZRL = (15, 0)  # run of 16 zeros


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def scaled_qtable(base: np.ndarray, quality: int) -> np.ndarray:
    """IJG quality scaling (quality 1..100, 50 = standard table)."""
    quality = int(np.clip(quality, 1, 100))
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((base * scale + 50) / 100), 1, 255).astype(np.int32)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def to_blocks(plane: np.ndarray) -> np.ndarray:
    """(H, W) -> (H/8 * W/8, 8, 8) in raster order."""
    h, w = plane.shape
    return plane.reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)


def from_blocks(blocks: np.ndarray, h: int, w: int) -> np.ndarray:
    return blocks.reshape(h // 8, w // 8, 8, 8).swapaxes(1, 2).reshape(h, w)


def dct2(blocks: np.ndarray) -> np.ndarray:
    return DCT_MATRIX @ blocks @ DCT_MATRIX.T


def idct2(coeffs: np.ndarray) -> np.ndarray:
    return DCT_MATRIX.T @ coeffs @ DCT_MATRIX


def category(v: int) -> int:
    """JPEG size category = number of bits needed for |v|."""
    return int(abs(int(v))).bit_length()


def amplitude_bits(v: int, s: int) -> str:
    if s == 0:
        return ""
    v = int(v)
    if v < 0:
        v += (1 << s) - 1  # one's-complement style used by JPEG
    return format(v, f"0{s}b")


def amplitude_value(bits: str, s: int) -> int:
    if s == 0:
        return 0
    v = int(bits, 2)
    if bits[0] == "0":
        v -= (1 << s) - 1
    return v


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255**2 / mse)


# ----------------------------------------------------------------------------
# Run-length symbols of one component
# ----------------------------------------------------------------------------
def block_symbols(zz: np.ndarray, prev_dc: int) -> list[tuple[str, tuple | int, str]]:
    """Symbols of one zigzagged block: [(kind, symbol, amplitude_bits), ...]."""
    out = []
    diff = int(zz[0]) - prev_dc
    s = category(diff)
    out.append(("DC", s, amplitude_bits(diff, s)))
    nonzero = np.flatnonzero(zz[1:]) + 1
    last = 0
    for k in nonzero:
        run = k - last - 1
        while run > 15:
            out.append(("AC", ZRL, ""))
            run -= 16
        v = int(zz[k])
        s = category(v)
        out.append(("AC", (run, s), amplitude_bits(v, s)))
        last = k
    if last != 63:
        out.append(("AC", EOB, ""))
    return out


# ----------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------
def compress(rgb: np.ndarray, quality: int = 50, subsample: bool = True,
             restart_interval: int = 0) -> dict:
    """Encode an RGB image.

    restart_interval > 0 emulates JPEG restart markers (DRI / RSTn): every
    ``restart_interval`` blocks the DC predictor is reset and the decoder
    re-synchronises at a known bit offset, so a bit error only damages its own
    segment instead of everything after it.  The marker positions are treated
    as side information that survives the channel.
    """
    rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
    H, W = rgb.shape[:2]
    m = 16 if subsample else 8
    Hp, Wp = math.ceil(H / m) * m, math.ceil(W / m) * m
    padded = np.pad(rgb, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge")

    ycc = rgb_to_ycbcr(padded)
    qY, qC = scaled_qtable(Q_LUMA, quality), scaled_qtable(Q_CHROMA, quality)

    planes = {"Y": ycc[..., 0], "Cb": ycc[..., 1], "Cr": ycc[..., 2]}
    if subsample:  # 4:2:0 -> average every 2x2 group of chroma samples
        for c in ("Cb", "Cr"):
            p = planes[c]
            planes[c] = p.reshape(Hp // 2, 2, Wp // 2, 2).mean(axis=(1, 3))

    comps = {}
    for name, plane in planes.items():
        q = qY if name == "Y" else qC
        blocks = to_blocks(plane - 128.0)
        coeffs = dct2(blocks)
        quant = np.round(coeffs / q).astype(np.int32)
        comps[name] = {
            "shape": plane.shape,
            "table": "Y" if name == "Y" else "C",
            "q": q,
            "blocks": blocks,
            "dct": coeffs,
            "quant": quant,
        }

    # --- run-length symbols for every block of every component ------------
    stream = []    # (table_id, symbol, amplitude bits)
    segments = []  # (component, first block, index into stream)
    for name, comp in comps.items():
        zz_all = comp["quant"].reshape(-1, 64)[:, ZIGZAG]
        prev = 0
        for i, zz in enumerate(zz_all):
            if (name == "Y" and i == 0) or (restart_interval and i % restart_interval == 0):
                prev = 0
                segments.append((name, i, len(stream)))
            for kind, sym, amp in block_symbols(zz, prev):
                stream.append((f"{comp['table']}-{kind}", sym, amp))
            prev = int(zz[0])

    # --- optimised Huffman tables from the symbol statistics ---------------
    freqs: dict[str, Counter] = {t: Counter() for t in ("Y-DC", "Y-AC", "C-DC", "C-AC")}
    for t, sym, _ in stream:
        freqs[t][sym] += 1
    tables = {t: huffman_code(dict(f)) for t, f in freqs.items() if f}

    pieces = [tables[t][sym] + amp for t, sym, amp in stream]
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in pieces])])
    bits = "".join(pieces)

    meta = {
        "orig_shape": (H, W),
        "padded_shape": (Hp, Wp),
        "subsample": subsample,
        "quality": quality,
        "qY": qY,
        "qC": qC,
        "tables": tables,
        "freqs": freqs,
        "comp_shapes": {n: c["shape"] for n, c in comps.items()},
        "restart_interval": restart_interval,
        "segments": {(n, b): int(offsets[j]) for n, b, j in segments},
    }
    recon = reconstruct({n: c["quant"] for n, c in comps.items()}, meta)
    return {
        "bits": bits,
        "meta": meta,
        "components": comps,
        "ycbcr": ycc[:H, :W],
        "reconstructed": recon,
        "n_symbols": len(stream),
    }


# ----------------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------------
def reconstruct(quant: dict[str, np.ndarray], meta: dict) -> np.ndarray:
    """Quantized coefficients -> RGB image (dequantize, IDCT, upsample, convert)."""
    Hp, Wp = meta["padded_shape"]
    planes = []
    for name in ("Y", "Cb", "Cr"):
        q = meta["qY"] if name == "Y" else meta["qC"]
        h, w = meta["comp_shapes"][name]
        pixels = idct2(quant[name] * q) + 128.0
        plane = from_blocks(pixels, h, w)
        if (h, w) != (Hp, Wp):  # upsample subsampled chroma
            plane = plane.repeat(2, axis=0).repeat(2, axis=1)
        planes.append(plane)
    rgb = ycbcr_to_rgb(np.clip(np.stack(planes, axis=-1), 0, 255))
    H, W = meta["orig_shape"]
    return rgb[:H, :W]


def decode_bitstream(bits: str, meta: dict) -> tuple[np.ndarray, dict]:
    """Entropy-decode a (possibly corrupted) bitstream and rebuild the image.

    Robust to corruption: invalid codewords produce a harmless default symbol,
    coefficient indices are bounded to the block, and if the stream ends early
    the remaining blocks are left empty.
    """
    decoders = {t: PrefixDecoder(code, invalid=EOB if t.endswith("AC") else 0)
                for t, code in meta["tables"].items()}
    pos, n = 0, len(bits)
    quant = {}
    for name in ("Y", "Cb", "Cr"):
        h, w = meta["comp_shapes"][name]
        nblocks = (h // 8) * (w // 8)
        table = "Y" if name == "Y" else "C"
        dc_dec, ac_dec = decoders[f"{table}-DC"], decoders.get(f"{table}-AC")
        zz = np.zeros((nblocks, 64), dtype=np.int64)
        prev = 0
        for b in range(nblocks):
            if (name, b) in meta["segments"]:  # restart marker: resynchronise
                pos, prev = meta["segments"][(name, b)], 0
            res = dc_dec.read(bits, pos)
            if res is None:
                zz[b, 0] = prev
                continue
            s, pos = res
            diff = amplitude_value(bits[pos:pos + s], s) if pos + s <= n else 0
            pos += s
            prev += diff
            zz[b, 0] = prev
            k = 1
            while k < 64 and ac_dec is not None:
                res = ac_dec.read(bits, pos)
                if res is None:
                    break
                (run, s), pos = res
                if (run, s) == EOB:
                    break
                if (run, s) == ZRL:
                    k += 16
                    continue
                k += run
                val = amplitude_value(bits[pos:pos + s], s) if pos + s <= n else 0
                pos += s
                if k < 64:
                    zz[b, k] = val
                k += 1
        blocks = np.zeros((nblocks, 64), dtype=np.int64)
        blocks[:, ZIGZAG] = zz
        quant[name] = blocks.reshape(-1, 8, 8)
    return reconstruct(quant, meta), quant
