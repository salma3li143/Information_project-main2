"""End-to-end system flow (see the project's system-flow diagram).

  source bits -> Hamming encoder -> AWGN channel -> received bits
       received bits -> Hamming decoder + correction -> source decoder
       received bits -> direct decoding (parity bits dropped, no correction)
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from . import jpeg
from .channel import awgn_channel, bits_from_str, bits_to_str
from .hamming import Hamming, hamming_report
from .source_coding import code_report, decode_text, encode


def transmit(source_bits: str, r: int, snr_db: float, seed: int | None) -> dict:
    """Hamming-encode, send through AWGN, decode with and without correction."""
    code = Hamming(r)
    data = bits_from_str(source_bits)
    coded, pad = code.encode(data)
    ch = awgn_channel(coded, snr_db, seed)
    uncorrected = code.strip(ch["bits"], pad)
    dec = code.decode(ch["bits"], pad)
    report = hamming_report(code, coded, ch["bits"], data, uncorrected, dec.data, dec.syndrome)
    return {
        "hamming": code,
        "coded": coded,
        "pad": pad,
        "channel": ch,
        "bits_uncorrected": bits_to_str(uncorrected),
        "bits_corrected": bits_to_str(dec.data),
        "data_errors_uncorrected": np.flatnonzero(uncorrected != data),
        "data_errors_corrected": np.flatnonzero(dec.data != data),
        "report": report,
    }


def run_text(text: str, method: str = "Huffman", r: int = 3,
             snr_db: float = 4.0, seed: int | None = 0) -> dict:
    if not text:
        raise ValueError("Please enter some text or upload a text file.")
    rep = code_report(text)
    code = rep["huffman"] if method == "Huffman" else rep["shannon"]
    source_bits = encode(text, code)
    tx = transmit(source_bits, r, snr_db, seed)
    n = len(text)
    return {
        "source": rep,
        "method": method,
        "code": code,
        "source_bits": source_bits,
        "decoded_clean": decode_text(source_bits, code, n),
        "decoded_noisy": decode_text(tx["bits_uncorrected"], code, n),
        "decoded_corrected": decode_text(tx["bits_corrected"], code, n),
        **tx,
    }


def load_image(img, max_side: int = 256) -> np.ndarray:
    pil = Image.fromarray(np.asarray(img)).convert("RGB") if not isinstance(img, Image.Image) \
        else img.convert("RGB")
    pil.thumbnail((max_side, max_side), Image.LANCZOS)  # keep the demo fast
    return np.asarray(pil)


def run_image(img, quality: int = 50, subsample: bool = True, r: int = 3,
              snr_db: float = 6.0, seed: int | None = 0, max_side: int = 256,
              restart_interval: int = 4) -> dict:
    rgb = load_image(img, max_side)
    enc = jpeg.compress(rgb, quality, subsample, restart_interval)
    tx = transmit(enc["bits"], r, snr_db, seed)
    noisy_img, _ = jpeg.decode_bitstream(tx["bits_uncorrected"], enc["meta"])
    fixed_img, _ = jpeg.decode_bitstream(tx["bits_corrected"], enc["meta"])
    return {
        "rgb": rgb,
        "jpeg": enc,
        "img_noisy": noisy_img,
        "img_corrected": fixed_img,
        "psnr_jpeg": jpeg.psnr(rgb, enc["reconstructed"]),
        "psnr_noisy": jpeg.psnr(rgb, noisy_img),
        "psnr_corrected": jpeg.psnr(rgb, fixed_img),
        **tx,
    }
