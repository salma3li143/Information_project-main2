import numpy as np

from infocomm import jpeg
from infocomm.channel import awgn_channel
from infocomm.hamming import Hamming
from infocomm.source_coding import (
    average_length, decode_text, encode, entropy, huffman_code, shannon_code, symbol_counts,
)

TEXT = "information theory: source coding, channel coding and noise!"


def is_prefix_free(code):
    words = list(code.values())
    return not any(a != b and b.startswith(a) for a in words for b in words)


def test_shannon_and_huffman_roundtrip():
    counts = symbol_counts(TEXT)
    for code in (shannon_code(counts), huffman_code(counts)):
        assert is_prefix_free(code)
        assert decode_text(encode(TEXT, code), code) == TEXT


def test_code_lengths_bounds():
    counts = symbol_counts(TEXT)
    H = entropy(counts)
    L_h = average_length(counts, huffman_code(counts))
    L_s = average_length(counts, shannon_code(counts))
    assert H <= L_h < H + 1          # Huffman optimal
    assert H <= L_s                  # Shannon-Fano never beats entropy
    assert L_h <= L_s                # Huffman is optimal


def test_shannon_fano_lecture_example():
    # 8-symbol example from the lecture slides (probabilities x100)
    counts = {"m1": 27, "m2": 20, "m3": 17, "m4": 16,
              "m5": 6, "m6": 6, "m7": 4, "m8": 4}
    assert shannon_code(counts) == {
        "m1": "00", "m2": "01", "m3": "100", "m4": "101",
        "m5": "1100", "m6": "1101", "m7": "1110", "m8": "1111",
    }


def test_single_symbol_source():
    assert decode_text(encode("aaaa", huffman_code({"a": 4})), {"a": "0"}) == "aaaa"


def test_hamming_corrects_every_single_error():
    for r in (3, 4, 5):
        h = Hamming(r)
        rng = np.random.default_rng(r)
        data = rng.integers(0, 2, 10 * h.k + 3).astype(np.uint8)
        coded, pad = h.encode(data)
        assert not ((coded.reshape(-1, h.n) @ h.H.T) % 2).any()  # valid codewords
        for i in range(h.n):  # flip one bit in every codeword
            bad = coded.reshape(-1, h.n).copy()
            bad[:, i] ^= 1
            assert np.array_equal(h.decode(bad.ravel(), pad).data, data)


def test_channel_high_snr_is_clean():
    bits = np.random.default_rng(1).integers(0, 2, 5000).astype(np.uint8)
    assert awgn_channel(bits, 30, seed=1)["ber"] == 0


def test_jpeg_bitstream_roundtrip():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:40, 0:50]
    img = np.stack([xx * 5, yy * 6, (xx + yy) * 3], -1) + rng.integers(0, 20, (40, 50, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    for sub, rst in ((True, 0), (False, 0), (True, 3), (False, 5)):
        enc = jpeg.compress(img, quality=75, subsample=sub, restart_interval=rst)
        dec, _ = jpeg.decode_bitstream(enc["bits"], enc["meta"])
        assert np.array_equal(dec, enc["reconstructed"])
        assert jpeg.psnr(img, dec) > 25


def test_dct_is_orthonormal():
    assert np.allclose(jpeg.DCT_MATRIX @ jpeg.DCT_MATRIX.T, np.eye(8))
