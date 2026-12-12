"""Configurable Hamming (n, k) code with n = 2^r - 1, k = n - r.

r = 3 -> Hamming(7,4), r = 4 -> Hamming(15,11), r = 5 -> Hamming(31,26).

Classical layout: codeword positions are numbered 1..n, parity bits sit at the
powers of two (1, 2, 4, ...), data bits fill the rest.  Column j of the parity
check matrix H is the binary representation of j, so the syndrome of a single
error *is* the position of the flipped bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class Hamming:
    def __init__(self, r: int = 3):
        if r < 2:
            raise ValueError("r must be >= 2")
        self.r = r
        self.n = 2**r - 1
        self.k = self.n - r
        positions = np.arange(1, self.n + 1)
        # H : r x n, column j holds the bits of position j
        self.H = ((positions[None, :] >> np.arange(r)[:, None]) & 1).astype(np.uint8)
        is_parity = (positions & (positions - 1)) == 0
        self.parity_idx = np.where(is_parity)[0]
        self.data_idx = np.where(~is_parity)[0]
        # Generator matrix G : k x n, row i = codeword of the i-th unit vector
        G = np.zeros((self.k, self.n), dtype=np.uint8)
        for i, d in enumerate(self.data_idx):
            G[i, d] = 1
            # parity bit p_j covers every position whose j-th bit is 1
            for j, p in enumerate(self.parity_idx):
                G[i, p] = (positions[d] >> j) & 1
        self.G = G

    @property
    def name(self) -> str:
        return f"Hamming({self.n},{self.k})"

    @property
    def rate(self) -> float:
        return self.k / self.n

    # ------------------------------------------------------------------
    def encode(self, bits: np.ndarray) -> tuple[np.ndarray, int]:
        """Encode a bit vector. Returns (coded_bits, number_of_padding_bits)."""
        bits = np.asarray(bits, dtype=np.uint8)
        pad = (-len(bits)) % self.k
        data = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)]).reshape(-1, self.k)
        coded = (data.astype(np.int64) @ self.G) % 2
        return coded.astype(np.uint8).ravel(), pad

    def strip(self, coded: np.ndarray, pad: int) -> np.ndarray:
        """Take the data bits out of the codewords WITHOUT any correction."""
        words = np.asarray(coded, dtype=np.uint8).reshape(-1, self.n)
        data = words[:, self.data_idx].ravel()
        return data[: len(data) - pad] if pad else data

    def decode(self, coded: np.ndarray, pad: int) -> "HammingResult":
        """Syndrome decoding: flip the bit whose position equals the syndrome."""
        words = np.asarray(coded, dtype=np.uint8).reshape(-1, self.n).copy()
        syndromes = (words.astype(np.int64) @ self.H.T) % 2          # (m, r)
        syn_pos = syndromes @ (1 << np.arange(self.r))                # 0 = no error
        rows = np.where(syn_pos > 0)[0]
        words[rows, syn_pos[rows] - 1] ^= 1
        data = words[:, self.data_idx].ravel()
        if pad:
            data = data[: len(data) - pad]
        return HammingResult(data=data, corrected_words=words.ravel(), syndrome=syn_pos)


@dataclass
class HammingResult:
    data: np.ndarray            # decoded data bits
    corrected_words: np.ndarray # codewords after correction
    syndrome: np.ndarray        # syndrome value of every codeword


def hamming_report(code: Hamming, sent: np.ndarray, received: np.ndarray,
                   data_sent: np.ndarray, data_uncorrected: np.ndarray,
                   data_corrected: np.ndarray, syndrome: np.ndarray) -> dict:
    """Compare everything against the ground truth to judge the decoder."""
    err_per_word = (sent.reshape(-1, code.n) != received.reshape(-1, code.n)).sum(axis=1)
    words_with_errors = int((err_per_word > 0).sum())
    single = int((err_per_word == 1).sum())
    multi = int((err_per_word >= 2).sum())
    detected = int((syndrome > 0).sum())
    undetected = int(((err_per_word > 0) & (syndrome == 0)).sum())
    residual = int((data_sent != data_corrected).sum())
    uncorrected = int((data_sent != data_uncorrected).sum())

    if words_with_errors == 0:
        status = "NO ERRORS: the channel introduced no bit errors."
    elif residual == 0:
        status = "SUCCESS: Hamming corrected ALL errors."
    elif residual < uncorrected:
        status = "PARTIAL FAILURE: Hamming corrected some errors, but not all."
    else:
        status = "FAILURE: Hamming could not reduce the errors."

    return {
        "code": code.name,
        "codewords": int(len(err_per_word)),
        "channel_bit_errors": int(err_per_word.sum()),
        "codewords_with_errors": words_with_errors,
        "codewords_with_1_error (correctable)": single,
        "codewords_with_2+_errors (not correctable)": multi,
        "codewords_flagged_by_syndrome": detected,
        "undetected_error_words": undetected,
        "data_bit_errors_without_hamming": uncorrected,
        "data_bit_errors_after_hamming": residual,
        "status": status,
    }
