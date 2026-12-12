"""AWGN channel with BPSK modulation and hard-decision detection.

bit 0 -> +1, bit 1 -> -1   (energy per channel symbol Es = 1)
y = x + n,  n ~ N(0, sigma^2),  sigma^2 = N0 / 2 = 1 / (2 * Es/N0)
detected bit = 1 if y < 0 else 0
"""

from __future__ import annotations

import math

import numpy as np


def bits_from_str(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8) - ord("0")


def bits_to_str(bits: np.ndarray) -> str:
    return (np.asarray(bits, dtype=np.uint8) + ord("0")).tobytes().decode("ascii")


def theoretical_ber(snr_db: float) -> float:
    """BPSK bit error probability Q(sqrt(2 Es/N0))."""
    snr = 10 ** (snr_db / 10)
    return 0.5 * math.erfc(math.sqrt(snr))


def awgn_channel(bits: np.ndarray, snr_db: float, seed: int | None = None) -> dict:
    rng = np.random.default_rng(seed)
    bits = np.asarray(bits, dtype=np.uint8)
    tx = 1.0 - 2.0 * bits                            # BPSK symbols
    sigma = math.sqrt(1.0 / (2.0 * 10 ** (snr_db / 10)))
    noise = rng.normal(0.0, sigma, size=tx.shape)
    rx = tx + noise
    rx_bits = (rx < 0).astype(np.uint8)              # hard decision
    errors = np.flatnonzero(rx_bits != bits)
    return {
        "tx": tx,
        "rx": rx,
        "sigma": sigma,
        "bits": rx_bits,
        "error_positions": errors,
        "ber": len(errors) / max(1, len(bits)),
        "theoretical_ber": theoretical_ber(snr_db),
    }
