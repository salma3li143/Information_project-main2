# End-to-End Source Coding, AWGN Channel & Hamming Error Correction

## Run
```bash
uv sync
uv run python app.py        # open http://127.0.0.1:7860
uv run pytest -q            # unit tests
```

## Code layout
| File | What it does |
|---|---|
| `infocomm/source_coding.py` | symbol probabilities, entropy, **Shannon-Fano** & **Huffman** coding, robust prefix decoder |
| `infocomm/jpeg.py` | **JPEG** from scratch: RGBâ†’YCbCr, 4:2:0 subsampling, 8Ã—8 blocks, DCT, quantization, zigzag, DC-diff/AC run-length, Huffman entropy coding, restart markers, decoder |
| `infocomm/hamming.py` | configurable **Hamming(2^râˆ’1, 2^râˆ’1âˆ’r)**: (7,4), (15,11), (31,26); syndrome decoding; success/failure report |
| `infocomm/channel.py` | **AWGN** channel: BPSK (0â†’+1, 1â†’âˆ’1), Gaussian noise, hard decision |
| `infocomm/pipeline.py` | system flow: source bits â†’ Hamming â†’ AWGN â†’ (decode with / without correction) â†’ source decoder |
| `app.py` | Gradio web interface (Text tab and Image tab) |

## Parameters (for the report)
- **Quantization tables**: standard JPEG luminance/chrominance tables (ITU-T T.81 Annex K), scaled by quality *q*:
  `S = 5000/q` if q < 50 else `200 âˆ’ 2q`, `Q = clip(floor((Q_baseÂ·S + 50)/100), 1, 255)` (q = 50 â†’ standard table).
- **DCT**: orthonormal 8Ã—8 DCT-II, `F = CÂ·BÂ·Cáµ€` on level-shifted blocks (pixel âˆ’ 128).
- **Entropy coding**: optimised Huffman tables built from image statistics (separate DC/AC tables for luma and chroma).
- **Channel**: BPSK, noise Ïƒ = âˆš(1 / (2Â·10^(SNR/10))), theoretical BER = Q(âˆš(2Â·Eb/N0)).
- **Hamming**: parity bits at positions 1, 2, 4, â€¦; the syndrome is the position of the flipped bit (corrects 1 error per codeword).
- **Restart interval**: emulates JPEG RST markers; the DC predictor resets and the decoder re-synchronises every N blocks.
