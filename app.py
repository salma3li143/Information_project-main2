"""Gradio web interface for the end-to-end communication system.

Run:  uv run python app.py   then open http://127.0.0.1:7860
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infocomm import jpeg
from infocomm.pipeline import run_image, run_text

HAMMING_CHOICES = {"Hamming (7,4)": 3, "Hamming (15,11)": 4, "Hamming (31,26)": 5}
SAMPLE_TEXT = ("Information theory studies the quantification, storage and communication "
               "of information. Shannon showed that every channel has a capacity!")
MAX_SHOW_BITS = 600


# ----------------------------------------------------------------------------
# Small formatting helpers
# ----------------------------------------------------------------------------
def show_symbol(s: str) -> str:
    return {" ": "' ' (space)", "\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(s, s)


def matrix_df(m, fmt="{:.0f}") -> pd.DataFrame:
    return pd.DataFrame([[fmt.format(v) for v in row] for row in np.asarray(m)],
                        columns=[str(i) for i in range(8)])


def bit_highlight(bits: np.ndarray, errors: np.ndarray, limit=MAX_SHOW_BITS):
    """Received bits with flipped positions highlighted."""
    err = set(errors[errors < limit].tolist())
    out = [(str(int(b)), "bit error" if i in err else None) for i, b in enumerate(bits[:limit])]
    if len(bits) > limit:
        out.append((f" … (+{len(bits) - limit} more bits)", None))
    return out


def text_diff(original: str, decoded: str, limit=3000):
    """Characters that differ from the original are highlighted."""
    out = []
    for i, ch in enumerate(decoded[:limit]):
        wrong = i >= len(original) or ch != original[i]
        out.append((ch, "wrong" if wrong else None))
    return out


def char_errors(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def channel_figure(ch: dict, n_show: int = 80):
    """BPSK samples before/after noise + histogram of the received signal."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.4))
    idx = np.arange(min(n_show, len(ch["tx"])))
    ax1.step(idx, ch["tx"][idx], where="mid", label="transmitted (BPSK ±1)", color="tab:blue")
    ax1.plot(idx, ch["rx"][idx], ".", label="received (with AWGN)", color="tab:orange")
    bad = ch["error_positions"][ch["error_positions"] < len(idx)]
    ax1.plot(bad, ch["rx"][bad], "x", color="red", ms=10, mew=2, label="bit error")
    ax1.axhline(0, color="gray", lw=0.8, ls="--")
    ax1.set_title(f"First {len(idx)} channel symbols (σ = {ch['sigma']:.3f})")
    ax1.set_xlabel("symbol index")
    ax1.legend(fontsize=8, loc="upper right")
    ax2.hist(ch["rx"], bins=80, color="tab:orange", alpha=0.8)
    ax2.axvline(0, color="red", ls="--", label="decision threshold")
    ax2.set_title("Histogram of received samples")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plt.close(fig)
    return fig


def hamming_df(report: dict) -> pd.DataFrame:
    return pd.DataFrame([(k.replace("_", " "), v) for k, v in report.items() if k != "status"],
                        columns=["metric", "value"])


def status_md(report: dict) -> str:
    icon = {"NO": "ℹ️", "SUCCESS": "✅", "PARTIAL": "⚠️", "FAILURE": "❌"}[report["status"].split()[0].rstrip(":")]
    return f"## {icon} {report['code']}: {report['status']}"


# ----------------------------------------------------------------------------
# Text tab
# ----------------------------------------------------------------------------
def text_handler(text, file, method, hamming, snr, seed):
    if file is not None:
        with open(file, encoding="utf-8", errors="replace") as f:
            text = f.read()
    if not text:
        raise gr.Error("Please type some text or upload a .txt file.")
    o = run_text(text, method, HAMMING_CHOICES[hamming], snr, int(seed))
    s = o["source"]

    rows = []
    for sym, c in s["counts"].items():
        p = s["probs"][sym]
        rows.append([show_symbol(sym), c, round(p, 5), round(-np.log2(p), 3),
                     s["shannon"][sym], len(s["shannon"][sym]),
                     s["huffman"][sym], len(s["huffman"][sym])])
    table = pd.DataFrame(rows, columns=["symbol", "count", "p", "-log2 p",
                                        "Shannon-Fano code", "len", "Huffman code", "len "])

    n = len(text)
    ch, rep = o["channel"], o["report"]
    summary = f"""
### Source coding
| | Shannon-Fano | Huffman |
|---|---|---|
| Entropy H (bits/symbol) | {s['entropy']:.4f} | {s['entropy']:.4f} |
| Average length L (bits/symbol) | {s['L_shannon']:.4f} | {s['L_huffman']:.4f} |
| Efficiency η = H / L | {100 * s['eff_shannon']:.2f} % | {100 * s['eff_huffman']:.2f} % |
| Total bits | {round(s['L_shannon'] * n)} | {round(s['L_huffman'] * n)} |
| Compression vs 8-bit ASCII ({8 * n} bits) | {8 / s['L_shannon']:.2f} : 1 | {8 / s['L_huffman']:.2f} : 1 |
| Compression vs fixed-length ({s['fixed_length']} bits/symbol) | {s['fixed_length'] / s['L_shannon']:.2f} : 1 | {s['fixed_length'] / s['L_huffman']:.2f} : 1 |

**{n}** symbols, **{len(s['counts'])}** distinct.  Transmitting with **{method}** coding.

### Channel
Source bits: **{len(o['source_bits'])}** → after {rep['code']} (+{o['pad']} padding bits): **{len(o['coded'])}** bits
· Eb/N0 per channel bit = **{snr} dB** · measured BER = **{ch['ber']:.5f}** (theory {ch['theoretical_ber']:.5f})
· bit errors in channel: **{len(ch['error_positions'])}**

### Decoded text
| | character errors |
|---|---|
| Without Hamming correction | {char_errors(text, o['decoded_noisy'])} |
| With Hamming correction | {char_errors(text, o['decoded_corrected'])} |
"""
    err_list = ", ".join(map(str, ch["error_positions"][:60])) or "none"
    if len(ch["error_positions"]) > 60:
        err_list += ", …"
    return (
        status_md(rep), summary, table,
        o["source_bits"][:3000] + (" …" if len(o["source_bits"]) > 3000 else ""),
        bit_highlight(ch["bits"], ch["error_positions"]),
        f"Error positions in the coded bitstream: {err_list}",
        channel_figure(ch),
        o["decoded_clean"],
        text_diff(text, o["decoded_noisy"]),
        text_diff(text, o["decoded_corrected"]),
        hamming_df(rep),
    )


# ----------------------------------------------------------------------------
# Image tab
# ----------------------------------------------------------------------------
def ycbcr_figure(ycc, err_noisy, err_fixed):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    for ax, k, name in zip(axes[:3], range(3), ("Y (luminance)", "Cb", "Cr")):
        ax.imshow(ycc[..., k], cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
    for ax, e, name in ((axes[3], err_noisy, "|error| without Hamming"),
                        (axes[4], err_fixed, "|error| with Hamming")):
        ax.imshow(e, cmap="hot", vmin=0, vmax=255)
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.close(fig)
    return fig


def image_handler(img, quality, subsample, max_side, restart, hamming, snr, seed):
    if img is None:
        raise gr.Error("Please upload an image.")
    o = run_image(img, int(quality), subsample, HAMMING_CHOICES[hamming], snr, int(seed),
                  int(max_side), int(restart))
    enc, meta, ch, rep = o["jpeg"], o["jpeg"]["meta"], o["channel"], o["report"]
    H, W = o["rgb"].shape[:2]
    raw_bits = H * W * 24
    comp_bits = len(enc["bits"])

    # sample 8x8 luminance block from the centre of the image
    Y = enc["components"]["Y"]
    bh, bw = Y["shape"][0] // 8, Y["shape"][1] // 8
    b = (bh // 2) * bw + bw // 2
    q = Y["quant"][b]
    zz = q.ravel()[jpeg.ZIGZAG]
    prev_dc = int(Y["quant"][b - 1].ravel()[0]) if b > 0 else 0
    lines = [f"Zigzag sequence: {zz.tolist()}", "",
             f"Run-length symbols (previous block DC = {prev_dc}):"]
    for kind, sym, amp in jpeg.block_symbols(zz, prev_dc):
        cw = meta["tables"][f"Y-{kind}"][sym]
        name = ("EOB" if sym == jpeg.EOB else "ZRL" if sym == jpeg.ZRL else
                f"(run={sym[0]}, size={sym[1]})") if kind == "AC" else f"DC diff size={sym}"
        lines.append(f"  {kind}: {name:<24} huffman={cw:<16} amplitude={amp or '-'}")
    block_txt = "\n".join(lines)

    huff_rows = []
    for t, code in meta["tables"].items():
        for sym, cw in sorted(code.items(), key=lambda kv: (len(kv[1]), kv[1])):
            label = ("EOB" if sym == jpeg.EOB else "ZRL" if sym == jpeg.ZRL else str(sym))
            huff_rows.append([t, label, meta["freqs"][t][sym], cw])
    huff_df = pd.DataFrame(huff_rows, columns=["table", "symbol (size or run/size)", "count", "codeword"])

    ref = enc["reconstructed"].astype(int)
    err_noisy = np.abs(o["img_noisy"].astype(int) - ref).mean(axis=2)
    err_fixed = np.abs(o["img_corrected"].astype(int) - ref).mean(axis=2)

    summary = f"""
### JPEG source coding
Image **{W}×{H}**, quality **{quality}**, chroma subsampling **{'4:2:0' if subsample else '4:4:4'}**,
restart interval **{f'{int(restart)} blocks' if restart else 'off'}**
| | value |
|---|---|
| Raw size (24 bits/pixel) | {raw_bits:,} bits |
| Compressed bitstream | {comp_bits:,} bits ({comp_bits / (H * W):.3f} bits/pixel) |
| Compression ratio | {raw_bits / comp_bits:.2f} : 1 |
| PSNR of JPEG reconstruction (no channel) | {o['psnr_jpeg']:.2f} dB |

### Channel
{rep['code']} → {len(o['coded']):,} transmitted bits · Eb/N0 per channel bit = **{snr} dB**
· measured BER = **{ch['ber']:.5f}** (theory {ch['theoretical_ber']:.5f}) · bit errors: **{len(ch['error_positions']):,}**

| Received image | PSNR vs original | data bit errors |
|---|---|---|
| Without Hamming correction | {o['psnr_noisy']:.2f} dB | {rep['data_bit_errors_without_hamming']:,} |
| With Hamming correction | {o['psnr_corrected']:.2f} dB | {rep['data_bit_errors_after_hamming']:,} |
"""
    return (
        status_md(rep), summary,
        o["rgb"], enc["reconstructed"], o["img_noisy"], o["img_corrected"],
        ycbcr_figure(enc["ycbcr"], err_noisy, err_fixed),
        matrix_df(meta["qY"]), matrix_df(meta["qC"]),
        matrix_df(Y["blocks"][b] + 128), matrix_df(Y["dct"][b], "{:.1f}"),
        matrix_df(q), matrix_df(q * meta["qY"]),
        matrix_df(np.clip(jpeg.idct2(q * meta["qY"]) + 128, 0, 255)),
        block_txt, huff_df,
        channel_figure(ch), hamming_df(rep),
    )


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
def channel_controls():
    with gr.Row():
        hamming = gr.Dropdown(list(HAMMING_CHOICES), value="Hamming (7,4)", label="Channel code")
        snr = gr.Slider(-2, 14, value=5, step=0.5, label="Channel SNR Eb/N0 (dB)")
        seed = gr.Number(0, precision=0, label="Random seed")
    return hamming, snr, seed


ERR_COLORS = {"bit error": "red", "wrong": "red"}

with gr.Blocks(title="Source Coding · AWGN · Hamming") as demo:
    gr.Markdown("# End-to-End Source Coding, AWGN Channel & Hamming Error Correction")

    with gr.Tab("Text (Shannon-Fano / Huffman)"):
        with gr.Row():
            t_text = gr.Textbox(SAMPLE_TEXT, lines=4, label="Enter text", scale=3)
            t_file = gr.File(file_types=[".txt"], label="…or upload a .txt file", scale=1)
        with gr.Row():
            t_method = gr.Radio(["Huffman", "Shannon"], value="Huffman", label="Source code to transmit")
        t_ham, t_snr, t_seed = channel_controls()
        t_btn = gr.Button("Run", variant="primary")

        t_status = gr.Markdown()
        t_summary = gr.Markdown()
        t_table = gr.Dataframe(label="Symbol probabilities and codewords", max_height=400)
        t_src_bits = gr.Textbox(label="Encoded source bitstream", lines=3)
        t_rx_bits = gr.HighlightedText(label=f"Received coded bits (first {MAX_SHOW_BITS}); red = flipped by noise",
                                       color_map=ERR_COLORS, combine_adjacent=True)
        t_err_pos = gr.Markdown()
        t_plot = gr.Plot(label="AWGN channel")
        t_clean = gr.Textbox(label="Decoded text (noise-free channel, check of the decoder)", lines=3)
        t_noisy = gr.HighlightedText(label="Decoded WITHOUT Hamming correction (red = wrong)",
                                     color_map=ERR_COLORS, combine_adjacent=True)
        t_fixed = gr.HighlightedText(label="Decoded WITH Hamming correction (red = wrong)",
                                     color_map=ERR_COLORS, combine_adjacent=True)
        t_ham_df = gr.Dataframe(label="Hamming decoder report")

        t_btn.click(text_handler, [t_text, t_file, t_method, t_ham, t_snr, t_seed],
                    [t_status, t_summary, t_table, t_src_bits, t_rx_bits, t_err_pos, t_plot,
                     t_clean, t_noisy, t_fixed, t_ham_df])

    with gr.Tab("Image (JPEG)"):
        with gr.Row():
            i_img = gr.Image(type="numpy", label="Upload an image (PNG / JPG)", scale=2)
            with gr.Column(scale=1):
                i_quality = gr.Slider(1, 100, value=50, step=1, label="JPEG quality")
                i_sub = gr.Checkbox(True, label="4:2:0 chroma subsampling")
                i_size = gr.Slider(64, 1024, value=256, step=32, label="Resize: max side (pixels)")
                i_rst = gr.Slider(0, 64, value=4, step=1,
                                  label="Restart interval in blocks (0 = off)",
                                  info="Decoder re-synchronises after a bit error, keeping damage local")
        i_ham, i_snr, i_seed = channel_controls()
        i_btn = gr.Button("Run", variant="primary")

        i_status = gr.Markdown()
        i_summary = gr.Markdown()
        with gr.Row():
            i_orig = gr.Image(label="Original")
            i_jpeg = gr.Image(label="JPEG reconstructed (no channel)")
            i_noisy = gr.Image(label="Received WITHOUT Hamming")
            i_fixed = gr.Image(label="Received WITH Hamming")
        i_ycc = gr.Plot(label="YCbCr components and error maps")
        with gr.Accordion("JPEG intermediate matrices", open=True):
            with gr.Row():
                i_qy = gr.Dataframe(label="Luminance quantization table (scaled)")
                i_qc = gr.Dataframe(label="Chrominance quantization table (scaled)")
            gr.Markdown("**Sample 8×8 luminance block (centre of the image)**")
            with gr.Row():
                i_blk = gr.Dataframe(label="1. Pixel values (Y)")
                i_dct = gr.Dataframe(label="2. DCT coefficients (after −128 shift)")
                i_qnt = gr.Dataframe(label="3. Quantized = round(DCT / Q)")
            with gr.Row():
                i_deq = gr.Dataframe(label="4. Dequantized = quantized × Q")
                i_rec = gr.Dataframe(label="5. Reconstructed pixels (IDCT + 128)")
            i_rle = gr.Textbox(label="Zigzag, run-length and Huffman coding of the sample block", lines=10)
            i_huff = gr.Dataframe(label="Huffman tables (entropy coding)", max_height=350)
        i_plot = gr.Plot(label="AWGN channel")
        i_ham_df = gr.Dataframe(label="Hamming decoder report")

        i_btn.click(image_handler, [i_img, i_quality, i_sub, i_size, i_rst, i_ham, i_snr, i_seed],
                    [i_status, i_summary, i_orig, i_jpeg, i_noisy, i_fixed, i_ycc,
                     i_qy, i_qc, i_blk, i_dct, i_qnt, i_deq, i_rec, i_rle, i_huff,
                     i_plot, i_ham_df])


if __name__ == "__main__":
    demo.launch(share=True)
