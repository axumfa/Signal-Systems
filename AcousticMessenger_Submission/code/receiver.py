"""Receiver: recorded WAV -> bits, BER and plots.

For every bit interval it measures the spectrum magnitude near F0 and near F1
and decides 1 if the F1 magnitude is larger (as on slide 5 of the announcement).

Start of the data:
  --start S      manual: data starts S seconds into the recording (allowed by the brief)
  (default)      automatic: find the 3 kHz marker that transmitter.py puts before the data
  --refine       after either, search a small window for the best bit alignment

Examples:
  python receiver.py rec.wav --expected tx_32.bits.txt
  python receiver.py rec.wav --start 1.23 --expected tx_32.bits.txt --nbits 32
  python receiver.py rec.wav --guard 0.1 --plots plots/trial01
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C


def tone_magnitude(seg, fs, f, half_bw, nfft):
    """Largest normalised |FFT| within f +/- half_bw (Hz) for one interval."""
    w = np.hanning(len(seg))
    X = np.abs(np.fft.rfft(seg * w, nfft)) / (np.sum(w) / 2)   # pure tone of amp A -> ~A
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    band = (freqs >= f - half_bw) & (freqs <= f + half_bw)
    if not band.any():                       # tolerance narrower than one bin
        return X[np.argmin(np.abs(freqs - f))]
    return X[band].max()


def interval_magnitudes(x, fs, start, nbits, bit_dur, f0, f1, guard=0.0, half_bw=None):
    """Return arrays M0, M1 (one value per bit) and the interval edges in samples.

    guard: fraction of each interval ignored at both ends (0..0.4). Helps when
           bit boundaries are smeared by echoes or a small timing error.
    """
    spb = bit_dur * fs
    if half_bw is None:   # tolerance around each tone; keep it below half the tone spacing
        half_bw = min(abs(f1 - f0) / 2 * 0.8, max(25.0, 1 / bit_dur))
    nseg = int(spb * (1 - 2 * guard))
    nfft = max(4096, (1 << int(np.ceil(np.log2(max(nseg, 2))))) * 4)   # zero-pad for a smooth spectrum
    M0, M1, edges = [], [], []
    for i in range(nbits):
        a = int(round(start * fs + i * spb + guard * spb))
        b = a + nseg
        if a < 0 or b > len(x):
            break
        seg = x[a:b]
        M0.append(tone_magnitude(seg, fs, f0, half_bw, nfft))
        M1.append(tone_magnitude(seg, fs, f1, half_bw, nfft))
        edges.append(int(round(start * fs + i * spb)))
    return np.array(M0), np.array(M1), np.array(edges)


def find_marker_start(x, fs, marker_f=C.MARKER_F, marker_dur=C.MARKER_DUR):
    """Time (s) where the 3 kHz marker begins.

    Shift the marker to 0 Hz by multiplying with exp(-j 2 pi f t), then average
    over exactly one marker length (a matched filter for a tone of unknown phase).
    The average is largest when the window lines up with the marker. A long
    window has a very narrow bandwidth (~1/0.3 s = 3 Hz), so broadband noise and
    speech barely affect it.
    """
    t = np.arange(len(x)) / fs
    bb = x * np.exp(-2j * np.pi * marker_f * t)
    nm = int(marker_dur * fs)
    csum = np.concatenate([[0], np.cumsum(bb)])
    env = np.abs(csum[nm:] - csum[:-nm]) / nm      # env[i] = |mean of bb[i:i+nm]|
    return np.argmax(env) / fs, env


def auto_start(x, fs):
    m, env = find_marker_start(x, fs)
    return m + C.MARKER_DUR + C.GAP_DUR, m, env


def refine_start(x, fs, start, nbits, bit_dur, f0, f1, guard, search=0.5, steps=41):
    """Try start offsets within +/- search*bit_dur; keep the one with the clearest decisions."""
    best, best_score = start, -1
    for d in np.linspace(-search, search, steps) * bit_dur:
        M0, M1, _ = interval_magnitudes(x, fs, start + d, nbits, bit_dur, f0, f1, guard)
        if len(M0) < nbits:
            continue
        score = np.mean(np.abs(M1 - M0) / (M1 + M0 + 1e-12))
        if score > best_score:
            best, best_score = start + d, score
    return best


def decode(x, fs, nbits, bit_dur=C.BIT_DUR, f0=C.F0, f1=C.F1, start=None,
           guard=0.0, refine=False):
    """Full receiver. Returns dict with bits, magnitudes, start, etc."""
    marker = None
    if start is None:
        start, marker, _ = auto_start(x, fs)
    if refine:
        start = refine_start(x, fs, start, nbits, bit_dur, f0, f1, guard)
    M0, M1, edges = interval_magnitudes(x, fs, start, nbits, bit_dur, f0, f1, guard)
    bits = (M1 > M0).astype(int)
    conf = np.abs(M1 - M0) / (M1 + M0 + 1e-12)   # 0 = coin flip, 1 = clear decision
    return dict(bits=bits, M0=M0, M1=M1, conf=conf, start=start, marker=marker, edges=edges)


def make_plots(x, fs, res, bit_dur, f0, f1, expected, prefix):
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    t = np.arange(len(x)) / fs
    start, n = res["start"], len(res["bits"])
    end = start + n * bit_dur

    # Waveform with bit boundaries
    fig, ax = plt.subplots(2, 1, figsize=(12, 6))
    ax[0].plot(t, x, lw=0.5)
    ax[0].axvspan(start, end, color="orange", alpha=0.15, label="decoded data region")
    if res["marker"] is not None:
        ax[0].axvline(res["marker"], color="r", ls="--", label="marker detected")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Amplitude"); ax[0].legend(); ax[0].set_title("Received waveform")
    zoom = (t >= start) & (t <= start + min(4, n) * bit_dur)
    ax[1].plot(t[zoom], x[zoom], lw=0.6)
    for k in range(min(4, n) + 1):
        ax[1].axvline(start + k * bit_dur, color="k", ls=":")
    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Amplitude"); ax[1].set_title("First bit intervals (dotted = bit boundaries)")
    fig.tight_layout(); fig.savefig(prefix + "_waveform.png", dpi=120); plt.close(fig)

    # Spectrogram
    fig, ax = plt.subplots(figsize=(12, 4))
    with np.errstate(divide="ignore"):
        ax.specgram(x, NFFT=2048, Fs=fs, noverlap=1536, cmap="magma")
    ax.set_ylim(0, 4000); ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram of recording")
    for f in (f0, f1):
        ax.axhline(f, color="c", ls="--", lw=0.7)
    fig.tight_layout(); fig.savefig(prefix + "_spectrogram.png", dpi=120); plt.close(fig)

    # Spectrum of the data region
    seg = x[int(start * fs):int(end * fs)]
    if len(seg) > 0:
        X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) / (len(seg) / 4)
        fr = np.fft.rfftfreq(len(seg), 1 / fs)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(fr, 20 * np.log10(X + 1e-9))
        ax.set_xlim(0, 5000); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
        ax.set_title(f"Spectrum of data region (peaks expected at {f0:g} and {f1:g} Hz)")
        fig.tight_layout(); fig.savefig(prefix + "_spectrum.png", dpi=120); plt.close(fig)

    # Per-interval decision magnitudes
    fig, ax = plt.subplots(figsize=(max(8, n * 0.3), 4))
    idx = np.arange(n)
    ax.bar(idx - 0.2, res["M0"], 0.4, label=f"near {f0:g} Hz (bit 0)")
    ax.bar(idx + 0.2, res["M1"], 0.4, label=f"near {f1:g} Hz (bit 1)")
    if expected is not None:
        m = min(n, len(expected))
        for i in np.where(res["bits"][:m] != expected[:m])[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.2)
    ax.set_xlabel("Bit index"); ax.set_ylabel("Magnitude"); ax.legend()
    ax.set_title("Magnitude near each tone per bit interval (red = bit error)")
    fig.tight_layout(); fig.savefig(prefix + "_decisions.png", dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wav")
    p.add_argument("--expected", help="file with the sent bits (made by transmitter.py)")
    p.add_argument("--nbits", type=int, help="number of bits (default: length of --expected)")
    p.add_argument("--start", type=float, help="manual data start time in seconds")
    p.add_argument("--refine", action="store_true", help="fine-tune bit alignment")
    p.add_argument("--f0", type=float, default=C.F0)
    p.add_argument("--f1", type=float, default=C.F1)
    p.add_argument("--bit-dur", type=float, default=C.BIT_DUR)
    p.add_argument("--guard", type=float, default=0.0, help="fraction of each interval to skip at both edges")
    p.add_argument("--plots", help="save plots with this path prefix, e.g. plots/trial01")
    p.add_argument("--text", action="store_true", help="also print bits as ASCII text")
    a = p.parse_args()

    fs, x = C.read_wav(a.wav)
    expected = C.load_bits(a.expected) if a.expected else None
    nbits = a.nbits or (len(expected) if expected is not None else None)
    if nbits is None:
        p.error("give --nbits or --expected")

    res = decode(x, fs, nbits, a.bit_dur, a.f0, a.f1, a.start, a.guard, a.refine)
    print(f"Recording: {a.wav}  fs={fs} Hz  length={len(x) / fs:.2f}s")
    if res["marker"] is not None:
        print(f"Marker found at {res['marker']:.3f}s")
    print(f"Data start used: {res['start']:.4f}s")
    print(f"Decoded bits ({len(res['bits'])}): {C.bits_to_str(res['bits'])}")
    if a.text:
        print("As text:", C.text_from_bits(res["bits"]))
    print(f"Weakest decision confidence: {res['conf'].min():.2f} (0 = coin flip, 1 = perfectly clear)")
    if expected is not None:
        errs, rate = C.ber(expected, res["bits"])
        print(f"Expected bits    ({len(expected)}): {C.bits_to_str(expected)}")
        print(f"Bit errors: {errs}/{len(expected)}   BER = {rate:.4f}")
    if a.plots:
        make_plots(x, fs, res, a.bit_dur, a.f0, a.f1, expected, a.plots)
        print(f"Plots saved with prefix {a.plots}_*.png")


if __name__ == "__main__":
    main()
