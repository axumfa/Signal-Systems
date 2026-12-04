"""Transmitter: bits -> two-tone (FSK) WAV file.

bit 0 -> F0 Hz, bit 1 -> F1 Hz, each bit lasts BIT_DUR seconds.
Phase is kept continuous, so consecutive equal bits form one unbroken tone
(e.g. the final "11" in 1011 is a single 0.2 s tone, as in the announcement).

Examples:
  python transmitter.py --bits 1011 -o tx_1011.wav
  python transmitter.py --random 32 --seed 7 -o tx_32.wav
  python transmitter.py --text "Hi IUT" -o tx_text.wav --bit-dur 0.05
  python transmitter.py --random 32 --no-sync -o tx_plain.wav   (no preamble)
  python transmitter.py --random 32 --play                       (also play it)

It writes <out>.wav and <out>.bits.txt (the sent bits, for computing BER).
"""
import argparse
import numpy as np
import common as C


def fsk_signal(bits, fs=C.FS, f0=C.F0, f1=C.F1, bit_dur=C.BIT_DUR, amp=0.8):
    """Continuous-phase FSK waveform for the given bits."""
    spb = int(round(bit_dur * fs))              # samples per bit
    freqs = np.repeat(np.where(np.asarray(bits) == 1, f1, f0), spb)
    phase = 2 * np.pi * np.cumsum(freqs) / fs   # integrate frequency -> no phase jumps
    return amp * np.sin(phase)


def fade(x, fs, ms=5):
    """Short raised-cosine fade in/out to avoid clicks from the speaker."""
    n = min(int(fs * ms / 1000), len(x) // 2)
    if n > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        x = x.copy(); x[:n] *= w; x[-n:] *= w[::-1]
    return x


def build_transmission(bits, fs=C.FS, f0=C.F0, f1=C.F1, bit_dur=C.BIT_DUR,
                       sync=True, amp=0.8):
    """Full audio: [silence][marker][gap][data][silence].

    Returns (audio, data_start_seconds).
    """
    sil = lambda d: np.zeros(int(round(d * fs)))
    data = fade(fsk_signal(bits, fs, f0, f1, bit_dur, amp), fs)
    if sync:
        t = np.arange(int(round(C.MARKER_DUR * fs))) / fs
        marker = fade(amp * np.sin(2 * np.pi * C.MARKER_F * t), fs)
        parts = [sil(C.LEAD_SILENCE), marker, sil(C.GAP_DUR), data, sil(C.TAIL_SILENCE)]
        start = C.LEAD_SILENCE + C.MARKER_DUR + C.GAP_DUR
    else:
        parts = [sil(C.LEAD_SILENCE), data, sil(C.TAIL_SILENCE)]
        start = C.LEAD_SILENCE
    return np.concatenate(parts), start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bits", help="bit string, e.g. 1011")
    src.add_argument("--text", help="ASCII text, sent as 8 bits per character")
    src.add_argument("--random", type=int, metavar="N", help="N random bits")
    p.add_argument("--seed", type=int, default=None, help="seed for --random")
    p.add_argument("-o", "--out", default="tx.wav")
    p.add_argument("--fs", type=int, default=C.FS)
    p.add_argument("--f0", type=float, default=C.F0)
    p.add_argument("--f1", type=float, default=C.F1)
    p.add_argument("--bit-dur", type=float, default=C.BIT_DUR)
    p.add_argument("--amp", type=float, default=0.8)
    p.add_argument("--no-sync", action="store_true", help="omit the 3 kHz start marker")
    p.add_argument("--play", action="store_true", help="play through the speaker (needs sounddevice)")
    a = p.parse_args()

    if a.bits:
        bits = C.bits_from_string(a.bits)
    elif a.text:
        bits = C.bits_from_text(a.text)
    else:
        bits = np.random.default_rng(a.seed).integers(0, 2, a.random)

    x, start = build_transmission(bits, a.fs, a.f0, a.f1, a.bit_dur, not a.no_sync, a.amp)
    C.write_wav(a.out, x, a.fs)
    bits_path = a.out.rsplit(".", 1)[0] + ".bits.txt"
    C.save_bits(bits_path, bits)
    print(f"Wrote {a.out}: {len(bits)} bits, {a.bit_dur}s/bit, f0={a.f0} Hz, f1={a.f1} Hz, "
          f"total {len(x) / a.fs:.2f}s, data starts at {start:.3f}s in this file")
    print(f"Sent bits saved to {bits_path}: {C.bits_to_str(bits)}")

    if a.play:
        import sounddevice as sd
        sd.play(x, a.fs); sd.wait()


if __name__ == "__main__":
    main()
