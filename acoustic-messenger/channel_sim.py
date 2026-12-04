"""Simulated acoustic channel: lets you test the receiver and form predictions
before (and in addition to) real speaker -> microphone recordings.

Effects (each optional):
  delay          unknown start time, like pressing record early
  gain           quieter signal (distance)
  echo/reverb    room reflections that smear bit boundaries
  noise          white noise at a chosen SNR (dB, measured over the data)
  interference   an extra tone (e.g. someone whistling) or babble-like noise
  clock drift    speaker and mic sample clocks differ by some ppm

Example:
  python channel_sim.py tx_32.wav rx_sim.wav --snr 5 --reverb 0.3 --delay 0.7
Simulation does NOT replace the real recordings the project requires.
"""
import argparse
import numpy as np
from scipy.signal import resample_poly, fftconvolve, butter, sosfilt
import common as C


def room_impulse_response(fs, rt60, rng):
    """Very simple reverb: direct path + exponentially decaying random tail."""
    n = int(rt60 * fs)
    if n < 2:
        return np.array([1.0])
    t = np.arange(n) / fs
    tail = rng.normal(size=n) * np.exp(-6.9 * t / rt60)   # -60 dB at rt60
    tail[: int(0.003 * fs)] = 0                           # first reflection after ~3 ms
    h = 0.3 * tail / np.sqrt(np.sum(tail ** 2))
    h[0] = 1.0
    return h


def apply_channel(x, fs, delay=0.0, gain=1.0, rt60=0.0, snr_db=None,
                  interf_f=None, interf_level=0.0, babble_level=0.0,
                  drift_ppm=0.0, seed=None):
    rng = np.random.default_rng(seed)
    y = x.copy()
    if rt60 > 0:
        y = fftconvolve(y, room_impulse_response(fs, rt60, rng))[: len(y)]
    if drift_ppm:
        # resample by (1 + ppm*1e-6) using a rational approximation
        up = 100000
        down = int(round(up * (1 + drift_ppm * 1e-6)))
        y = resample_poly(y, up, down)
    y = gain * y
    y = np.concatenate([np.zeros(int(delay * fs)), y])
    sig_power = np.mean(y[np.abs(y) > 1e-4] ** 2) if np.any(np.abs(y) > 1e-4) else 1e-6
    t = np.arange(len(y)) / fs
    if interf_f:
        y = y + interf_level * np.sqrt(2 * sig_power) * np.sin(2 * np.pi * interf_f * t + rng.uniform(0, 6.28))
    if babble_level:
        sos = butter(4, [300, 3400], btype="band", fs=fs, output="sos")   # speech-band noise
        b = sosfilt(sos, rng.normal(size=len(y)))
        b *= (1 + 0.8 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6.28)))  # syllable-like rhythm
        y = y + babble_level * np.sqrt(sig_power) * b / np.std(b)
    if snr_db is not None:
        noise_power = sig_power / 10 ** (snr_db / 10)
        y = y + rng.normal(scale=np.sqrt(noise_power), size=len(y))
    peak = np.max(np.abs(y))
    return y / peak * 0.9 if peak > 1 else y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inp"); p.add_argument("out")
    p.add_argument("--delay", type=float, default=0.0, help="extra silence at start (s)")
    p.add_argument("--gain", type=float, default=0.5)
    p.add_argument("--reverb", type=float, default=0.0, help="RT60 in seconds, e.g. 0.3")
    p.add_argument("--snr", type=float, default=None, help="white-noise SNR in dB")
    p.add_argument("--interf-f", type=float, default=None, help="interfering tone frequency (Hz)")
    p.add_argument("--interf-level", type=float, default=1.0, help="interfering tone amplitude relative to signal")
    p.add_argument("--babble", type=float, default=0.0, help="speech-band noise level relative to signal")
    p.add_argument("--drift-ppm", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    fs, x = C.read_wav(a.inp)
    y = apply_channel(x, fs, a.delay, a.gain, a.reverb, a.snr, a.interf_f, a.interf_level,
                      a.babble, a.drift_ppm, a.seed)
    C.write_wav(a.out, y, fs)
    print(f"Wrote {a.out} ({len(y) / fs:.2f}s)")


if __name__ == "__main__":
    main()
