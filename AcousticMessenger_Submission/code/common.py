"""Shared settings and helpers for the Acoustic Messenger project.

Defaults follow the course announcement: bit 0 = 1000 Hz, bit 1 = 2000 Hz,
each bit lasts 0.1 s.
"""
import numpy as np
from scipy.io import wavfile

FS = 48_000          # sample rate of generated audio (Hz)
F0 = 1_000.0         # tone for bit 0 (Hz)
F1 = 2_000.0         # tone for bit 1 (Hz)
BIT_DUR = 0.1        # seconds per bit

# Optional sync preamble (lets the receiver find the start automatically).
LEAD_SILENCE = 0.5   # silence before the marker (s)
MARKER_F = 3_000.0   # marker tone frequency (Hz), outside the data tones
MARKER_DUR = 0.3     # marker length (s)
GAP_DUR = 0.2        # silence between marker and first data bit (s)
TAIL_SILENCE = 0.5   # silence after the message (s)


def bits_from_string(s):
    """'1011 0010' -> np.array([1,0,1,1,0,0,1,0])"""
    s = "".join(ch for ch in s if ch in "01")
    if not s:
        raise ValueError("no 0/1 characters in bit string")
    return np.array([int(c) for c in s], dtype=int)


def bits_from_text(text):
    """ASCII text -> bits, 8 bits per character, MSB first."""
    out = []
    for byte in text.encode("ascii"):
        out.extend(int(b) for b in format(byte, "08b"))
    return np.array(out, dtype=int)


def text_from_bits(bits):
    """Inverse of bits_from_text (ignores a trailing partial byte)."""
    chars = []
    for i in range(0, len(bits) - len(bits) % 8, 8):
        val = int("".join(str(int(b)) for b in bits[i:i + 8]), 2)
        chars.append(chr(val) if 32 <= val < 127 else "?")
    return "".join(chars)


def bits_to_str(bits):
    return "".join(str(int(b)) for b in bits)


def load_bits(path):
    with open(path) as f:
        return bits_from_string(f.read())


def save_bits(path, bits):
    with open(path, "w") as f:
        f.write(bits_to_str(bits) + "\n")


def write_wav(path, x, fs=FS):
    """Save float audio in [-1, 1] as 16-bit PCM WAV."""
    x = np.clip(x, -1.0, 1.0)
    wavfile.write(path, fs, (x * 32767).astype(np.int16))


def read_wav(path):
    """Read any PCM/float WAV -> (fs, mono float array in [-1, 1])."""
    fs, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128.0
    else:
        x = x.astype(float)
    if x.ndim == 2:            # stereo -> mono
        x = x.mean(axis=1)
    return fs, x


def ber(sent, received):
    """Bit error rate = incorrect bits / transmitted bits.

    If fewer bits were received than sent, the missing ones count as errors.
    """
    sent = np.asarray(sent, dtype=int)
    received = np.asarray(received, dtype=int)
    n = len(sent)
    m = min(n, len(received))
    errors = int(np.sum(sent[:m] != received[:m])) + (n - m)
    return errors, errors / n
