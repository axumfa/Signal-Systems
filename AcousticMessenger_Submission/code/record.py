"""Optional helper: record from the microphone into a WAV (needs `pip install sounddevice`).
Any recorder app (Audacity, phone, Voice Recorder) works too, as long as it saves WAV.

  python record.py rec.wav --seconds 6
"""
import argparse
import common as C

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--seconds", type=float, default=6.0)
p.add_argument("--fs", type=int, default=C.FS)
a = p.parse_args()
import sounddevice as sd
print(f"Recording {a.seconds}s... start the transmitter now")
x = sd.rec(int(a.seconds * a.fs), samplerate=a.fs, channels=1); sd.wait()
C.write_wav(a.out, x[:, 0], a.fs)
print(f"Saved {a.out}")
