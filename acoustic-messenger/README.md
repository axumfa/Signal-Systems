# Acoustic Messenger (IUT Signals and Systems, Fall 2026, Option A)

Send bits from one laptop's speaker to another laptop's microphone using two tones
(bit 0 = 1000 Hz, bit 1 = 2000 Hz, 0.1 s per bit), recover them, and report the bit error rate.

## Setup

```
pip install -r requirements.txt
```

Python 3.9+. `sounddevice` is only needed if you want to play or record from Python.
Any recorder app that saves WAV (Audacity, Voice Recorder) also works.

## Files

| File | What it does |
|---|---|
| `dft.py` | Direct DFT (loop and matrix form), checked against `numpy.fft` on short signals. Plots for leakage and for interval length vs. frequency resolution. |
| `transmitter.py` | Bits, text or random bits to a WAV file, plus `<name>.bits.txt` holding the sent bits. Keeps the phase continuous, so "11" is one unbroken 0.2 s tone. Adds an optional 3 kHz start marker. |
| `receiver.py` | Recording to bits. For each bit interval it compares the spectrum magnitude near 1 kHz and near 2 kHz. Prints the BER and saves the waveform, spectrogram, spectrum and per-bit decision plots. |
| `channel_sim.py` | Fake room: delay, echo, noise, an interfering tone, babble, clock drift. Use it for predictions and debugging only. It is **not** a substitute for real recordings. |
| `experiments.py` | Simulates each experiment factor (prediction) and generates the real transmit files plus a trial log. |
| `batch_decode.py` | Decodes every real recording in a trial log, saves `results_<factor>.csv`, a BER plot and per-trial plots. Failed trials are kept. |
| `record.py` | Optional microphone recorder. |
| `examples/` | `tx_1011.wav` (the slide-4 example), `tx_32.wav` (32 random bits), `sim_rec_32.wav` (the same 32 bits through the simulated room). |
| `results/` | Simulation results for all five factors (CSV + PNG). |

## Quick start

```
python dft.py                                             # 1. DFT validation, must print ALL PASS
python transmitter.py --random 32 --seed 7 -o tx_32.wav   # 2. make a message
#   play tx_32.wav on laptop 1 and record on laptop 2 as rec.wav (start recording first)
python receiver.py rec.wav --expected tx_32.bits.txt --plots plots/first   # 3. decode
```

If the automatic start detection fails (for example, the marker was cut off), find where the
first data tone starts in the spectrogram plot and pass it by hand. The brief allows this.

```
python receiver.py rec.wav --expected tx_32.bits.txt --start 1.52 --refine
```

`--refine` searches about ±half a bit around the start for the clearest decisions.
`--guard 0.1` ignores the outer 10% of each interval, which helps when echoes smear the boundaries.
`--text` decodes ASCII if you sent `--text "..."`.

## How the receiver decides (for the oral questions)

1. **Find the start.** The marker is a 0.3 s, 3 kHz tone. Multiplying by e^(−j2π·3000·t) shifts it to 0 Hz.
   Averaging over 0.3 s is a very narrow low-pass filter (about 3 Hz wide), so the average peaks where
   the window lines up with the marker. Data starts 0.3 s + 0.2 s after that point.
2. **Cut the data into intervals** of `bit_dur` seconds (4800 samples at 48 kHz for 0.1 s).
3. **Take the spectrum of each interval**: apply a Hann window to reduce leakage, take an FFT
   zero-padded for a smooth curve, and normalise so that a tone of amplitude A gives about A.
   The bin spacing of the un-padded DFT is fs/N = 1/T = 10 Hz for a 0.1 s interval.
4. **Decide**: M1 = largest magnitude near 2 kHz and M0 = largest near 1 kHz. The bit is 1 if M1 > M0.
   Confidence = |M1 − M0| / (M1 + M0).
5. **BER** = incorrect bits / transmitted bits. Missing bits count as errors.

The key link between interval duration and detection is that a T-second interval resolves
frequencies about 1/T apart. Shorter bits give a wider main lobe and more energy smeared from echoes
across bit boundaries, so the two tones become harder to tell apart.

## Running the three experiments

Each student owns one factor. Pick three of:
`bit_duration`, `tone_separation`, `interference`, `distance`, `timing_offset`
(see `python experiments.py list`).

For each factor:

1. **Predict.** Write the prediction down first, then run `python experiments.py simulate <factor>`
   and compare. `results/` already holds these simulations. Real rooms are worse than the
   simulation (colored noise, speaker distortion, echoes), so expect the real breakdown to come earlier.
2. **Generate.** `python experiments.py make-tx <factor>` writes 5 settings × 3 trials
   (fresh random 32 bits each) to `real/<factor>/` with a `trial_log.csv`.
3. **Record.** Play each `*_tx.wav` on laptop 1, record on laptop 2, and save the file under the name in the
   `recording` column, in the same folder. Keep everything else fixed (volume, distance, room).
   Use `notes` for the conditions. For `distance` and `interference`, the transmit file is the same for every setting;
   you change the physical setup instead (for example 0.5 / 1 / 2 / 4 m, or a fan, music, someone talking, or a phone playing 1 kHz).
   `timing_offset` reuses one clean set of recordings, and the decoder shifts the start by `start_offset_bits`.
4. **Decode.** Run `python batch_decode.py real/<factor>/trial_log.csv`, then use `ber_<factor>.png`,
   `results_<factor>.csv` and `plots/` in the presentation.
5. **Explain** the result with the spectrum plots, and keep at least one failed trial with its cause.

### What the simulation predicts (baseline: 0.1 s bits, 1 and 2 kHz, SNR 10 dB, reverb 0.25 s)

| Factor | Simulated outcome |
|---|---|
| Bit duration | Reliable down to 5 ms. Fails at 2 ms and below (BER ≈ 0.4–0.5) because echoes and a ~500 Hz-wide main lobe swamp the decision. |
| Tone separation | Fine down to 3 Hz in the ideal simulation and fails at 1 Hz, below 1/T = 10 Hz resolution. Expect real failure much earlier because of speaker and room effects. |
| Interference | A tone exactly at 1 kHz (2× louder) gives BER ≈ 0.5: every interval looks like a 0. Tones at 1.5 or 3.5 kHz and broadband babble do no harm. |
| Distance (as SNR) | Robust down to −20 dB broadband SNR, then breaks (−25 dB: 6%, −30 dB: 37%). The 0.1 s interval collects a lot of signal energy per bin. |
| Timing offset | No errors up to 0.4 bit; at 0.5 bit BER ≈ 0.3, because each window holds half of two different bits. |

## Suggested team split and timeline

| Who | Owns | Also |
|---|---|---|
| Student 1 | Experiment 1 (suggested: `bit_duration`) | Transmitter, demo script |
| Student 2 | Experiment 2 (suggested: `interference` or `distance`) | Receiver, sync, plots |
| Student 3 | Experiment 3 (suggested: `timing_offset` or `tone_separation`) | DFT validation, slides |

1. **Week 1:** everyone runs the quick start on their own laptops and gets a first real 32-bit recording decoded. Fix volume and distance for the baseline.
2. **Week 2:** each student predicts, records and decodes their experiment (≥3 settings × 3 trials). Keep failed runs.
3. **Week 3:** slides covering the system diagram, DFT validation, the 3 experiments, the success and failure cases, plus the contribution and AI-use statement. Rehearse the live demo (send a new bit sequence with the established settings).
4. Before the oral, every student should be able to explain the whole signal path without notes, and predict what changes if bit duration, tone spacing, or the start time changes.

## AI-use statement (fill in)

This code was developed with help from Claude (Anthropic). The team checked it by running
`dft.py` against `numpy.fft`, by decoding known bit sequences, and by reviewing each function.
List each member's own changes and contributions here.
