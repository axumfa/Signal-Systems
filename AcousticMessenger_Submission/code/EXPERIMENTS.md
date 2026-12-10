# Acoustic Messenger: Experiments

The brief says: **"Choose three. Each student leads one."**

Every experiment must have:
- a written prediction made **before** running it
- **at least 3 settings**, with **3 trials per setting**
- only **one factor changed**; everything else stays at the baseline
- waveforms, labelled spectra and a performance (BER) plot
- at least one difficult or failed case, with its cause explained

**Baseline (keep fixed unless it is the factor you are testing):**
0 = 1000 Hz, 1 = 2000 Hz, 0.1 s per bit, 32 random bits, same two laptops, same volume, about 1 m apart, quiet room.

**Common commands (from the `acoustic-messenger` folder):**
```
python experiments.py simulate <factor>     # simulated prediction -> results/sim_<factor>.png
python experiments.py make-tx  <factor>     # transmit files + trial_log.csv in real/<factor>/
# play each *_tx.wav on laptop 1, record on laptop 2, save it under the name in the "recording" column
python batch_decode.py real/<factor>/trial_log.csv   # BER table, BER plot, per-trial plots
```

---

## 1. Bit duration
**Question:** How fast can you transmit reliably?

**What to do**
1. Predict the shortest bit duration that still gives BER ≈ 0. Hint: a T-second interval only separates frequencies about 1/T apart, and room echoes smear the start of each bit.
2. Settings: 100 ms, 20 ms, 5 ms, 2 ms, 1 ms (the minimum is 3 settings).
3. Run `make-tx bit_duration`, record all 15 files, and run `batch_decode`.
4. Plot BER against bit duration. Show the spectrum of one bit interval at 100 ms and at 2 ms side by side.

**Explain:** why shorter intervals widen the spectral peaks and let echoes from the previous bit leak in, and where the breakdown happened. Name the bit rate (bits/s) that was still reliable.

---

## 2. Tone separation
**Question:** How close can the frequencies be?

**What to do**
1. Keep bit 0 at 1000 Hz and move bit 1 closer. Predict when errors start, using frequency resolution ≈ 1/T = 10 Hz for 0.1 s bits.
2. Settings: 1000 Hz apart (1000 / 2000), 50 Hz, 10 Hz, 3 Hz, 1 Hz.
3. Run `make-tx tone_separation`, record, and run `batch_decode`.
4. Plot BER against separation. Show interval spectra where the two peaks are clearly apart and where they merge.

**Explain:** the main lobe width, leakage, and why the window (Hann) matters. Explain why the real room breaks earlier than the simulation, if it does.

---

## 3. Background interference
**Question:** Which interference causes decoding errors?

**What to do**
1. Predict which sounds hurt and which don't. Think about whether the interference has energy near 1 kHz or 2 kHz.
2. Settings (play the same transmit file each time; only the background changes):
   - none (quiet room)
   - a tone away from the data tones, e.g. 3.5 kHz from a phone tone-generator app
   - a tone between the tones, e.g. 1.5 kHz
   - a tone exactly at 1 kHz (or 2 kHz)
   - speech or music playing nearby
3. Run `make-tx interference`, record each setting while the interference plays, and write what was playing in the `notes` column. Then run `batch_decode`.
4. Plot BER for each interference type. Show a spectrogram with the interference visible.

**Explain:** why a tone on a data frequency causes errors (it adds to M0 or M1 in every interval) and why a tone elsewhere does not.

---

## 4. Distance or position
**Question:** How does the acoustic path affect reception?

**What to do**
1. Predict how BER changes as the received signal gets weaker and echoes grow.
2. Settings: 0.5 m, 1 m, 2 m, 4 m (or: facing each other / laptop turned away / behind an obstacle).
3. Run `make-tx distance`, record each setting at its distance, and write the distance or position in `notes`. Then run `batch_decode`.
4. Plot BER against distance. Also report the received amplitude or the confidence value printed by the decoder, since BER may stay 0 while confidence drops.

**Explain:** signal-to-noise ratio, why a 0.1 s interval collects enough energy to survive weak signals, and how reflections (echoes) smear bit boundaries.

---

## 5. Timing offset
**Question:** What happens when the bit boundaries shift?

**What to do**
1. Predict BER when the receiver's start time is wrong by a fraction of a bit.
2. Settings: offset of 0, 0.1, 0.25, 0.4, 0.5 bit.
3. Run `make-tx timing_offset` and record the files once (one clean set). `batch_decode` applies the offset from the `start_offset_bits` column automatically.
4. Plot BER against offset. Show the decision bar chart (`plots/<trial>_decisions.png`) at offset 0 and at 0.5.

**Explain:** why each window holds parts of two bits when shifted, why 0.5 bit is the worst case, and how the start marker plus `--refine` fixes it.

---

## What to hand in for each experiment
- the prediction (written before running)
- `trial_log.csv` and `results_<factor>.csv`, **failed trials included**
- the BER plot, a waveform, a labelled spectrum or spectrogram
- a short explanation of the result and of one difficult or failed case
- the name of the student who led it
