"""Controlled experiments: simulate first (to make a prediction), then make the
real transmit files and a trial log to fill in while recording.

Each factor changes ONE thing from the baseline, with >= 3 settings x 3 trials,
as the brief requires.

Commands:
  python experiments.py list
  python experiments.py simulate bit_duration           -> results/sim_bit_duration.csv + .png
  python experiments.py make-tx  bit_duration           -> real/bit_duration/*.wav + trial_log.csv
  (record each tx file on the other laptop, put recordings next to them,
   fill the recording column, then)  python batch_decode.py real/bit_duration/trial_log.csv
"""
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C
from transmitter import build_transmission
from channel_sim import apply_channel
from receiver import decode

NBITS = 32
TRIALS = 3

# Baseline conditions for simulations (roughly a quiet room, laptops ~1 m apart)
BASE_TX = dict(f0=C.F0, f1=C.F1, bit_dur=C.BIT_DUR)
BASE_CH = dict(gain=0.5, rt60=0.25, snr_db=10.0)

# Each factor: list of (label, tx overrides, channel overrides, receiver overrides)
FACTORS = {
    "bit_duration": {
        "question": "How fast can you transmit reliably?",
        "settings": [(f"{d * 1000:g} ms", dict(bit_dur=d), {}, {})
                     for d in [0.1, 0.02, 0.005, 0.002, 0.001]],
    },
    "tone_separation": {
        "question": "How close can the frequencies be?",
        "settings": [(f"{df:g} Hz", dict(f1=C.F0 + df), {}, {})
                     for df in [1000, 50, 10, 3, 1]],
    },
    "interference": {
        "question": "Which interference causes decoding errors?",
        "settings": [
            ("none", {}, {}, {}),
            ("tone 3.5 kHz", {}, dict(interf_f=3500, interf_level=2.0), {}),
            ("tone 1.5 kHz", {}, dict(interf_f=1500, interf_level=2.0), {}),
            ("tone 1.0 kHz", {}, dict(interf_f=1000, interf_level=2.0), {}),
            ("babble/speech", {}, dict(babble_level=3.0), {}),
        ],
    },
    "distance": {   # simulated as falling SNR; in the real experiment you move the laptop
        "question": "How does the acoustic path affect reception?",
        "settings": [(f"SNR {s:g} dB", {}, dict(snr_db=s), {}) for s in [10, -10, -20, -25, -30]],
    },
    "timing_offset": {
        "question": "What happens when the bit boundaries shift?",
        "settings": [(f"{o:g} bit", {}, {}, dict(offset=o)) for o in [0, 0.1, 0.25, 0.4, 0.5]],
    },
}


def run_trial(bits, tx, ch, rx, seed):
    txp = {**BASE_TX, **tx}
    x, start = build_transmission(bits, C.FS, txp["f0"], txp["f1"], txp["bit_dur"])
    chp = {**BASE_CH, **ch}
    delay = np.random.default_rng(seed).uniform(0.2, 1.0)
    y = apply_channel(x, C.FS, delay=delay, seed=seed, **chp)
    if "offset" in rx:       # manual start that is wrong by a fraction of a bit
        res = decode(y, C.FS, len(bits), txp["bit_dur"], txp["f0"], txp["f1"],
                     start=start + delay + rx["offset"] * txp["bit_dur"])
    else:
        res = decode(y, C.FS, len(bits), txp["bit_dur"], txp["f0"], txp["f1"])
    return C.ber(bits, res["bits"])[1]


def simulate(factor, outdir="results"):
    spec = FACTORS[factor]
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for si, (label, tx, ch, rx) in enumerate(spec["settings"]):
        for trial in range(1, TRIALS + 1):
            seed = 1000 * trial + 37 * si
            bits = np.random.default_rng(seed).integers(0, 2, NBITS)
            rows.append(dict(factor=factor, setting=label, trial=trial, ber=run_trial(bits, tx, ch, rx, seed)))
        b = [r["ber"] for r in rows if r["setting"] == label]
        print(f"  {label:16s} BER per trial = {', '.join(f'{v:.3f}' for v in b)}   mean = {np.mean(b):.3f}")
    path = f"{outdir}/sim_{factor}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    plot_ber(rows, f"Simulated: {spec['question']}", f"{outdir}/sim_{factor}.png", factor)
    print(f"Saved {path} and {outdir}/sim_{factor}.png")


def plot_ber(rows, title, path, xlabel):
    labels = list(dict.fromkeys(r["setting"] for r in rows))
    vals = [[float(r["ber"]) for r in rows if r["setting"] == l] for l in labels]
    fig, ax = plt.subplots(figsize=(8, 4))
    means = [np.mean(v) for v in vals]
    ax.plot(range(len(labels)), means, "o-", label="mean BER")
    for i, v in enumerate(vals):
        ax.scatter([i] * len(v), v, color="k", s=12, zorder=3, label="trials" if i == 0 else None)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel.replace("_", " ")); ax.set_ylabel("Bit error rate")
    ax.set_ylim(-0.02, 0.6); ax.axhline(0.5, color="r", ls=":", lw=0.8, label="random guessing")
    ax.set_title(title); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def make_tx(factor, outdir="real"):
    """Write one transmit WAV per setting/trial (fresh random bits each) and a trial log."""
    spec = FACTORS[factor]
    d = os.path.join(outdir, factor)
    os.makedirs(d, exist_ok=True)
    log = []
    for si, (label, tx, ch, rx) in enumerate(spec["settings"]):
        txp = {**BASE_TX, **tx}
        for trial in range(1, TRIALS + 1):
            name = f"s{si + 1}_t{trial}"
            bits = np.random.default_rng(100 * si + trial).integers(0, 2, NBITS)
            x, start = build_transmission(bits, C.FS, txp["f0"], txp["f1"], txp["bit_dur"])
            C.write_wav(f"{d}/{name}_tx.wav", x)
            C.save_bits(f"{d}/{name}_tx.bits.txt", bits)
            log.append(dict(trial_id=name, factor=factor, setting=label, trial=trial,
                            tx_wav=f"{name}_tx.wav", bits_file=f"{name}_tx.bits.txt",
                            recording=f"{name}_rec.wav", f0=txp["f0"], f1=txp["f1"],
                            bit_dur=txp["bit_dur"], start="",
                            start_offset_bits=rx.get("offset", ""), notes=""))
    with open(f"{d}/trial_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log[0].keys()); w.writeheader(); w.writerows(log)
    print(f"Wrote {len(log)} transmit files and {d}/trial_log.csv")
    print("Record each *_tx.wav on the other laptop and save it as the name in the 'recording' column.")
    if factor in ("interference", "distance"):
        print("For this factor the transmit files are identical across settings: change the real "
              "condition (interference source / distance) and describe it in 'notes'.")
    if factor == "timing_offset":
        print("Use the same recordings; batch_decode applies the start offset in 'start_offset_bits'.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["list", "simulate", "make-tx"])
    p.add_argument("factor", nargs="?", choices=list(FACTORS))
    a = p.parse_args()
    if a.cmd == "list" or not a.factor:
        for k, v in FACTORS.items():
            print(f"{k:16s} {v['question']}  settings: {[s[0] for s in v['settings']]}")
    elif a.cmd == "simulate":
        print(f"Simulating {a.factor}: {FACTORS[a.factor]['question']}")
        simulate(a.factor)
    else:
        make_tx(a.factor)
