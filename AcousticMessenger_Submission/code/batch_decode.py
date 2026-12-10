"""Decode every real recording listed in a trial log and summarise BER.

  python batch_decode.py real/bit_duration/trial_log.csv [--refine] [--guard 0.1]

Rows whose recording file is missing are reported and skipped. Failed trials
are kept in the results (the brief asks you to retain them).
Outputs: results_<factor>.csv, ber_<factor>.png and per-trial plots in plots/.
"""
import argparse
import csv
import os
import numpy as np
import common as C
from receiver import decode, make_plots, auto_start
from experiments import plot_ber


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--guard", type=float, default=0.0)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    d = os.path.dirname(os.path.abspath(a.log))
    with open(a.log) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        rec = os.path.join(d, r["recording"])
        if not os.path.exists(rec):
            print(f"{r['trial_id']}: recording {r['recording']} not found, skipped")
            continue
        fs, x = C.read_wav(rec)
        bits = C.load_bits(os.path.join(d, r["bits_file"]))
        f0, f1, bd = float(r["f0"]), float(r["f1"]), float(r["bit_dur"])
        start = float(r["start"]) if r.get("start") else auto_start(x, fs)[0]
        if r.get("start_offset_bits"):
            start += float(r["start_offset_bits"]) * bd
        res = decode(x, fs, len(bits), bd, f0, f1, start=start, guard=a.guard, refine=a.refine)
        errs, rate = C.ber(bits, res["bits"])
        print(f"{r['trial_id']:8s} {r['setting']:14s} errors {errs:2d}/{len(bits)}  BER={rate:.3f}  "
              f"min confidence={res['conf'].min() if len(res['conf']) else 0:.2f}")
        out.append(dict(**r, data_start_used=f"{res['start']:.4f}", errors=errs, ber=rate,
                        decoded=C.bits_to_str(res["bits"])))
        if not a.no_plots:
            make_plots(x, fs, res, bd, f0, f1, bits, os.path.join(d, "plots", r["trial_id"]))
    if not out:
        print("No recordings decoded."); return
    factor = out[0]["factor"]
    with open(os.path.join(d, f"results_{factor}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    plot_ber(out, f"Measured: {factor.replace('_', ' ')}", os.path.join(d, f"ber_{factor}.png"), factor)
    for s in dict.fromkeys(o["setting"] for o in out):
        v = [o["ber"] for o in out if o["setting"] == s]
        print(f"  {s:14s} mean BER {np.mean(v):.3f}  (n={len(v)})")
    print(f"Saved results_{factor}.csv and ber_{factor}.png in {d}")


if __name__ == "__main__":
    main()
