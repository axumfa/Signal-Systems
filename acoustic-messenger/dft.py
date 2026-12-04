"""Direct DFT implementation and validation (required by the project).

X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2 pi k n / N),   f_k = k fs / N

Run:  python dft.py            (prints checks, saves plots to plots/dft_*.png)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def dft_loop(x):
    """Textbook double loop. Slow (O(N^2)) but easy to explain."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        s = 0j
        for n in range(N):
            s += x[n] * np.exp(-2j * np.pi * k * n / N)
        X[k] = s
    return X


def dft_matrix(x):
    """Same formula written as a matrix product W @ x."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W @ x


def bin_freqs(N, fs):
    """Frequency of each bin: f_k = k fs / N."""
    return np.arange(N) * fs / N


def validate(verbose=True):
    """Compare our DFT with numpy's FFT on short test signals."""
    rng = np.random.default_rng(0)
    N = 32
    n = np.arange(N)
    tests = {
        "impulse d[n]": (n == 0).astype(float),
        "constant 1": np.ones(N),
        "cosine on bin 4": np.cos(2 * np.pi * 4 * n / N),
        "cosine between bins (4.5)": np.cos(2 * np.pi * 4.5 * n / N),
        "shifted impulse d[n-3]": (n == 3).astype(float),
        "random complex": rng.normal(size=N) + 1j * rng.normal(size=N),
    }
    all_ok = True
    for name, x in tests.items():
        ref = np.fft.fft(x)
        e1 = np.max(np.abs(dft_loop(x) - ref))
        e2 = np.max(np.abs(dft_matrix(x) - ref))
        ok = e1 < 1e-9 and e2 < 1e-9
        all_ok &= ok
        if verbose:
            print(f"{name:28s} max|error| loop={e1:.2e} matrix={e2:.2e}  {'PASS' if ok else 'FAIL'}")
    # Known analytic results
    X = dft_loop(np.cos(2 * np.pi * 4 * n / N))
    analytic = np.zeros(N); analytic[4] = analytic[N - 4] = N / 2
    e = np.max(np.abs(X - analytic))
    all_ok &= e < 1e-9
    if verbose:
        print(f"{'cos bin 4 vs analytic N/2':28s} max|error|={e:.2e}  {'PASS' if e < 1e-9 else 'FAIL'}")
        print("ALL PASS" if all_ok else "SOME TESTS FAILED")
    return all_ok


def make_plots(outdir="plots"):
    os.makedirs(outdir, exist_ok=True)
    fs, N = 8000, 64
    n = np.arange(N)
    f = bin_freqs(N, fs)

    # 1. On-bin vs off-bin tone: leakage
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for row, ftone in enumerate([1000.0, 1062.5]):   # 1000 Hz is bin 8, 1062.5 is bin 8.5
        x = np.cos(2 * np.pi * ftone * n / fs + 0.6)
        X = dft_loop(x)
        axes[row, 0].stem(f[:N // 2], np.abs(X[:N // 2]))
        axes[row, 0].set_title(f"|X[k]|, tone {ftone} Hz (bin {ftone * N / fs:g})")
        axes[row, 0].set_xlabel("Frequency (Hz)"); axes[row, 0].set_ylabel("Magnitude")
        ph = np.where(np.abs(X) > 1e-6 * N, np.angle(X), 0)
        axes[row, 1].stem(f[:N // 2], ph[:N // 2])
        axes[row, 1].set_title("Phase angle(X[k]) (rad)")
        axes[row, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle(f"Direct DFT, N={N}, fs={fs} Hz, bin spacing fs/N = {fs / N:g} Hz  (bottom row shows leakage)")
    fig.tight_layout(); fig.savefig(f"{outdir}/dft_leakage.png", dpi=120); plt.close(fig)

    # 2. Interval duration vs resolution, which matters for bit duration and tone spacing
    fs2 = 48000
    fig, ax = plt.subplots(figsize=(9, 4))
    for T in [0.1, 0.02, 0.005]:
        N2 = int(T * fs2)
        t = np.arange(N2) / fs2
        x = np.cos(2 * np.pi * 1000 * t) + np.cos(2 * np.pi * 1100 * t)
        Xp = np.abs(np.fft.rfft(x, 2 ** 16)) / N2      # zero-padded to see the shape
        fp = np.fft.rfftfreq(2 ** 16, 1 / fs2)
        ax.plot(fp, Xp, label=f"T = {T * 1000:g} ms -> resolution ~ 1/T = {1 / T:g} Hz")
    ax.set_xlim(500, 1600); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("|X| / N")
    ax.set_title("1000 Hz + 1100 Hz: shorter intervals blur the two tones together")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/dft_resolution.png", dpi=120); plt.close(fig)
    print(f"Plots saved in {outdir}/")


if __name__ == "__main__":
    validate()
    make_plots()
