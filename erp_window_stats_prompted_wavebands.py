#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
erp_window_stats_prompted_wavebands.py

Compute ERP-window statistics from a LONG-format ERP table (CSV/ZIP/XLSX),
with selectable waveform band filtering (e.g., delta 0.3–4 Hz).

- Prompts for input/output files if not provided.
- Lets you choose a waveform band via CLI (--wave) or a GUI dropdown if omitted.
- You can override the bandpass with --hp and --lp.
- Baseline correction is on by default (-200..0 ms); disable with --no-baseline.
- Categories default to "cannabis,neutral" but can be changed.

Expected columns in the input LONG table:
    trial_index, channel, time_ms, value_uV, category

Author: ChatGPT
Date: 2025-10-16
"""
import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple, List

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import mannwhitneyu

# -----------------------------
# Waveform bands (Hz)
# -----------------------------
WAVE_BANDS: Dict[str, Tuple[float, float]] = {
    'delta': (0.3, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 80.0),
}

# -----------------------------
# Default ERP windows (sec)
# -----------------------------
DEFAULT_WINDOWS = {
    'E100': {'win': (0.08, 0.12), 'polarity': 'neg'},
    'N200': {'win': (0.18, 0.30), 'polarity': 'neg'},
    'P300': {'win': (0.30, 0.40), 'polarity': 'pos'},
    'LPP':  {'win': (0.40, 0.70), 'polarity': 'pos'},
}

# -----------------------------
# File pickers (CLI/GUI fallback)
# -----------------------------
def _pick_open_file(title: str, filetypes=(('ERP files','*.zip *.csv *.xlsx'),('All files','*.*'))) -> Optional[Path]:
    """Open a GUI file picker; fall back to console input if GUI unavailable."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        fname = filedialog.askopenfilename(title=title, filetypes=filetypes)
        root.update(); root.destroy()
        return Path(fname) if fname else None
    except Exception:
        try:
            p = input(f"{title} (paste full path; blank to cancel): ").strip('"').strip()
            return Path(p) if p else None
        except Exception:
            return None

def _pick_save_file(title: str, default_name: str='erp_window_stats_results.csv') -> Optional[Path]:
    """Open a GUI save-as dialog; fall back to console input if GUI unavailable."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        fname = filedialog.asksaveasfilename(
            title=title,
            initialfile=default_name,
            defaultextension='.csv',
            filetypes=(('CSV file','*.csv'),('All files','*.*'))
        )
        root.update(); root.destroy()
        return Path(fname) if fname else None
    except Exception:
        try:
            p = input(f"{title} (path to CSV; blank to cancel): ").strip('"').strip()
            return Path(p) if p else None
        except Exception:
            return None

def _pick_wave_gui() -> Optional[str]:
    """GUI dropdown to pick a waveform band if not provided on CLI. Returns the lowercase key or None."""
    try:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        root.title("Select Waveform Band")
        root.geometry("360x160")
        root.resizable(False, False)

        tk.Label(root, text="Choose a waveform band for filtering:", font=("Segoe UI", 10)).pack(pady=(14, 8))

        sel = tk.StringVar(value='delta')
        combo = ttk.Combobox(root, textvariable=sel, values=list(WAVE_BANDS.keys()), state="readonly", width=20)
        combo.pack(pady=4)

        result = {'value': None}

        def _ok():
            result['value'] = sel.get().strip().lower()
            root.destroy()

        def _cancel():
            result['value'] = None
            root.destroy()

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=12)
        ttk.Button(btn_frame, text="OK", command=_ok, width=12).pack(side=tk.LEFT, padx=6)
        ttk.Button(btn_frame, text="Cancel", command=_cancel, width=12).pack(side=tk.LEFT, padx=6)

        root.mainloop()
        return result['value']
    except Exception:
        # No GUI available; fall back to console
        try:
            txt = input(f"Waveform band {list(WAVE_BANDS.keys())} (blank to cancel): ").strip().lower()
            return txt if txt in WAVE_BANDS else None
        except Exception:
            return None

# -----------------------------
# I/O helpers
# -----------------------------
def _load_long(path: Path) -> pd.DataFrame:
    p = str(path).lower()
    if p.endswith('.zip'):
        import zipfile
        with zipfile.ZipFile(path, 'r') as z:
            # first CSV found
            names = [n for n in z.namelist() if n.lower().endswith('.csv')]
            if not names:
                raise SystemExit("ZIP does not contain a CSV.")
            name = names[0]
            with z.open(name) as f:
                return pd.read_csv(f, low_memory=False)
    elif p.endswith('.xlsx'):
        return pd.read_excel(path, engine='openpyxl')
    else:
        return pd.read_csv(path, low_memory=False)

def _estimate_fs(times_ms: np.ndarray) -> float:
    diffs = np.diff(times_ms) if len(times_ms) > 1 else np.array([4.0])
    diffs = diffs[diffs != 0]
    if len(diffs) == 0:
        return 250.0
    step_ms = float(np.median(np.abs(diffs)))
    if step_ms <= 0:
        return 250.0
    return 1000.0 / step_ms

# -----------------------------
# Filtering & preprocessing
# -----------------------------
def _butter_bandpass(hp: float, lp: float, fs: float, order: int = 4):
    nyq = 0.5 * fs
    if lp >= nyq:
        lp = nyq * 0.99  # protect against invalid cutoff
    wn = [hp / nyq, lp / nyq]
    b, a = butter(order, wn, btype='bandpass')
    return b, a

def _apply_bandpass(arr: np.ndarray, fs: float, hp: float, lp: float) -> np.ndarray:
    """Apply zero-phase bandpass filter across axis=-1. Safe padding for short signals."""
    if arr.size == 0 or arr.shape[-1] < 10:
        return arr
    b, a = _butter_bandpass(hp, lp, fs, order=4)
    padlen = min(3 * max(len(b), len(a)), arr.shape[-1] - 1)
    return filtfilt(b, a, arr, axis=-1, padtype='odd', padlen=padlen)

def _baseline_correct(arr: np.ndarray, times_ms: np.ndarray, tmin: float = -200, tmax: float = 0) -> np.ndarray:
    mask = (times_ms >= tmin) & (times_ms <= tmax)
    if mask.sum() == 0:
        return arr
    base = arr[:, mask].mean(axis=1, keepdims=True)
    return arr - base

# -----------------------------
# Stats helpers
# -----------------------------
def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return float('nan')
    max_pairs = 300000
    if n * m > max_pairs:
        rng = np.random.default_rng(0)
        x = rng.choice(x, size=min(n, int(max_pairs ** 0.5)), replace=False)
        y = rng.choice(y, size=min(m, int(max_pairs ** 0.5)), replace=False)
        n, m = len(x), len(y)
    gt = 0
    lt = 0
    for xi in x:
        gt += np.sum(xi > y)
        lt += np.sum(xi < y)
    return (gt - lt) / (n * m)

def _bh_fdr(pvals: List[Optional[float]]) -> List[Optional[float]]:
    p = np.asarray([np.nan if v is None else v for v in pvals], dtype=float)
    mask = ~np.isnan(p)
    n = int(mask.sum())
    if n == 0:
        return [np.nan] * len(p)
    order = np.argsort(p, kind='mergesort')
    ranked = np.full_like(p, np.nan, dtype=float)
    cummin = 1.0
    for i in range(len(p) - 1, -1, -1):
        idx = order[i]
        if np.isnan(p[idx]):
            continue
        q = p[idx] * n / (i + 1)
        if q < cummin:
            cummin = q
        ranked[idx] = min(cummin, 1.0)
    return ranked.tolist()

# -----------------------------
# Core computation
# -----------------------------
def compute_stats(long_path: Path,
                  out_csv: Path,
                  hp: float = 0.1,
                  lp: float = 30.0,
                  do_baseline: bool = True,
                  categories: Tuple[str, str] = ('cannabis', 'neutral')) -> None:
    df = _load_long(long_path)
    df.columns = [c.strip() for c in df.columns]
    needed = {'trial_index', 'channel', 'time_ms', 'value_uV', 'category'}
    missing = needed - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {missing}")

    df = df[['trial_index', 'channel', 'time_ms', 'value_uV', 'category']]
    df = df[df['category'].str.lower().isin([c.lower() for c in categories])]

    times = np.sort(df['time_ms'].unique())
    fs = _estimate_fs(times)

    bad = {'Markers', 'Timestamp', 'Counter', 'Interpolate'}
    channels = [c for c in df['channel'].value_counts().index.tolist() if c not in bad]

    rows = []
    for ch in channels:
        sub = df[df['channel'] == ch]
        if sub.empty:
            continue

        piv = sub.pivot(index='trial_index', columns='time_ms', values='value_uV').sort_index(axis=1)
        t_ms = piv.columns.values.astype(float)
        data = piv.values

        # Filtering
        if hp is not None and lp is not None:
            data = _apply_bandpass(data, fs=fs, hp=hp, lp=lp)

        # Baseline
        if do_baseline:
            data = _baseline_correct(data, t_ms, -200, 0)

        # Category per trial
        trial_cat = sub.groupby('trial_index')['category'].apply(lambda s: s.iloc[0]).str.lower().to_dict()

        # Windows
        for win_name, cfg in DEFAULT_WINDOWS.items():
            w0, w1 = cfg['win']
            w0_ms, w1_ms = int(round(w0 * 1000)), int(round(w1 * 1000))
            mask = (t_ms >= w0_ms) & (t_ms <= w1_ms)
            if mask.sum() == 0:
                continue

            win_vals = data[:, mask].mean(axis=1)
            cannabis_vals = np.array([win_vals[i] for i, tr in enumerate(piv.index) if trial_cat.get(tr, '') == 'cannabis'])
            neutral_vals  = np.array([win_vals[i] for i, tr in enumerate(piv.index) if trial_cat.get(tr, '') == 'neutral'])
            if len(cannabis_vals) == 0 or len(neutral_vals) == 0:
                continue

            # Stats
            try:
                U, p = mannwhitneyu(cannabis_vals, neutral_vals, alternative='two-sided')
            except Exception:
                U, p = (np.nan, np.nan)
            delta = _cliffs_delta(cannabis_vals, neutral_vals)

            rows.append({
                'channel': ch,
                'window': win_name,
                't_start_ms': w0_ms,
                't_end_ms': w1_ms,
                'n_cannabis': int(len(cannabis_vals)),
                'n_neutral': int(len(neutral_vals)),
                'mean_cannabis_uV': float(np.mean(cannabis_vals)),
                'std_cannabis_uV': float(np.std(cannabis_vals, ddof=1)),
                'mean_neutral_uV': float(np.mean(neutral_vals)),
                'std_neutral_uV': float(np.std(neutral_vals, ddof=1)),
                'diff_mean_uV': float(np.mean(cannabis_vals) - np.mean(neutral_vals)),
                'mannwhitney_U': float(U) if U == U else np.nan,
                'p_value': float(p) if p == p else np.nan,
                'cliffs_delta': float(delta) if delta == delta else np.nan,
            })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df['q_value'] = _bh_fdr(out_df['p_value'].tolist())
        out_df['q_value_within_window'] = np.nan
        for win in out_df['window'].unique():
            idx = out_df['window'] == win
            out_df.loc[idx, 'q_value_within_window'] = _bh_fdr(out_df.loc[idx, 'p_value'].tolist())

    out_df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} with {len(out_df)} rows. Filter: {hp}-{lp} Hz; Baseline: {do_baseline}")

# -----------------------------
# CLI
# -----------------------------
def _parse_args():
    ap = argparse.ArgumentParser(
        description='ERP window stats with selectable waveform band; prompts for files if not provided.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument('--input', type=str, help='LONG CSV/ZIP/XLSX (picker opens if omitted)')
    ap.add_argument('--out', type=str, help='Output CSV (picker opens if omitted)')
    ap.add_argument('--wave', type=str, choices=list(WAVE_BANDS.keys()),
                    help='Waveform band to filter (delta, theta, alpha, beta, gamma)')
    ap.add_argument('--hp', type=float, default=None, help='High-pass override (Hz); supersedes --wave')
    ap.add_argument('--lp', type=float, default=None, help='Low-pass override (Hz); supersedes --wave')
    ap.add_argument('--no-baseline', action='store_true', help='Disable baseline correction (-200..0 ms)')
    ap.add_argument('--categories', type=str, default='cannabis,neutral',
                    help='Comma-separated categories to include (case-insensitive)')
    return ap.parse_args()

def main():
    args = _parse_args()

    # Categories
    cats = tuple(c.strip().lower() for c in args.categories.split(',') if c.strip()) or ('cannabis', 'neutral')

    # Input path
    in_path = Path(args.input) if args.input else _pick_open_file('Choose LONG ERP file (CSV/ZIP/XLSX)')
    if not in_path or not in_path.exists():
        raise SystemExit('No valid input selected.')

    # Determine bandpass
    hp_lp_source = ""
    if args.hp is not None and args.lp is not None:
        hp, lp = float(args.hp), float(args.lp)
        hp_lp_source = f"CLI override ({hp}-{lp} Hz)"
    elif args.wave:
        hp, lp = WAVE_BANDS[args.wave]
        hp_lp_source = f"--wave {args.wave} ({hp}-{lp} Hz)"
    else:
        # GUI/console prompt for wave if no overrides specified
        picked = _pick_wave_gui()
        if picked and picked in WAVE_BANDS:
            hp, lp = WAVE_BANDS[picked]
            hp_lp_source = f"GUI/console wave '{picked}' ({hp}-{lp} Hz)"
        else:
            # Default if user cancels selection
            hp, lp = 0.1, 30.0
            hp_lp_source = "default (0.1-30.0 Hz)"

    # Output path
    default_name = f"erp_window_stats_{int(hp*10)}p_{int(lp)}.csv" if hp is not None and lp is not None else "erp_window_stats_results.csv"
    out_path = Path(args.out) if args.out else _pick_save_file('Save results CSV as…', default_name=default_name)
    if not out_path:
        raise SystemExit('No output selected.')

    print(f"[INFO] Input: {in_path}")
    print(f"[INFO] Output: {out_path}")
    print(f"[INFO] Filter: {hp}-{lp} Hz via {hp_lp_source}")
    print(f"[INFO] Baseline correction: {'ON (-200..0 ms)' if not args.no_baseline else 'OFF'}")
    print(f"[INFO] Categories: {cats}")

    compute_stats(
        in_path,
        out_path,
        hp=hp,
        lp=lp,
        do_baseline=not args.no_baseline,
        categories=cats
    )

if __name__ == '__main__':
    main()
