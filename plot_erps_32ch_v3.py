#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot average ERPs for all channels (one PNG per electrode).

- Input: LONG-format epochs with columns:
  trial_index, channel, time_ms, value_uV, category
- Supports .zip (containing a CSV), .csv, or .xlsx
- Baseline correction: -200..0 ms
- Band-pass filter: Butterworth (hp..lp Hz)
- Title reflects chosen hp/lp
- Optional global y-limits for consistent scaling across all plots

Example (PowerShell):
python plot_erps_32ch.py ^
  --mode long ^
  --input "C:\\path\\to\\raw_epochs_raw_epochs_LONG_S001.zip" ^
  --outdir "C:\\path\\to\\plots\\erps32_S001_0p3_4" ^
  --hp 0.3 --lp 4 ^
  --ymin -10 --ymax 25 ^
  --categories "cannabis,neutral"
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

import zipfile

def _load_long(path: Path) -> pd.DataFrame:
    p = str(path).lower()
    if p.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise FileNotFoundError("No CSV found inside ZIP.")
            with z.open(names[0]) as f:
                df = pd.read_csv(f, low_memory=False)
    elif p.endswith(".xlsx"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path, low_memory=False)

    df.columns = [str(c).strip() for c in df.columns]
    needed = {"trial_index", "channel", "time_ms", "value_uV", "category"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Input is missing columns {sorted(needed)}; got {sorted(df.columns)}")
    return df

def _estimate_fs(times_ms: np.ndarray) -> float:
    diffs = np.diff(np.sort(times_ms))
    diffs = diffs[diffs != 0]
    if diffs.size == 0:
        return 250.0
    step_ms = float(np.median(np.abs(diffs)))
    return 1000.0 / step_ms

def _butter_bandpass(hp: float | None, lp: float | None, fs: float, order: int = 4):
    nyq = 0.5 * fs
    if hp is None and lp is None:
        raise ValueError("At least one of hp/lp must be set.")
    if hp is None:
        wn = lp / nyq
        b, a = butter(order, wn, btype="lowpass")
    elif lp is None:
        wn = hp / nyq
        b, a = butter(order, wn, btype="highpass")
    else:
        if hp <= 0 or lp <= 0 or lp <= hp:
            raise ValueError("Bandpass requires 0 < hp < lp.")
        wn = [hp / nyq, lp / nyq]
        b, a = butter(order, wn, btype="bandpass")
    return b, a

def _apply_bandpass(data_2d: np.ndarray, fs: float, hp: float | None, lp: float | None) -> np.ndarray:
    if data_2d.shape[-1] < 10:
        return data_2d
    b, a = _butter_bandpass(hp, lp, fs, order=4)
    padlen = min(3 * max(len(b), len(a)), data_2d.shape[-1] - 1)
    return filtfilt(b, a, data_2d, axis=-1, padtype="odd", padlen=padlen)

def _baseline_correct(data_2d: np.ndarray, times_ms: np.ndarray, tmin: int = -200, tmax: int = 0) -> np.ndarray:
    mask = (times_ms >= tmin) & (times_ms <= tmax)
    if mask.sum() == 0:
        return data_2d
    base = data_2d[:, mask].mean(axis=1, keepdims=True)
    return data_2d - base

def _plot_one_channel(t_ms, avg_by_cat, ch, out_png, hp, lp, ylim: Optional[Tuple[float, float]] = None):
    plt.figure(figsize=(8, 5))
    for cat in ("cannabis", "neutral"):
        if cat in avg_by_cat:
            plt.plot(t_ms, avg_by_cat[cat], label=cat, linewidth=2)
    plt.axvline(0, linestyle="--", color="#1f77b4", alpha=0.8)
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude (µV), baseline-corrected")
    if hp and lp:
        ttl = f"{ch} average ERP ({hp:g}–{lp:g} Hz)"
    elif hp:
        ttl = f"{ch} average ERP (hp {hp:g} Hz)"
    elif lp:
        ttl = f"{ch} average ERP (lp {lp:g} Hz)"
    else:
        ttl = f"{ch} average ERP"
    plt.title(ttl)
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    plt.grid(True, alpha=0.25)
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()

def run_long(input_path: Path, out_dir: Path, hp, lp, categories, ymin, ymax):
    df = _load_long(input_path)
    cats = [c.lower().strip() for c in categories]
    df = df[df["category"].astype(str).str.lower().isin(cats)].copy()
    times = np.sort(df["time_ms"].unique().astype(float))
    fs = _estimate_fs(times)
    want_ylim = (ymin is not None) and (ymax is not None)
    channels = sorted(df["channel"].astype(str).unique())
    for ch in channels:
        sub = df[df["channel"].astype(str) == ch]
        avg_by_cat = {}
        for cat in cats:
            sub_c = sub[sub["category"].astype(str).str.lower() == cat]
            if sub_c.empty:
                continue
            piv = sub_c.pivot(index="trial_index", columns="time_ms", values="value_uV")
            piv = piv.reindex(columns=times, fill_value=np.nan)
            data = piv.to_numpy()
            data = _baseline_correct(data, times, -200, 0)
            if (hp is not None) or (lp is not None):
                data = _apply_bandpass(data, fs=fs, hp=hp, lp=lp)
            avg_by_cat[cat] = np.nanmean(data, axis=0)
        out_png = out_dir / f"ERP_{ch}.png"
        ylim = (ymin, ymax) if want_ylim else None
        _plot_one_channel(times, avg_by_cat, ch, out_png, hp, lp, ylim=ylim)

def main():
    ap = argparse.ArgumentParser(description="Plot per-channel average ERPs from LONG data (one PNG per channel).")
    ap.add_argument("--mode", choices=["long"], default="long", help="Input mode (LONG only).")
    ap.add_argument("--input", type=str, default=None, help="Path to LONG .zip/.csv/.xlsx")
    ap.add_argument("--outdir", type=str, default="erps_32ch_plots", help="Output folder for PNGs")
    ap.add_argument("--hp", type=float, default=0.1, help="High-pass (Hz), set 0 to disable")
    ap.add_argument("--lp", type=float, default=30.0, help="Low-pass (Hz), set 0 to disable")
    ap.add_argument("--ymin", type=float, default=None, help="Global y-axis lower limit (µV)")
    ap.add_argument("--ymax", type=float, default=None, help="Global y-axis upper limit (µV)")
    ap.add_argument("--categories", type=str, default="cannabis,neutral", help="Comma-separated categories to plot")
    args = ap.parse_args()

    if args.mode != "long":
        raise SystemExit("This script currently supports --mode long only.")

    if args.input is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            fname = filedialog.askopenfilename(
                title="Choose LONG epochs file",
                filetypes=[("ERP files", "*.zip *.csv *.xlsx"), ("All files", "*.*")]
            )
            root.update(); root.destroy()
            if not fname:
                raise SystemExit("No input selected.")
            input_path = Path(fname)
        except Exception:
            p = input("Enter path to LONG file (.zip/.csv/.xlsx): ").strip('\"').strip()
            input_path = Path(p)
    else:
        input_path = Path(args.input)

    out_dir = Path(args.outdir)
    hp = args.hp if (args.hp and args.hp > 0) else None
    lp = args.lp if (args.lp and args.lp > 0) else None
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] or ["cannabis", "neutral"]

    run_long(input_path, out_dir, hp, lp, cats, args.ymin, args.ymax)
    print(f"Done. PNGs saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
