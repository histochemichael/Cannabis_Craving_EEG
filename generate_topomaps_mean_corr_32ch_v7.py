#!/usr/bin/env python3
"""
v7 — Aesthetics tweak: heatmap clipped to the head circle

Changes vs v6:
- In `plot_topomap`, request **extrapolate='head'** and **outlines='head'**
  so the interpolation is clipped to the head boundary (no bleed outside).
- Keeps: no-GUI Agg backend, IIR 0.1–30 Hz, CSV/Excel dialog, baseline −200..0,
  2 conditions × 4 windows, fixed color scale, NaN/flat guards.
- v7_fixed: Force a diverging colormap ("RdBu_r") for all plots.
"""

import argparse, sys, zipfile, csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.ioff()

import numpy as np
import pandas as pd

try:
    import mne
except Exception:
    print("ERROR: This script needs the 'mne' package. Try: pip install mne", file=sys.stderr)
    raise

WINDOWS = {"E100": (80,120), "N200": (180,300), "P300": (300,400), "LPP": (400,700)}
CONDITIONS = ["cannabis", "neutral"]

def pick_files_via_dialog():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return []
    root = tk.Tk(); root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Select EEG epoch spreadsheets (Excel/CSV)",
        filetypes=[("Spreadsheets", "*.xlsx *.xls *.csv"),
                   ("Excel", "*.xlsx *.xls"),
                   ("CSV", "*.csv"),
                   ("All files", "*.*")]
    )
    root.update(); root.destroy()
    return list(paths)

def ensure_outdir(base_out: Path, input_path: Path) -> Path:
    out = (base_out / (input_path.stem + "_topomaps")) if base_out else (input_path.parent / (input_path.stem + "_topomaps"))
    out.mkdir(parents=True, exist_ok=True)
    return out

def load_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    with open(path, "rb") as f:
        head = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(head.decode("utf-8", errors="ignore"))
        sep = dialect.delimiter
    except Exception:
        sep = ","
    return pd.read_csv(path, sep=sep, engine="python")

def mean_corr_per_channel(X: np.ndarray) -> np.ndarray:
    good = np.array([np.nanstd(X[:, i]) > 0 for i in range(X.shape[1])])
    if not np.any(good):
        return np.full(X.shape[1], np.nan)
    Xg = X[:, good]
    C = np.corrcoef(Xg, rowvar=False); np.fill_diagonal(C, np.nan)
    vals_g = np.nanmean(C, axis=0)
    vals = np.full(X.shape[1], np.nan); vals[good] = vals_g
    return vals

def get_montage_keep(ch_names):
    montage = mne.channels.make_standard_montage("standard_1020")
    mset = set(montage.ch_names)
    keep = [c for c in ch_names if c in mset]
    drop = [c for c in ch_names if c not in mset]
    return keep, drop

def plot_topomap(vals_by_channel: Dict[str, float], title: str, clim: Tuple[float,float], out_path: Path):
    vmin, vmax = clim
    labels = list(vals_by_channel.keys())
    values = np.asarray([vals_by_channel[k] for k in labels], dtype=float)
    keep, _ = get_montage_keep(labels)
    if not keep: return
    idx = {lab: i for i, lab in enumerate(labels)}
    data = np.array([values[idx[k]] for k in keep], dtype=float)

    info = mne.create_info(ch_names=keep, sfreq=256.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))

    fig, ax = plt.subplots(figsize=(7.0, 6.5))
    # Try to clip strictly to the head. Fall back gracefully if older MNE.
    try:
        out = mne.viz.plot_topomap(
            data, info, axes=ax, sensors=True,
            outlines="head", extrapolate="head", contours=6,
            cmap="RdBu_r"  # Force consistent diverging colormap across plots
        )
    except TypeError:
        # older MNE: extrapolate arg may not exist; still draw outlines='head'
        out = mne.viz.plot_topomap(
            data, info, axes=ax, sensors=True, outlines="head",
            cmap="RdBu_r"  # Same enforced colormap
        )

    mappable = out[0] if isinstance(out, tuple) else out
    try:
        mappable.set_clim(vmin, vmax)
    except Exception:
        try:
            mappable[0].set_clim(vmin, vmax)
        except Exception:
            pass
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean correlation (r)")
    ax.set_title(title)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def process_file(path: Path, out_root: Path, vmin: float, vmax: float, do_filter: bool):
    print(f"\n=== {path.name} ===")
    out_dir = ensure_outdir(out_root, path)
    df = load_table(path)

    cols = {c.lower(): c for c in df.columns}
    required = ["trial_index", "channel", "time_ms", "value_uv", "cond"]
    for k in required:
        if k not in cols:
            raise ValueError(f"Missing required column (case-insensitive): {k}")
    df = df.rename(columns={
        cols["trial_index"]: "trial_index",
        cols["channel"]: "channel",
        cols["time_ms"]: "time_ms",
        cols["value_uv"]: "value_uV",
        cols["cond"]: "cond",
    })
    df["time_ms"] = pd.to_numeric(df["time_ms"], errors="coerce")
    df["value_uV"] = pd.to_numeric(df["value_uV"], errors="coerce")
    df["channel"] = df["channel"].astype(str)
    df["cond"] = df["cond"].astype(str).str.lower()
    df = df.dropna(subset=["time_ms", "value_uV", "channel", "cond"])

    ch0 = df["channel"].iloc[0]
    dt = np.median(np.diff(df[df["channel"] == ch0].sort_values("time_ms")["time_ms"].values))
    sfreq = float(1000.0 / dt) if (dt and dt > 0) else 256.0

    all_ch = sorted(df["channel"].unique().tolist())
    keep_1020, _ = get_montage_keep(all_ch)

    written = []

    for cond in CONDITIONS:
        sub = df[df["cond"] == cond]
        if sub.empty:
            print(f"  [skip] no rows for '{cond}'"); continue

        for win_name, (tmin, tmax) in WINDOWS.items():
            X_list = []; ordered_cols = None

            for trial_id, g in sub.groupby("trial_index"):
                tb = g.pivot(index="time_ms", columns="channel", values="value_uV").astype(float).sort_index()
                cols_now = [c for c in tb.columns if c in keep_1020]
                if not cols_now: continue
                tb = tb[cols_now]; ordered_cols = cols_now
                base = tb[(tb.index >= -200) & (tb.index <= 0)].mean(axis=0, skipna=True)
                tb = tb - base
                data = tb.values.T
                if do_filter:
                    data = mne.filter.filter_data(
                        data, sfreq=sfreq, l_freq=0.1, h_freq=30.0,
                        method="iir", iir_params=dict(order=4, ftype="butter"),
                        phase="zero", verbose=False
                    )
                tb_f = pd.DataFrame(data.T, index=tb.index, columns=tb.columns)
                win = tb_f[(tb_f.index >= tmin) & (tb_f.index <= tmax)]
                if not win.empty:
                    win = win.dropna(axis=1, how="all")
                    if win.shape[1] >= 2 and win.shape[0] >= 3:
                        X_list.append(win.values)

            if not X_list or ordered_cols is None:
                print(f"  [skip] {cond} {win_name}: no data"); continue

            X = np.vstack(X_list)
            vals = mean_corr_per_channel(X)
            vals_by_ch = {ch: v for ch, v in zip(ordered_cols, vals)}

            title = f"{path.stem} | {cond.capitalize()} — {win_name}"
            png = out_dir / f"{path.stem}_meanCorr_{cond}_{win_name}.png"
            plot_topomap(vals_by_ch, title, (vmin, vmax), png)
            written.append(png)

    if written:
        z = out_dir / f"{path.stem}_topomaps.zip"
        with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in written:
                zf.write(p, arcname=p.name)
        print(f"Saved {len(written)} PNG(s) and ZIP -> {z}")
    else:
        print("No figures were written (check inputs).")

def main():
    ap = argparse.ArgumentParser(description="Generate 32‑channel mean‑correlation topomaps clipped to the head (no GUI).")
    ap.add_argument("files", nargs="*", help="Input .xlsx/.xls/.csv. If omitted, a dialog opens.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Root output directory.")
    ap.add_argument("--vmin", type=float, default=-1.0, help="Colorbar minimum (default -1.0).")
    ap.add_argument("--vmax", type=float, default= 1.0, help="Colorbar maximum (default  1.0).")
    ap.add_argument("--no-filter", action="store_true", help="Skip 0.1–30 Hz band‑pass (if already filtered).")
    args = ap.parse_args()

    files = args.files or pick_files_via_dialog()
    if not files:
        print("No files selected. Exiting."); return
    for f in files:
        process_file(Path(f), args.out_dir, args.vmin, args.vmax, do_filter=not args.no_filter)

if __name__ == "__main__":
    main()
