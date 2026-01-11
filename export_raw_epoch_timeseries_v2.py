
import argparse
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
import mne

try:
    import pyxdf
    from scipy.interpolate import interp1d
except Exception:
    pyxdf = None
    interp1d = None


NON_EEG_NAMES = {"Markers","Timestamp","Counter","Interpolate","TRIGGER","TRIG","MARKERS","STI","STIM","PsychoPy"}


# -------- simple GUI/console prompts ----------
def _pick_open_file(title: str, filetypes=(("XDF files","*.xdf"),("All files","*.*"))) -> Optional[Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        fname = filedialog.askopenfilename(title=title, filetypes=filetypes)
        root.update(); root.destroy()
        return Path(fname) if fname else None
    except Exception:
        try:
            p = input(f"{title} (paste full path, blank to cancel): ").strip('"').strip()
            return Path(p) if p else None
        except Exception:
            return None

def _pick_save_prefix(title: str, default_name: str = "raw_epochs") -> Optional[Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        fname = filedialog.asksaveasfilename(
            title=title,
            initialfile=f"{default_name}.csv",
            defaultextension=".csv",
            filetypes=(("CSV file","*.csv"),("All files","*.*"))
        )
        root.update(); root.destroy()
        if not fname: return None
        p = Path(fname)
        if p.suffix: p = p.with_suffix("")
        return p
    except Exception:
        try:
            p = input(f"{title} (path WITHOUT extension, blank to cancel): ").strip('"').strip()
            return Path(p) if p else None
        except Exception:
            return None


def _snap_rate(fs_est: float) -> float:
    common = np.array([128, 200, 250, 256, 500, 512, 1000], dtype=float)
    return float(common[np.argmin(np.abs(common - fs_est))])


def _norm_unit(s: Optional[str]) -> str:
    if not s:
        return ""
    s = s.strip().replace("µ","u").lower()
    if s in {"uv","microvolt","microvolts"}: return "uv"
    if s in {"v","volt","volts"}:             return "v"
    if s in {"mv","millivolt","millivolts"}:   return "mv"
    return s


def _unit_to_volt_scale(unit: str) -> float:
    u = _norm_unit(unit)
    if u == "v":  return 1.0
    if u == "mv": return 1e-3
    if u == "uv": return 1e-6
    # default: assume microvolts for Emotiv-like streams
    return 1e-6


def _parse_desc_fields(desc: str) -> Dict[str, Optional[str]]:
    out = {"description": desc, "category": None, "image": None, "cond": None}
    if desc.startswith("STIM,"):
        parts = desc.split(",")
        out["category"] = parts[1].strip().lower() if len(parts) > 1 else None
        out["image"] = parts[2].strip() if len(parts) > 2 else None
        out["cond"] = out["category"]
        img = out.get("image") or ""
        if "prepared" in img.lower():
            out["cond"] = f"{out['category']}_prepared"
        elif "natural" in img.lower():
            out["cond"] = f"{out['category']}_natural"
    else:
        out["cond"] = desc
    return out


def _events_from_annotations(raw: mne.io.BaseRaw, include_label: Optional[str]):
    events, event_id = mne.events_from_annotations(raw)
    id_to_desc = {v: k for k, v in event_id.items()}
    if include_label:
        keep = [code for code, desc in id_to_desc.items() if include_label in desc]
        mask = np.isin(events[:, 2], keep)
        events = events[mask]
        id_to_desc = {code: id_to_desc[code] for code in keep}
    return events, id_to_desc


def _load_raw_from_xdf(xdf_path: Path, drop_non_eeg: bool = True):
    if pyxdf is None or interp1d is None:
        raise RuntimeError("pyxdf and scipy are required for --mode xdf. Please install them.")
    streams, _ = pyxdf.load_xdf(str(xdf_path), dejitter_timestamps=True)

    eeg_candidates, marker_streams = [], []
    for s in streams:
        stype = (s["info"].get("type", [""])[0] or "").upper()
        nchan = int(s["info"].get("channel_count", ["0"])[0])
        if stype == "EEG" and nchan > 0:
            eeg_candidates.append(s)
        ts_data = s.get("time_series", [])
        looks_like_strings = False
        if len(ts_data):
            first = np.asarray(ts_data, dtype=object)[0]
            if isinstance(first, (list, tuple, np.ndarray)):
                first = first[0] if len(first) else None
            looks_like_strings = isinstance(first, (str, bytes))
        if ("MARK" in stype) or looks_like_strings or stype in {"TRIG", "STIM", "PSYCHOPY", "MARKERS"}:
            marker_streams.append(s)

    if not eeg_candidates:
        raise RuntimeError("No EEG stream found in XDF.")

    eeg_stream = max(eeg_candidates, key=lambda s: float(s["info"].get("nominal_srate", ["0"])[0]))

    ts = np.asarray(eeg_stream["time_stamps"])
    data_ts = np.asarray(eeg_stream["time_series"], dtype=float)

    info = eeg_stream["info"]
    desc = info.get("desc", [{}])[0]
    labels, units = [], []
    if "channels" in desc and "channel" in desc["channels"][0]:
        for ch in desc["channels"][0]["channel"]:
            labels.append(ch.get("label", [""])[0])
            units.append(ch.get("unit", [""])[0])
    else:
        labels = [f"EEG{ii+1}" for ii in range(data_ts.shape[1])]
        units = [""] * len(labels)

    labels = [str(x) if str(x) else f"EEG{ii+1}" for ii, x in enumerate(labels)]
    units  = [str(x) for x in units]

    # Drop non-EEG
    keep_idx = list(range(data_ts.shape[1]))
    if drop_non_eeg:
        keep_idx = [i for i, name in enumerate(labels) if name not in NON_EEG_NAMES]
    labels = [labels[i] for i in keep_idx]
    units  = [units[i]  for i in keep_idx]
    data_ts = data_ts[:, keep_idx]

    # Sampling rate
    nominal = float(info.get("nominal_srate", ["0"])[0])
    if nominal <= 0 or np.any(np.diff(ts) <= 0):
        diffs = np.diff(ts); diffs = diffs[diffs > 0]
        fs_est = 1.0 / np.median(diffs)
        fs = _snap_rate(fs_est)
    else:
        fs = nominal

    # Uniform grid, no filtering
    t0 = ts[0]
    duration = ts[-1] - t0
    n_target = int(np.round(duration * fs)) + 1
    t_uniform = t0 + np.arange(n_target) / fs
    data_even = np.empty((len(labels), n_target), dtype=float)
    for ci in range(len(labels)):
        f = interp1d(ts, data_ts[:, ci], kind="linear", fill_value="extrapolate", assume_sorted=True)
        data_even[ci, :] = f(t_uniform)

    # Convert to V for MNE using per-channel units
    for ci in range(len(labels)):
        data_even[ci, :] *= _unit_to_volt_scale(units[ci])

    mne_info = mne.create_info(ch_names=labels, sfreq=fs, ch_types=["eeg"] * len(labels))
    raw = mne.io.RawArray(data_even, mne_info)

    # Attach annotations
    onsets, durations, descriptions = [], [], []
    for s in marker_streams:
        ts_m = s["time_stamps"]
        for val, t in zip(s["time_series"], ts_m):
            if not val: continue
            label = val[0] if isinstance(val, (list, tuple, np.ndarray)) else val
            descriptions.append(str(label))
            onsets.append(float(t) - t0)
            durations.append(0.0)
    if len(onsets):
        annot = mne.Annotations(onset=onsets, duration=durations, description=descriptions, orig_time=None)
        raw.set_annotations(annot)

    return raw, fs, labels, units


def export_epochs(raw, events, id_to_desc, tmin, tmax, include_categories, out_prefix: Path):
    picks = mne.pick_types(raw.info, eeg=True, meg=False, eog=False, ecg=False, stim=False, misc=False)
    event_id = {id_to_desc[c]: c for c in np.unique(events[:, 2])}
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=None, picks=picks, preload=True, detrend=None,
                        reject_by_annotation=True, on_missing='ignore')

    meta = []
    id_to_desc_local = {v: k for k, v in event_id.items()}
    for ev in epochs.events:
        code = int(ev[2])
        desc = id_to_desc_local[code]
        parsed = _parse_desc_fields(desc)
        meta.append({"onset_sample": int(ev[0]), "event_code": code, **parsed})
    meta_df = pd.DataFrame(meta)

    if include_categories:
        cats = {c.strip().lower() for c in include_categories}
        keep_mask = meta_df["category"].isin(cats)
        meta_df = meta_df[keep_mask].reset_index(drop=True)
        epochs = epochs[keep_mask]

    data_uv = epochs.get_data() * 1e6  # export as microvolts
    times = (epochs.times * 1000.0).round(3)
    ch_names = epochs.ch_names

    # LONG
    rows = []
    for ei in range(len(epochs)):
        row_meta = meta_df.iloc[ei].to_dict()
        for ci, ch in enumerate(ch_names):
            df = pd.DataFrame({
                "trial_index": ei,
                "channel": ch,
                "time_ms": times,
                "value_uV": data_uv[ei, ci, :]
            })
            for k, v in row_meta.items():
                df[k] = v
            rows.append(df)
    long_df = pd.concat(rows, ignore_index=True)
    long_df.to_csv(Path(f"{out_prefix}_raw_epochs_LONG.csv"), index=False)

    # WIDE
    wide_rows = []
    for ei in range(len(epochs)):
        row_meta = meta_df.iloc[ei].to_dict()
        for ci, ch in enumerate(ch_names):
            row = {"trial_index": ei, "channel": ch, **row_meta}
            for ti, t in enumerate(times):
                row[f"t{int(t)}ms"] = data_uv[ei, ci, ti]
            wide_rows.append(row)
    wide_df = pd.DataFrame(wide_rows)
    wide_df.to_csv(Path(f"{out_prefix}_raw_epochs_WIDE.csv"), index=False)

    print(f"Wrote to prefix: {out_prefix}")


def main():
    ap = argparse.ArgumentParser(description="Export RAW EEG epochs (-200..1000 ms) per trial (e.g., cannabis vs neutral).")
    ap.add_argument("--mode", choices=["xdf","bids"], required=True, help="Input mode: XDF or BIDS")
    ap.add_argument("--xdf", type=str, help="Path to .xdf (picker opens if omitted in XDF mode)")
    ap.add_argument("--drop-non-eeg", action="store_true", help="Drop non-EEG utility channels (default True in XDF mode)")
    ap.add_argument("--tmin", type=float, default=-0.2, help="Epoch start in seconds (default -0.2)")
    ap.add_argument("--tmax", type=float, default=1.0, help="Epoch end in seconds (default 1.0)")
    ap.add_argument("--include-label", type=str, default="STIM", help="Only keep events whose description contains this substring")
    ap.add_argument("--categories", type=str, default=None, help="Comma-separated categories to keep (e.g., 'cannabis,neutral')")
    ap.add_argument("--out-prefix", type=str, help="Prefix for output files (save dialog opens if omitted)")
    # BIDS (non-interactive, for now)
    ap.add_argument("--bids-root", type=str, help="BIDS root dir")
    ap.add_argument("--subject", type=str, help="BIDS subject label, e.g., P001")
    ap.add_argument("--session", type=str, default=None, help="BIDS session label")
    ap.add_argument("--task", type=str, help="BIDS task label")
    ap.add_argument("--run", type=str, default=None, help="BIDS run label")
    args = ap.parse_args()

    include_categories = None
    if args.categories:
        include_categories = [x.strip() for x in args.categories.split(",") if x.strip()]

    # Load RAW
    if args.mode == "bids":
        from mne_bids import BIDSPath, read_raw_bids
        if not (args.bids_root and args.subject and args.task):
            raise SystemExit("For --mode bids, provide --bids-root, --subject, and --task.")
        bp = BIDSPath(subject=args.subject, session=args.session, task=args.task, run=args.run, root=args.bids_root, suffix="eeg")
        raw = read_raw_bids(bids_path=bp, extra_params=dict(preload=True))
        events, id_to_desc = _events_from_annotations(raw, args.include_label)
    else:
        xdf_path = Path(args.xdf) if args.xdf else _pick_open_file("Choose your XDF file")
        if not xdf_path or not xdf_path.exists():
            raise SystemExit("No XDF selected. Aborting.")
        raw, fs, labels, units = _load_raw_from_xdf(xdf_path, drop_non_eeg=True if not args.drop_non_eeg else True)
        events, id_to_desc = _events_from_annotations(raw, args.include_label)
        uniq_units = sorted(set(_norm_unit(u) for u in units))
        print(f"EEG channels loaded: {len(labels)} | Units seen: {uniq_units} | sfreq={raw.info['sfreq']} Hz")

    out_prefix = Path(args.out_prefix) if args.out_prefix else _pick_save_prefix("Choose where to save the export (we'll add _LONG/_WIDE)")
    if not out_prefix:
        raise SystemExit("No output location selected. Aborting.")

    export_epochs(raw, events, id_to_desc, tmin=args.tmin, tmax=args.tmax,
                  include_categories=include_categories, out_prefix=out_prefix)


if __name__ == "__main__":
    main()
