# -*- coding: utf-8 -*-
"""
PsychoPy Cannabis Cue-Reactivity Task - Windowed->Fullscreen Flow
-----------------------------------------------------------------
Flow:
1) Opens in a WINDOW (not fullscreen) with instructions + suggested XDF filename.
   (Optionally auto-launches LabRecorder.)
2) You MANUALLY start recording in LabRecorder.
3) You return to PsychoPy and press SPACE. Window switches to FULLSCREEN and trials begin.
4) Press ESC anytime to end early (graceful abort). If you reach the end, PsychoPy just closes.
5) You MANUALLY stop LabRecorder; your .xdf is saved there.

This script sends LSL markers:
- SESSION_START/END or SESSION_ABORT
- BLOCK_START/BLOCK_END
- STIM,<condition>,<filename>
- VAS_SUBMIT,<block>,<0-100> (if enabled)
"""

import os, sys, csv, random, argparse, subprocess
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional
from datetime import datetime

# PsychoPy
from psychopy import visual, core, event
from psychopy.hardware import keyboard

# LSL
try:
    from pylsl import StreamInfo, StreamOutlet
except Exception:
    StreamInfo = None
    StreamOutlet = None

# ---------------- Config ----------------

# Stim roots (each must contain 'cannabis' and 'neutral' subfolders)
DEFAULT_STIM_ROOTS = [
    r"./cognitive_grade_images",
    r"./osfstorage-archive"
]

# Timing / design
N_BLOCKS = 2
STIM_DURATION = 3.0
ITI_RANGE = (1.0, 2.0)
N_TRIALS_PER_COND_PER_BLOCK = 40
SHOW_VAS_AFTER_BLOCK = True

# Keys
EXIT_KEY = "escape"   # single key to abort cleanly
VAS_LEFT = "z"
VAS_RIGHT = "m"
CONTINUE_KEYS = ["space", "return", "enter"]

# Output for trial logs
OUTDIR = "./eeg_sessions"
os.makedirs(OUTDIR, exist_ok=True)

# LabRecorder
LABRECORDER_PATH = r"C:\LabRecorder-1.16.4-Win_amd64\LabRecorder\LabRecorder.exe"
AUTO_LAUNCH_LABRECORDER = True

# Windowing
WINDOWED_SIZE = (1280, 800)  # initial window size
BG_COLOR = "white"

# LSL stream
LSL_STREAM_NAME = "PsychoPyMarkers"
LSL_TYPE = "Markers"
LSL_UID = "psycho_cannabis_task"

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# Global abort flag (ESC)
ABORT_FLAG = {'value': False}
def _request_abort():
    ABORT_FLAG['value'] = True
event.globalKeys.clear()
event.globalKeys.add(key=EXIT_KEY, func=_request_abort)
event.globalKeys.add(key='q', func=_request_abort)

# -------------- Data structures --------------

@dataclass
class TrialRecord:
    subject: str
    block: int
    trial_index: int
    condition: str
    filename: str
    stim_onset: float
    iti: float

# -------------- Utils --------------

def discover_images(stim_roots: List[str]) -> Tuple[List[str], List[str]]:
    cann, neut = [], []
    for root in stim_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            lower_dir = os.path.basename(dirpath).lower()
            bucket = None
            if "cannabis" in lower_dir:
                bucket = cann
            elif "neutral" in lower_dir:
                bucket = neut
            if bucket is None:
                continue
            for fn in filenames:
                if fn.lower().endswith(IMG_EXTS):
                    bucket.append(os.path.join(dirpath, fn))
    return sorted(cann), sorted(neut)


def make_lsl_outlet() -> Optional[StreamOutlet]:
    if StreamInfo is None: return None
    info = StreamInfo(LSL_STREAM_NAME, LSL_TYPE, 1, 0.0, "string", LSL_UID)
    return StreamOutlet(info)


def push_marker(outlet: Optional[StreamOutlet], text: str):
    if outlet is None: return
    try: outlet.push_sample([text])
    except Exception: pass


def maybe_launch_labrecorder():
    if not AUTO_LAUNCH_LABRECORDER: return
    if not LABRECORDER_PATH or not os.path.exists(LABRECORDER_PATH):
        print("[WARN] LabRecorder.exe not found; launch it manually.")
        return
    try:
        subprocess.Popen([LABRECORDER_PATH])
        print("[INFO] Launched LabRecorder.")
    except Exception as e:
        print(f"[WARN] Could not auto-launch LabRecorder: {e}")


# -------------- Main --------------

def run_task(args):
    cannabis_imgs, neutral_imgs = discover_images(args.stim_root)
    if len(cannabis_imgs) == 0 or len(neutral_imgs) == 0:
        print("[ERROR] Could not find images. Ensure folders named 'cannabis' and 'neutral' exist under your stim roots.")
        print("Searched roots:", args.stim_root)
        sys.exit(1)

    def make_block_trials(block_idx: int):
        cann = random.sample(cannabis_imgs, min(N_TRIALS_PER_COND_PER_BLOCK, len(cannabis_imgs)))
        neut = random.sample(neutral_imgs, min(N_TRIALS_PER_COND_PER_BLOCK, len(neutral_imgs)))
        pairs = [("cannabis", p) for p in cann] + [("neutral", p) for p in neut]
        random.shuffle(pairs)
        return pairs

    all_blocks = [make_block_trials(b+1) for b in range(N_BLOCKS)]

    # ----- 1) Windowed intro -----
    win = visual.Window(size=WINDOWED_SIZE, fullscr=False, color=BG_COLOR, units="pix", allowGUI=True)
    kb = keyboard.Keyboard()
    outlet = make_lsl_outlet()

    maybe_launch_labrecorder()

    # Suggested XDF filename (for you to set manually in LabRecorder)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    suggested_xdf = f"{args.subject}_{timestamp}.xdf"

    intro = visual.TextStim(win, text=(
        "Cannabis vs Neutral Cue Task (Windowed)\n\n"
        "1) In LabRecorder, select Emotiv EEG + PsychoPyMarkers.\n"
        f"2) Set your .xdf filename (suggested): {suggested_xdf}\n"
        "3) Start recording in LabRecorder.\n\n"
        "When ready, press SPACE here to go FULLSCREEN and begin.\n"
        "(ESC to quit anytime)"
    ), color="black", height=24, wrapWidth=1200)
    intro.draw(); win.flip()

    # Wait until user presses Space/Enter
    while True:
        if ABORT_FLAG['value']:
            win.close(); core.quit()
        keys = kb.getKeys(CONTINUE_KEYS, waitRelease=False, clear=True)
        if keys:
            break
        core.wait(0.05)

    # ----- 3) Switch to fullscreen and run -----
    win.close()
    win = visual.Window(fullscr=True, color=BG_COLOR, units="pix", allowGUI=False)
    kb = keyboard.Keyboard()  # re-init for new window context

    fix = visual.TextStim(win, text="+", color="black", height=48)
    stim = visual.ImageStim(win, size=(800, 800))

    basename = f"{args.subject}_{core.getAbsTime():.0f}"
    csv_path = os.path.join(OUTDIR, f"{basename}.csv")
    craving_path = os.path.join(OUTDIR, f"{basename}_craving.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv, \
         open(craving_path, "w", newline="", encoding="utf-8") as fcrv:

        trial_writer = csv.DictWriter(fcsv, fieldnames=[
            "subject", "block", "trial_index", "condition", "filename", "stim_onset", "iti"
        ]); trial_writer.writeheader()
        craving_writer = csv.DictWriter(fcrv, fieldnames=["subject", "block", "craving_0_100"]); craving_writer.writeheader()

        push_marker(outlet, f"SESSION_START,{args.subject}")

        try:
            for block_idx, trials in enumerate(all_blocks, start=1):
                push_marker(outlet, f"BLOCK_START,{block_idx}")
                pre = visual.TextStim(win, text=(
                    f"Block {block_idx}/{N_BLOCKS}\n\n"
                    "Passive viewing. Minimize blinks/movement.\n"
                    "Press SPACE/ENTER to start. (ESC to quit)"
                ), color="black", height=28, wrapWidth=1400)
                pre.draw(); win.flip()

                # wait to start block
                while True:
                    if ABORT_FLAG['value']:
                        raise KeyboardInterrupt("ESC pressed")
                    keys = kb.getKeys(CONTINUE_KEYS, waitRelease=False, clear=True)
                    if keys:
                        break
                    core.wait(0.05)

                # trials
                for t_idx, (cond, path) in enumerate(trials, start=1):
                    if ABORT_FLAG['value']:
                        raise KeyboardInterrupt("ESC pressed")

                    iti = random.uniform(*ITI_RANGE)
                    fix.draw(); win.flip()
                    t_wait = core.Clock()
                    while t_wait.getTime() < iti:
                        if ABORT_FLAG['value']:
                            raise KeyboardInterrupt("ESC pressed")
                        core.wait(0.01)

                    stim.image = path
                    stim.draw(); win.flip()
                    onset = core.getTime()
                    push_marker(outlet, f"STIM,{cond},{os.path.basename(path)}")

                    t_show = core.Clock()
                    while t_show.getTime() < STIM_DURATION:
                        if ABORT_FLAG['value']:
                            raise KeyboardInterrupt("ESC pressed")
                        core.wait(0.01)

                    rec = TrialRecord(
                        subject=args.subject, block=block_idx, trial_index=t_idx,
                        condition=cond, filename=os.path.basename(path),
                        stim_onset=onset, iti=iti
                    )
                    trial_writer.writerow(asdict(rec))

                push_marker(outlet, f"BLOCK_END,{block_idx}")

                if SHOW_VAS_AFTER_BLOCK:
                    val = run_vas(win, kb, outlet, block_idx)
                    craving_writer.writerow({"subject": args.subject, "block": block_idx, "craving_0_100": val})

            push_marker(outlet, "SESSION_END")

        except KeyboardInterrupt:
            push_marker(outlet, "SESSION_ABORT")

    # ----- 4/5) Close PsychoPy (you stop LabRecorder yourself) -----
    win.close()
    core.quit()


def run_vas(win: visual.Window, kb: keyboard.Keyboard, outlet: Optional[StreamOutlet], block_num: int) -> int:
    value = 50
    txt = visual.TextStim(win, color="black", height=28, wrapWidth=1400)
    line = visual.Line(win, start=(-400, -50), end=(400, -50), lineColor="black", lineWidth=2)
    marker = visual.Rect(win, width=6, height=30, fillColor="black", lineColor="black")
    instructions = (
        f"Block {block_num} complete.\n\n"
        "Craving right now (0–100)?\n"
        f"Use '{VAS_LEFT}' to decrease, '{VAS_RIGHT}' to increase.\n"
        "Press SPACE/ENTER to submit. (ESC to quit)"
    )
    while True:
        if ABORT_FLAG['value']:
            raise KeyboardInterrupt("ESC pressed")
        keys = kb.getKeys([VAS_LEFT, VAS_RIGHT, *CONTINUE_KEYS], waitRelease=False, clear=True)
        for k in keys:
            if k.name == VAS_LEFT:
                value = max(0, value - 2)
            elif k.name == VAS_RIGHT:
                value = min(100, value + 2)
            elif k.name in CONTINUE_KEYS:
                push_marker(outlet, f"VAS_SUBMIT,{block_num},{value}")
                return value

        txt.text = instructions + f"\n\nCurrent: {value}"
        txt.draw(); line.draw()
        x = -400 + (800 * (value / 100.0)); marker.pos = (x, -50)
        marker.draw(); win.flip(); core.wait(0.01)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stim-root", action="append", default=DEFAULT_STIM_ROOTS,
                    help="Add a root directory to search for images (expects 'cannabis' and 'neutral' subfolders).")
    ap.add_argument("--subject", type=str, default="P001", help="Subject code for output filenames.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_task(args)
