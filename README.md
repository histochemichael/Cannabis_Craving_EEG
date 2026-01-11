# Cannabis Craving EEG

This repository contains a complete pipeline for measuring the neural correlates of cannabis craving using scalp EEG. The project was originally designed to run a cue-reactivity task in PsychoPy and export epochs for ERP analysis, but has since expanded to include topographic visualizations, frequency-specific analyses, and statistical routines.

An initial pilot study was conducted with a single participant (referred to as *Mike*). Key findings from that study are summarized below.

---

## Project Overview

Participants are presented with cannabis-related and neutral images while EEG is recorded using a **32-channel Emotiv Flex Gel headset**.  
**Lab Streaming Layer (LSL)** markers align stimulus onset with EEG data. After each block, a **visual analogue scale (VAS)** captures subjective craving ratings.

The pipeline covers:
- EEG acquisition
- Epoch extraction
- ERP visualization
- Statistical testing
- Topographic correlation mapping

---

## Pilot Study Design (Mike)

- **Duration:** 3 days  
- **Sessions:** 6 total (pre-smoke + post-smoke each day)
- **Blocks per session:** 2  
- **Trials per block:**  
  - 40 cannabis images  
  - 40 neutral images  
- **Stimulus duration:** 2–3 seconds  
- **Inter-trial interval:** 1–2 seconds (jittered)
- **EEG channels:** 32
- **ERP windows analyzed:**  
  - Baseline: −200–0 ms  
  - E100: 80–120 ms  
  - N200: 180–300 ms  
  - P300: 300–400 ms  
  - LPP: 400–700 ms  

---

## Repository Layout

| File | Purpose |
|-----|--------|
| `psychopy_cannabis_cue_task_FLOW.py` | PsychoPy task for stimulus presentation, LSL markers, craving VAS |
| `export_raw_epoch_timeseries_v2.py` | Converts `.xdf` → trial-level epoch tables |
| `plot_erps_32ch_v3.py` | Generates ERP plots per electrode |
| `erp_window_stats_prompted_wavebands.py` | Statistical testing (Mann-Whitney U, Cliff’s δ, FDR) |
| `generate_topomaps_mean_corr_32ch_v7.py` | Mean inter-electrode correlation topomaps |
| `README.md` | This document |

---

## Dependencies

Main dependencies:
- PsychoPy
- pylsl
- NumPy
- SciPy
- pandas
- matplotlib
- MNE

### Recommended Conda Environment

```bash
conda create -n cannabis_eeg -c conda-forge \
  python=3.10 psychopy pylsl mne numpy scipy pandas matplotlib -y
conda activate cannabis_eeg
```

## Image Cue Set

The cannabis and neutral image cues used in the pilot study are available here:

🔗 **Image cues (Google Drive):**  
https://drive.google.com/file/d/1hAya9CnkOHzDWqMSSK_0EgfJfMnreD9b/view?usp=sharing

Expected folder structure after download:

```text
image_cues/
├── cannabis/
└── neutral/
```

### ERP Windows

All ERP analyses use signals filtered from 0.1–30 Hz and baseline-corrected using −200 to 0 ms.

| Component | Time Window (ms) | Description           |
| --------- | ---------------- | --------------------- |
| Baseline  | −200 to 0        | Normalization         |
| E100      | 80–120           | Early sensory         |
| N200      | 180–300          | Conflict / salience   |
| P300      | 300–400          | Attention             |
| LPP       | 400–700          | Motivational salience |

### Repository Scripts

| Script                                   | Purpose                                               |
| ---------------------------------------- | ----------------------------------------------------- |
| `psychopy_cannabis_cue_task_FLOW.py`     | PsychoPy task for stimulus presentation + LSL markers |
| `export_raw_epoch_timeseries_v2.py`      | Converts XDF → epoch-level CSV                        |
| `plot_erps_32ch_v3.py`                   | Generates per-electrode ERP waveforms                 |
| `erp_window_stats_prompted_wavebands.py` | Statistical testing (Mann-Whitney, Cliff’s δ)         |
| `generate_topomaps_mean_corr_32ch_v7.py` | Mean correlation topographic maps                     |

### Example Outputs

**ERP Waveform Example (Fp1)**

![Alt text](ERP_Fp1.png)

Figure 1. Average baseline-corrected ERP at electrode Fp1 (0.1–30 Hz).
Blue = cannabis images, orange = neutral images.
Dashed vertical line indicates stimulus onset (0 ms).

**Delta ERP Waveform Example (Fp1)**

![Alt text](ERP_Fp1_Delta.png)

Figure 2. Delta-band (0.3–4 Hz) ERP at Fp1 showing baseline-corrected responses to cannabis vs neutral cues. 
Dashed line indicates stimulus onset.

**Topographic Map Example (Cannabis – LPP)**

![Alt text](raw_epochs_raw_epochs_LONG_S004_meanCorr_cannabis_LPP.png)

Figure 3. Mean inter-electrode correlation during the LPP window (400–700 ms) for cannabis trials.
Warmer colors indicate stronger positive correlations.


**Notes & Limitations**

Pilot dataset is n=1 and exploratory
No multiple-comparison correction applied
Effects should be validated in a larger cohort
Intended as a methodological and pipeline demonstration
