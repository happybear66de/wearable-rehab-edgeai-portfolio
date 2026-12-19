# Biosignal DSP & Cross-Subject EEG / sEMG Decoding Benchmark

A clean, reproducible Python & PyTorch engineering benchmark for **wearable surface electromyography (sEMG)** and **non-invasive electroencephalography (EEG)** digital signal processing (DSP) and **strictly subject-independent (`GroupKFold`)** neural decoding.

> **Scope & Academic Honesty Disclosure**
> All experiments in this repository are **open-source benchmark reproductions** executed on publicly available datasets ([PhysioNet EEGBCI](https://physionet.org/content/eegmmidb/1.0.0/) and [UCI ML Repository #481](https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures)). They are **not** clinical hospital recordings collected by the author. Every reported metric, confusion matrix, and figure is generated directly from reproducible execution scripts with **zero subject data leakage**.

---

## Key Engineering Highlights

- **Zero-Phase Biosignal DSP (`src/dsp_filters.py`)**: 4th-order Butterworth bandpass via second-order sections (`sosfiltfilt`), powerline IIR notch (`iirnotch` + `filtfilt`) for 50/60 Hz mains rejection, EEG Common Average Reference (CAR), moving RMS envelope extraction, Hudgins (1993) sEMG time-domain features (`MAV, RMS, WL, ZC, SSC`), and Daubechies-4 (`db4`) multi-level Discrete Wavelet Transform (DWT) sub-band energies.
- **Five PyTorch Decoding Architectures (`src/models.py`)**: Faithful implementations of `EEGNet` (Lawhern et al., 2018), `ShallowConvNet` (Schirrmeister et al., 2017), multi-scale residual `DilatedTCN` (supporting both non-causal and causal real-time padding), `Simple1DCNN`, and hybrid `CNNBiGRU`.
- **Strict Anti-Leakage Protocol**:
  - **Subject-disjoint evaluation** via `sklearn.model_selection.GroupKFold` grouped by `subject_id` (explicit `assert set(train_subjs).isdisjoint(set(test_subjs))` on every fold).
  - **Train-only fitting**: Every `StandardScaler`, channel z-score normalizer, and `mne.decoding.CSP` spatial filter is fit strictly on training subjects inside each fold.
  - **Zero cross-gesture contamination**: sEMG filtering and sliding-window segmentation (`400 ms`, `50%` overlap) are performed strictly inside contiguous single-gesture runs after removing unmarked transitions (`class 0`) and incomplete classes (`class 7`).
- **Empirical Hardware Data Forensics**: Inspection of the raw UCI Myo `.txt` timestamps revealed an irregular PC polling rate of `961.86 ± 17.98 Hz` with zero-order-hold Bluetooth packet updates at `104.32 ± 4.00 Hz` (plus 1 corrupted `class=NaN` row in Subject 34). Resampling each contiguous run onto a uniform `200.0 Hz` grid (native Myo ADC rate, Nyquist `100.0 Hz`) eliminates step-hold jitter and enables exact `50 Hz` mains notch + `10–90 Hz` bandpass filtering.
- **Automated Unit Tests & Turnkey Colab Notebook**: Verified with `pytest` (`14/14` passing) and packaged as a standalone GPU-ready Google Colab notebook (`notebooks/colab_biosignal_eeg_semg.ipynb`).

---

## Repository Structure

```text
01_biosignal_semg_eeg_decoding/
├── README.md
├── INTERVIEW_WALKTHROUGH.md           # Chinese RA technical interview prep & Q&A
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── dsp_filters.py                 # Butterworth SOS, IIR notch, CAR, RMS, Hudgins TD, db4 DWT
│   ├── models.py                      # EEGNet, ShallowConvNet, DilatedTCN, Simple1DCNN, CNNBiGRU
│   ├── eeg_experiment.py              # PhysioNet EEGBCI 20-subject 5-fold GroupKFold benchmark
│   └── semg_experiment.py             # UCI #481 36-subject 6-fold GroupKFold benchmark
├── tests/
│   └── test_dsp_and_models.py         # Filter attenuation (>35 dB), zero-leakage CV, PyTorch shape/grad tests
├── notebooks/
│   └── colab_biosignal_eeg_semg.ipynb # Self-contained Google Colab GPU reproduction notebook
├── results/
│   ├── eeg_benchmark.json             # Complete fold-by-fold & OOF EEG metrics
│   ├── eeg_benchmark.csv              # EEG summary table
│   ├── semg_benchmark.json            # Complete fold-by-fold & OOF sEMG metrics
│   └── semg_benchmark.csv             # sEMG summary table
└── figures/
    ├── eeg_dsp_psd_and_dwt.png
    ├── eeg_cross_subject_comparison.png
    ├── semg_dsp_envelope_and_psd.png
    └── semg_cross_subject_comparison.png
```

---

## Benchmark 1: PhysioNet EEGBCI Motor Imagery (20 Subjects, 64-Ch, 160 Hz)

### Experimental Setup
- **Dataset**: PhysioNet EEGBCI (`Subjects 1–20`, `Runs [4, 8, 12]` = Left Fist `T1` vs Right Fist `T2` imagined movement), loaded via `mne.datasets.eegbci.load_data(..., update_path=False)`.
- **DSP Pipeline**: Continuous per-run `60.0 Hz` IIR notch (`Q = 30`, US powerline; empirical mean per-channel suppression on `S001R04` = **61.98 dB**) → `8.0–30.0 Hz` 4th-order zero-phase Butterworth bandpass (sensorimotor mu + beta rhythms) → **Common Average Reference (CAR)**.
- **Epoching**: `[0.5 s, 3.5 s]` post-cue (`480` samples/epoch), yielding **900 epochs** (`455` Left Fist, `445` Right Fist).
- **Cross-Validation**: **5-Fold Subject-Independent `GroupKFold`** (`16` train vs `4` unseen test subjects per fold; `180` test trials/fold; `seed = 42`).

### Verified Cross-Subject Results (`results/eeg_benchmark.json`)

| Model | Trainable Params | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | OOF Accuracy | OOF ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `CSP + LogReg` (`6` comp.) | N/A | 56.67% ± 3.46% | 55.26% ± 2.66% | **61.29% ± 4.91%** | 56.67% | 60.22% |
| `CSP + RBF-SVM` (`6` comp.) | N/A | 55.78% ± 4.25% | 53.81% ± 3.71% | 59.73% ± 4.62% | 55.78% | 58.78% |
| `EEGNet` (Lawhern 2018) | 2,610 | 53.00% ± 3.12% | 52.39% ± 3.44% | 54.69% ± 2.65% | 53.00% | 54.61% |
| **`ShallowConvNet` (Schirrmeister 2017)** | 105,602 | **58.11% ± 4.48%** | **57.83% ± 4.19%** | 61.21% ± 5.81% | **58.11%** | **61.39%** |
| `DilatedTCN` (`d = 1,2,4,8`) | 133,058 | 54.67% ± 7.41% | 51.90% ± 8.38% | 60.02% ± 7.35% | 54.67% | 59.23% |

![PhysioNet EEGBCI DSP PSD and DWT Analysis](figures/eeg_dsp_psd_and_dwt.png)
![PhysioNet EEGBCI Cross-Subject Comparison](figures/eeg_cross_subject_comparison.png)

### Key Scientific Takeaways (EEG)
1. **Contralateral Mu-Band ERD Emerges Directly from Raw Data**: Panel B of `eeg_dsp_psd_and_dwt.png` confirms classical sensorimotor physiology across all 20 subjects — imagining right fist movement suppresses left motor cortex (`C3`) `10–13 Hz` mu power relative to left fist imagery, while left fist imagery suppresses right motor cortex (`C4`). After filtering + CAR, `98.7%` of 4-level `db4` DWT energy concentrates inside the sensorimotor sub-bands (`cD4: 30.1%`, `cD3: 55.6%`, `cD2: 13.0%`).
2. **Why `ShallowConvNet` & `CSP + LogReg` Lead Under Zero-Calibration Cross-Subject Transfer**: Both architectures explicitly model spatial-filtered **log band-power** (via covariance diagonalization in CSP, and squaring + average pooling + logarithm in `ShallowConvNet`). On only 16 training subjects (`720` trials) with zero target-subject calibration, explicit log-power inductive bias generalizes better than deeper generic temporal filters (`EEGNet`: `53.00%`, `DilatedTCN`: `54.67%`).
3. **Honest Inter-Subject Non-Stationarity**: Fold-level scores range from `~51–53%` (Fold 4: Subjects `[3, 8, 13, 18]`) up to `63.89%` Acc / `68.56%` AUC (Folds 1 & 3), faithfully reflecting inter-subject skull/cap variability and motor-imagery BCI illiteracy documented in the literature — directly motivating **Euclidean Alignment (EA)** or **few-shot subject calibration** as next-step research.

---

## Benchmark 2: UCI #481 Forearm sEMG Hand Gesture Decoding (36 Subjects, 8-Ch Myo)

### Experimental Setup
- **Dataset**: UCI ML Repository #481 — *"EMG data for gestures"* (Lobov et al., *Sensors*, 2018), **36 subjects**, **72 recordings**, 8-channel Myo Thalmic forearm bracelet (`4,237,908` raw rows; `1` `NaN` label row dropped in Subject 34).
- **Class Filtering**: Excluded unmarked pauses (`class 0`: `2,725,157` rows) and optional incomplete gesture (`class 7`: `13,696` rows); retained all **6 core static gestures** present in all 36 subjects: *Rest*, *Fist*, *Wrist Flexion*, *Wrist Extension*, *Radial Deviation*, and *Ulnar Deviation*.
- **DSP Pipeline**: Empirically verified timestamps (`961.86 ± 17.98 Hz` logged polling; `104.32 ± 4.00 Hz` effective packet updates) → resampled each contiguous single-gesture run onto a uniform **`200.0 Hz`** grid (Nyquist `100.0 Hz`) → `50.0 Hz` IIR notch (`Q = 30`, matching Russian lab mains) → `10.0–90.0 Hz` 4th-order zero-phase Butterworth bandpass → `400 ms` (`80`-sample) sliding windows with `50%` overlap (`200 ms` stride) strictly within each contiguous run (**6,495 total windows**; balanced `1,046–1,100` windows/class).
- **Classical Feature Vector (`136` dims)**: `40` Hudgins TD features (`MAV, RMS, WL, ZC, SSC` × 8 ch) + `96` 3-level `db4` DWT sub-band features (`logE, RMS, relE` × 4 bands × 8 ch).
- **Cross-Validation**: **6-Fold Subject-Independent `GroupKFold`** (`30` train vs `6` unseen test subjects per fold; `seed = 42`).

### Verified Cross-Subject Results (`results/semg_benchmark.json`)

| Model | Trainable Params | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | ROC-AUC OvR (Mean ± Std) | OOF Accuracy | OOF Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **`Hudgins+DWT + RF`** | N/A | **83.50% ± 3.68%** | **83.48% ± 3.88%** | **97.64% ± 1.01%** | **83.53%** | **83.57%** |
| `Hudgins+DWT + RBF-SVM` | N/A | 82.39% ± 3.70% | 82.38% ± 3.82% | 97.06% ± 1.42% | 82.43% | 82.47% |
| `Simple1DCNN` (Filtered 8-Ch) | 37,830 | 83.30% ± 4.47% | 83.29% ± 4.49% | 97.23% ± 1.23% | 83.31% | 83.30% |
| `DilatedTCN` (`d = 1,2,4,8`) | 165,894 | 81.34% ± 3.90% | 81.34% ± 3.91% | 96.45% ± 1.43% | 81.35% | 81.35% |
| `CNNBiGRU` (2-layer BiGRU) | 137,670 | 81.34% ± 3.40% | 81.33% ± 3.43% | 96.02% ± 1.90% | 81.35% | 81.35% |

![UCI 8-Ch Myo sEMG DSP, RMS Envelope, and PSD](figures/semg_dsp_envelope_and_psd.png)
![UCI 36-Subject sEMG Cross-Subject Comparison](figures/semg_cross_subject_comparison.png)

### Key Scientific Takeaways (sEMG)
1. **Strong Zero-Shot Cross-Subject Generalization**: Across 36 unseen subjects (6-class chance = `16.67%`), both engineered DSP features (`Hudgins+DWT + RF`: `83.50%` Acc, `83.48%` Macro-F1, `97.64%` OvR AUC) and a compact end-to-end neural network (`Simple1DCNN`: `37.8k` params, `83.30%` Acc, `97.23%` OvR AUC) achieve virtually tied top performance, while deeper architectures (`DilatedTCN`, `CNNBiGRU`) trail by `~2%` due to mild cross-subject overfitting on static holds.
2. **Anatomically Meaningful Error Structure**: In the 6×6 out-of-fold confusion matrix (`semg_cross_subject_comparison.png` Panel B), *Rest* reaches `95.3%` recall and *Fist* `86.7%`, whereas the two primary confusion pairs — *Ulnar Deviation ↔ Wrist Flexion* (`15.8% / 12.7%`) and *Wrist Extension ↔ Radial Deviation* (`12.5% / 11.1%`) — directly reflect shared forearm muscle synergies (*flexor carpi ulnaris* and *extensor carpi radialis longus/brevis*) captured by a single ring of 8 bracelet electrodes.

---

## Quickstart & Reproduction

```bash
# 1. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 2. Run automated DSP, anti-leakage CV, and PyTorch model unit tests
pytest -v tests/test_dsp_and_models.py

# 3. Reproduce PhysioNet EEGBCI 20-subject benchmark (caches raw EDFs outside repo)
python src/eeg_experiment.py --data-dir /tmp/biosignal_data --out-dir .

# 4. Reproduce UCI #481 36-subject sEMG benchmark
python src/semg_experiment.py --data-dir /tmp/biosignal_data --out-dir .
```

You can also open [`notebooks/colab_biosignal_eeg_semg.ipynb`](notebooks/colab_biosignal_eeg_semg.ipynb) directly in **Google Colab** (GPU runtime) for a turnkey, zero-setup walkthrough.
