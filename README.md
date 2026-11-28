# EEG AEP Demo
Tag 2: Ereigniskorrelierte Potentiale

Interactive teaching app for auditory evoked potentials (AEP), built on [MNE-Python](https://mne.tools).
It walks through a complete single-subject ERP analysis of a short DSI-24 recording
(432 tones, 300 Hz, hardware reference Pz), one button per step:

1. **Inspect**: scroll through the raw EEG with the tone markers
2. **Clean**: notch and band-pass filter, bad-channel interpolation, optional ICA (ICLabel), re-reference
3. **Epochs**: cut −200 to 600 ms around each tone, reject epochs by clicking them
4. **ERP & statistics**: butterfly plot, N1/P2 peaks and topographies, cluster-based permutation test against 0

## Quick start (Windows 10/11, 64-bit)

1. Open **[Releases](../../releases/latest)** and download `AEP_Demo_portable_win64.zip`.
2. Unzip it (right-click → *Extract All…*). Do not start it from inside the zip.
3. Double-click `AEP_Demo\Start_AEP_Demo.bat`.
   If Windows shows *"Windows protected your PC"*, click *More info → Run anyway*.
4. Your browser opens the app at `http://127.0.0.1:8765`. Close the black console window to stop it.

Nothing is installed and no internet connection is needed. The zip contains its own Python with all packages.
The first start can take up to a minute.

## macOS / Linux, or with your own Python

```bash
pip install mne mne-icalabel onnxruntime pymatreader
python AEP_Demo/app/server.py
```

The app finds the example data in `EEG_Datasets/` automatically.

## Contents

| Folder | |
|---|---|
| `AEP_Demo/app/` | the app: `eegapp.py` (all analysis code, MNE-Python), `server.py` (local web server), `static/` (web page) |
| `EEG_Datasets/` | the example recording, as EDF and as EEGLAB `.set` (same data) |
| `Stimuli/` | the tone stimulus |

The analysis code in `eegapp.py` is short and commented. It is a good starting point for your own scripts.
