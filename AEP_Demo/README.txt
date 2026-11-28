AEP DEMO  -  interactive EEG analysis with MNE-Python
====================================================

START
  Double-click  Start_AEP_Demo.bat
  A console window opens ("Loading MNE-Python ..."), then your default browser
  opens the app (http://127.0.0.1:8765). Closing the console window stops the app.
  Works on any 64-bit Windows 10/11 PC; nothing is installed and no internet is needed.
  The first start from a slow USB stick can take 20-60 s.

DATA
  The dropdown lists every .edf / .set file in  ..\EEG_Datasets  (next to this folder).
  Any other file can be loaded by typing its full path.

STEPS (each panel stays empty until you press its button)
  0 Load        reads the EDF/SET, renames channels (Cz-Pz -> Cz), hides CM/TMP/ECG/RSP/Trigger,
                adds the hardware reference Pz as a flat channel (so it gets a real
                signal after re-referencing) and sets 10-20 positions.
  1 Inspect     scrolling viewer, raw data. Mouse wheel over traces = time,
                Shift+wheel = amplitude, markers = dashed orange lines.
  2 Clean       notch (50 Hz) -> band-pass (0.5-30 Hz) -> bad-channel interpolation
                (spherical spline; "Suggest" uses a blink-robust variance and
                neighbour-correlation check) -> optional ICA (extended infomax + ICLabel;
                off by default) -> re-reference (linked ears by default, as in EEG_Tag2_AEP.m).
                The cleaned data (teal) are overlaid on the raw data (grey).
  3 Epochs      -200..600 ms, baseline -200..0 ms, double triggers < 0.25 s dropped.
                Click an epoch to reject or keep it; "Mark" rejects epochs exceeding +-100 uV
                (reference channels excluded). The strip above the viewer shows all epochs.
  4 ERP         butterfly plot, mean +- SEM at the chosen channel with N1/P2 peaks,
                topographies at N1/P2.
    Statistics  cluster-based permutation test against 0 (sign-flip, epochs as observations),
                either along time at one channel or over channels x time.
                Click a cluster in the t-plot or in the table: its ERP, time span,
                topography and position in the null distribution are updated.

TECHNICAL
  python\   portable CPython 3.12 (python-build-standalone) with MNE 1.13, mne-icalabel,
            onnxruntime, numpy, scipy, matplotlib (+ MSVC runtime DLLs)
  app\      server.py (local web server), eegapp.py (all analysis code), static\ (page + plotly.js)
  To use the code with your own Python:  pip install mne mne-icalabel onnxruntime pymatreader
  then run:  python app\server.py
