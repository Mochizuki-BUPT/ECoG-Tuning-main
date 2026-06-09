This folder should contain preprocessed ECoG neural responses as .npy files,
organized by subject and temporal window.

Source: Podcast dataset (ds005574). The preprocessing pipeline (high-gamma
extraction and windowing) follows Appendix A of the paper.

Preprocessing summary:
  - The transcript provides ~5137 word onsets.
  - Words whose onset is < 30s are excluded, because each audio input is a
    30s window ending at onset+0.2s; earlier words would be mostly
    zero-padded. This leaves 5060 words.
  - For each word, a 200ms ECoG window is extracted at one of two offsets
    from word onset:
      lang   = +150ms offset  (onset+150ms to onset+350ms)
      speech = -50ms offset   (onset-50ms  to onset+150ms)
  - ECoG data: high-gamma band, Z-scored per electrode
  - Only good ECOG electrodes are kept (bad electrodes excluded)
  - Sampling rate: 512 Hz -> 200ms = 102 time points

Directory structure:
  ecog/
  +-- sub-01/
  |   +-- lang/        (language window, +150ms offset)
  |   |   +-- word_0.npy
  |   |   +-- word_1.npy
  |   |   +-- ...
  |   +-- speech/      (speech window, -50ms offset)
  |       +-- word_0.npy
  |       +-- ...
  +-- sub-02/
  |   +-- lang/
  |   +-- speech/
  +-- ... (sub-01 through sub-09)

Each file:
  - Shape:  (n_electrodes, 102)
  - Dtype:  float64
  - Content: spatiotemporal ECoG response for one word.
             n_electrodes varies by subject; 102 time points are fixed.

Electrode counts per subject (good ECOG electrodes only):
  sub-01 (P01):  99    sub-04 (P04): 143    sub-07 (P07): 116
  sub-02 (P02):  90    sub-05 (P05): 159    sub-08 (P08):  72
  sub-03 (P03): 235    sub-06 (P06): 166    sub-09 (P09): 188

Each subject folder should contain 5060 files per window (lang and speech),
with indices matching the audio files (word_0 through word_5059).
