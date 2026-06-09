This folder should contain preprocessed audio stimuli as .npy files.

Source: Podcast dataset (ds005574). Audio windowing follows Appendix A of
the paper.

Preprocessing summary:
  - The transcript provides ~5137 word onsets.
  - Words whose onset is < 30s are excluded, because each audio input is a
    30s window ending at onset+0.2s; earlier words would be mostly
    zero-padded. After filtering, 5060 words remain.
  - For each word, a 30s audio window is extracted:
    [onset - 29.8s, onset + 0.2s] at 16 kHz

Format:
  word_{i}.npy    (i = 0, 1, ..., 5059)

Each file:
  - Shape:  (480000,)
  - Dtype:  float32
  - Content: 30-second raw waveform at 16 kHz (480000 = 30s x 16000 Hz)

Total: 5060 files

All subjects share the same audio files.
