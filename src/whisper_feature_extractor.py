"""Whisper Log-Mel feature extractor wrapper for ECoG-Tuning."""

import torch
from transformers import WhisperFeatureExtractor as HFWhisperFeatureExtractor


class WhisperFeatureExtractorWrapper:
    """Converts raw audio waveforms to Whisper Log-Mel spectrograms."""

    def __init__(self, model_name='openai/whisper-small', sampling_rate=16000):
        self.sampling_rate = sampling_rate
        self.feature_extractor = HFWhisperFeatureExtractor.from_pretrained(model_name)

    def __call__(self, audio_waveform):
        """Extract Log-Mel spectrogram features.

        Args:
            audio_waveform: torch.Tensor or numpy.ndarray,
                shape (batch, n_samples) or (n_samples,).

        Returns:
            torch.Tensor: (batch, 80, 3000) or (1, 80, 3000).
        """
        if isinstance(audio_waveform, torch.Tensor):
            audio_waveform = audio_waveform.cpu().numpy()

        if audio_waveform.ndim == 1:
            features = self.feature_extractor(
                audio_waveform,
                sampling_rate=self.sampling_rate,
                return_tensors='pt'
            )
        elif audio_waveform.ndim == 2:
            features = self.feature_extractor(
                [audio_waveform[i] for i in range(audio_waveform.shape[0])],
                sampling_rate=self.sampling_rate,
                return_tensors='pt',
                padding=True
            )
        else:
            raise ValueError(
                f"audio_waveform must be 1D or 2D, got shape {audio_waveform.shape}")

        return features.input_features
