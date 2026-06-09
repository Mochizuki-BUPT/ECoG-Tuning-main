"""Audio waveform normalizer for HuBERT and Wav2Vec2 models."""

import torch
from transformers import Wav2Vec2FeatureExtractor


class AudioFeatureExtractorWrapper:
    """Normalizes raw audio waveforms for HuBERT/Wav2Vec2 input."""

    def __init__(self, model_name, sampling_rate=16000):
        self.sampling_rate = sampling_rate
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)

    def __call__(self, audio_waveform):
        """Normalize audio waveform.

        Args:
            audio_waveform: torch.Tensor or numpy.ndarray,
                shape (batch, n_samples) or (n_samples,).

        Returns:
            torch.Tensor: (batch, n_samples) normalized waveform.
        """
        if isinstance(audio_waveform, torch.Tensor):
            audio_np = audio_waveform.cpu().numpy()
        else:
            audio_np = audio_waveform

        if audio_np.ndim == 1:
            audio_list = [audio_np]
        elif audio_np.ndim == 2:
            audio_list = [audio_np[i] for i in range(audio_np.shape[0])]
        else:
            raise ValueError(
                f"audio_waveform must be 1D or 2D, got shape {audio_np.shape}")

        features = self.feature_extractor(
            audio_list,
            sampling_rate=self.sampling_rate,
            return_tensors='pt',
            padding=True
        )

        return features.input_values
