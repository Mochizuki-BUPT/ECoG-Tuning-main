"""Whisper encoder with linear projection head for ECoG-Tuning."""

import torch
from torch import nn
from transformers import WhisperModel


class WhisperLinear(nn.Module):
    """Whisper Encoder + 12-layer concat + linear projection.

    Architecture:
        input_features (batch, 80, 3000)
        -> Whisper Encoder (12 Transformer layers)
        -> last-10-token mean pooling per layer -> concat 12 layers (batch, 9216)
        -> Dropout -> Linear(9216, out_dim)
        -> reshape -> (batch, n_electrodes, 102)
    """

    def __init__(self, out_dim, model_name='openai/whisper-small',
                 n_electrodes=None, sampling_rate=16000, dropout=0.3):
        super(WhisperLinear, self).__init__()

        self.n_electrodes = n_electrodes
        self.sampling_rate = sampling_rate
        self.out_dim = out_dim

        assert n_electrodes is not None, "n_electrodes is required"
        assert out_dim == n_electrodes * 102, (
            f"out_dim should be n_electrodes * 102 = {n_electrodes * 102}, got {out_dim}")

        # Load Whisper model, use encoder only
        print(f"Loading Whisper model: {model_name}")
        whisper_model = WhisperModel.from_pretrained(model_name)
        self.whisper_encoder = whisper_model.encoder

        # Freeze conv layers and positional embeddings
        non_trainables = ['conv1', 'conv2', 'embed_positions']
        for module_name in non_trainables:
            module = getattr(self.whisper_encoder, module_name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = False

        print("Frozen layers:")
        for name, param in self.whisper_encoder.named_parameters():
            if not param.requires_grad:
                print(f"  {name}")

        # 12 layers x hidden_size = 9216-dim feature
        feature_dim = whisper_model.config.hidden_size * 12

        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(feature_dim, out_dim)

        print(f"\nModel config:")
        print(f"  Whisper: {model_name}")
        print(f"  Hidden dim: {whisper_model.config.hidden_size}")
        print(f"  Feature dim: {feature_dim} (12 layers x {whisper_model.config.hidden_size})")
        print(f"  Output dim: {out_dim}")
        print(f"  Electrodes: {n_electrodes}, Time points: 102")
        print(f"  Dropout: {dropout}")

    def forward(self, input_features):
        """Forward pass.

        Args:
            input_features: (batch, 80, 3000) Log-Mel spectrogram.

        Returns:
            (batch, n_electrodes, 102) spatiotemporal predictions.
        """
        outputs = self.whisper_encoder(
            input_features,
            output_hidden_states=True,
            return_dict=True
        )

        # hidden_states: tuple of 13 tensors (embedding + 12 layers)
        # each shape: (batch, 1500, 768)
        hidden_states = outputs.hidden_states

        # Last-10-token mean pooling per layer, then concat 12 layers
        last_10_features = []
        for layer_idx in range(1, 13):
            layer_hidden = hidden_states[layer_idx]
            last_10_tokens = layer_hidden[:, -10:, :]
            pooled = last_10_tokens.mean(dim=1)
            last_10_features.append(pooled)

        features = torch.cat(last_10_features, dim=1)  # (batch, 9216)
        features = self.dropout(features)
        output = self.linear(features)

        batch_size = output.shape[0]
        output = output.view(batch_size, self.n_electrodes, 102)
        return output

    def get_trainable_parameters(self):
        """Return trainable encoder parameters (excluding linear head)."""
        return list(filter(lambda p: p.requires_grad,
                           self.whisper_encoder.parameters()))
