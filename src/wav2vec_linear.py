"""Wav2Vec2 encoder with linear projection head for ECoG-Tuning."""

import torch
from torch import nn
from transformers import Wav2Vec2Model


class Wav2Vec2Linear(nn.Module):
    """Wav2Vec2 Encoder + 12-layer concat + linear projection.

    Architecture:
        input_values (batch, seq_len) normalized waveform
        -> Wav2Vec2 Encoder (12 Transformer layers)
        -> last-10-token mean pooling per layer -> concat 12 layers (batch, 9216)
        -> Dropout -> Linear(9216, out_dim)
        -> reshape -> (batch, n_electrodes, 102)
    """

    def __init__(self, out_dim, model_name='facebook/wav2vec2-base',
                 n_electrodes=None, sampling_rate=16000, dropout=0.3):
        super(Wav2Vec2Linear, self).__init__()

        self.n_electrodes = n_electrodes
        self.sampling_rate = sampling_rate
        self.out_dim = out_dim

        assert n_electrodes is not None, "n_electrodes is required"
        assert out_dim == n_electrodes * 102, (
            f"out_dim should be n_electrodes * 102 = {n_electrodes * 102}, got {out_dim}")

        print(f"Loading Wav2Vec2 model: {model_name}")
        self.wav2vec_encoder = Wav2Vec2Model.from_pretrained(model_name)

        # Freeze CNN feature encoder and feature projection
        self.wav2vec_encoder.freeze_feature_encoder()
        for param in self.wav2vec_encoder.feature_projection.parameters():
            param.requires_grad = False

        print("Frozen layers:")
        for name, param in self.wav2vec_encoder.named_parameters():
            if not param.requires_grad:
                print(f"  {name}")

        feature_dim = self.wav2vec_encoder.config.hidden_size * 12

        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(feature_dim, out_dim)

        print(f"\nModel config:")
        print(f"  Wav2Vec2: {model_name}")
        print(f"  Hidden dim: {self.wav2vec_encoder.config.hidden_size}")
        print(f"  Feature dim: {feature_dim} (12 layers x {self.wav2vec_encoder.config.hidden_size})")
        print(f"  Output dim: {out_dim}")
        print(f"  Electrodes: {n_electrodes}, Time points: 102")
        print(f"  Dropout: {dropout}")

    def forward(self, input_values):
        """Forward pass.

        Args:
            input_values: (batch, seq_len) normalized waveform.

        Returns:
            (batch, n_electrodes, 102) spatiotemporal predictions.
        """
        outputs = self.wav2vec_encoder(
            input_values,
            output_hidden_states=True,
            return_dict=True
        )

        hidden_states = outputs.hidden_states

        last_10_features = []
        for layer_idx in range(1, 13):
            layer_hidden = hidden_states[layer_idx]
            last_10_tokens = layer_hidden[:, -10:, :]
            pooled = last_10_tokens.mean(dim=1)
            last_10_features.append(pooled)

        features = torch.cat(last_10_features, dim=1)
        features = self.dropout(features)
        output = self.linear(features)

        batch_size = output.shape[0]
        output = output.view(batch_size, self.n_electrodes, 102)
        return output

    def get_trainable_parameters(self):
        """Return trainable encoder parameters (excluding linear head)."""
        return list(filter(lambda p: p.requires_grad,
                           self.wav2vec_encoder.parameters()))
