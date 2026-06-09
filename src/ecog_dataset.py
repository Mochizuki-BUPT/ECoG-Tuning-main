"""ECoG dataset for word-level neural supervision."""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


def generate_split(n_words):
    """Generate a deterministic train/val/test split of word indices.

    Args:
        n_words: Total number of words in the dataset.

    Returns:
        dict with keys 'train', 'val', 'test', each a list of word indices.
    """
    block_size = n_words // 10
    blocks = []
    for i in range(10):
        start = i * block_size
        end = n_words if i == 9 else (i + 1) * block_size
        blocks.append(list(range(start, end)))

    rng = np.random.RandomState(42)
    order = list(range(10))
    rng.shuffle(order)

    test_indices = blocks[order[0]]
    val_indices = blocks[order[1]]
    train_indices = []
    for idx in order[2:]:
        train_indices.extend(blocks[idx])

    return {'train': train_indices, 'val': val_indices, 'test': test_indices}


class ECoGDataset(Dataset):
    """ECoG dataset for word-level neural supervision.

    Args:
        subject_id: Subject number (1-9).
        window: 'lang' or 'speech'.
        split: 'train', 'val', or 'test'.
        data_dir: Path to preprocessed data root.
    """

    def __init__(self, subject_id, window, split='train', data_dir='preprocessed'):
        super().__init__()

        self.subject_id = subject_id
        self.window = window
        self.split = split
        self.data_dir = Path(data_dir)

        assert 1 <= subject_id <= 9, "subject_id must be in [1, 9]"
        assert window in ('lang', 'speech'), (
            f"window must be 'lang' or 'speech', got {window}")
        assert split in ('train', 'val', 'test'), (
            f"split must be 'train', 'val', or 'test', got {split}")

        self.audio_dir = self.data_dir / 'audio'
        self.ecog_dir = self.data_dir / 'ecog' / f'sub-{subject_id:02d}' / window

        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {self.audio_dir}")
        if not self.ecog_dir.exists():
            raise FileNotFoundError(f"ECoG directory not found: {self.ecog_dir}")

        n_words = len(list(self.audio_dir.glob('word_*.npy')))
        splits = generate_split(n_words)
        self.word_indices = splits[split]

        print(f"ECoGDataset: subject={subject_id}, window={window}, "
              f"split={split}, n_words={len(self.word_indices)} "
              f"(total={n_words})")

    def __len__(self):
        return len(self.word_indices)

    def __getitem__(self, idx):
        """Return a single sample.

        Returns:
            audio: (480000,) raw waveform.
            target: (n_electrodes, 102) spatiotemporal ECoG response.
        """
        word_idx = self.word_indices[idx]

        audio = np.load(self.audio_dir / f'word_{word_idx}.npy')
        audio = torch.from_numpy(audio).float()

        ecog = np.load(self.ecog_dir / f'word_{word_idx}.npy')
        target = torch.from_numpy(ecog).float()

        return audio, target


def collate_fn(batch):
    """Collate function for DataLoader.

    Args:
        batch: list of (audio, target) tuples.

    Returns:
        audios: (batch_size, 480000).
        targets: (batch_size, n_electrodes, 102).
    """
    audios = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    return audios, targets
