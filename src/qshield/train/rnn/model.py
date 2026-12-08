"""BiLSTM, BiGRU and ID-CNN taggers over word and character embeddings, with a CRF on top.

Inputs come from ``Vocab.encode``: ``word_ids [B,T]``, ``char_ids [B,T,C]`` and ``lengths [B]``. Padding is id 0 with a
zero embedding, and every layer keeps padded positions at zero or ignores them, so a sentence gets the same emissions
alone as it does inside a padded batch. ``forward`` returns emissions only; the CRF is ``RnnTagger.crf``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from qshield.train.torch_crf import PartialCRF

PAD = 0
ENCODERS = ("bilstm", "bigru", "idcnn")
CHAR_ENCODERS = ("cnn", "lstm")


@dataclass(frozen=True)
class Arch:
    """Hyperparameters of one tagger. ``hidden`` is per direction; ``filters`` is the ID-CNN width."""

    encoder: str
    char_encoder: str
    word_dim: int = 100
    char_dim: int = 30
    char_filters: int = 50
    char_hidden: int = 25
    hidden: int = 256
    layers: int = 1
    filters: int = 300
    dilations: tuple[int, ...] = (1, 1, 2)
    iterations: int = 4
    dropout: float = 0.5

    def __post_init__(self) -> None:
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {self.encoder!r}")
        if self.char_encoder not in CHAR_ENCODERS:
            raise ValueError(f"char_encoder must be one of {CHAR_ENCODERS}, got {self.char_encoder!r}")


class CharCNN(nn.Module):
    """Width-3 convolution over characters, max-pooled over the real characters of each word."""

    def __init__(self, n_chars: int, arch: Arch) -> None:
        super().__init__()
        self.embed = nn.Embedding(n_chars, arch.char_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(arch.char_dim, arch.char_filters, kernel_size=3, padding=1)
        self.out_dim = arch.char_filters

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """``char_ids [N,C]`` to ``[N, char_filters]``."""
        real = char_ids != PAD  # [N, C]
        x = self.embed(char_ids).transpose(1, 2)  # [N, char_dim, C]
        y = F.relu(self.conv(x)).masked_fill(~real.unsqueeze(1), 0.0)  # ReLU is >= 0, so 0 never beats a real value
        return y.max(dim=2).values


class CharBiLSTM(nn.Module):
    """BiLSTM over characters; the concatenated final states of both directions are the word's features."""

    def __init__(self, n_chars: int, arch: Arch) -> None:
        super().__init__()
        self.embed = nn.Embedding(n_chars, arch.char_dim, padding_idx=PAD)
        self.rnn = nn.LSTM(arch.char_dim, arch.char_hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * arch.char_hidden

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """``char_ids [N,C]`` to ``[N, 2 * char_hidden]``. A word with no real characters is read as one padding step."""
        lengths = (char_ids != PAD).sum(dim=1).clamp_min(1).cpu()
        packed = pack_padded_sequence(self.embed(char_ids), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        o, _ = pad_packed_sequence(out, batch_first=True, total_length=char_ids.shape[1])  # [N, C, 2 * char_hidden]
        n = self.out_dim // 2
        # Forward state is the output at each word's last real character; backward state is the output at position 0.
        last = o[torch.arange(char_ids.shape[0], device=o.device), lengths.to(o.device) - 1, :n]
        return torch.cat([last, o[:, 0, n:]], dim=1)


class RnnTagger(nn.Module):
    """Word and character embeddings, a BiLSTM, BiGRU or ID-CNN encoder, a linear layer, and a CRF."""

    def __init__(self, arch: Arch, n_words: int, n_chars: int, num_tags: int) -> None:
        super().__init__()
        self.arch = arch
        self.word_embed = nn.Embedding(n_words, arch.word_dim, padding_idx=PAD)
        if arch.char_encoder == "cnn":
            self.char_encoder: nn.Module = CharCNN(n_chars, arch)
        else:
            self.char_encoder = CharBiLSTM(n_chars, arch)
        in_dim = arch.word_dim + self.char_encoder.out_dim
        self.dropout = nn.Dropout(arch.dropout)

        if arch.encoder == "idcnn":
            self.proj = nn.Linear(in_dim, arch.filters)
            self.convs = nn.ModuleList(
                nn.Conv1d(arch.filters, arch.filters, kernel_size=3, padding=d, dilation=d) for d in arch.dilations
            )
            # Without normalisation the shared block's activations compound over every application and diverge.
            self.norms = nn.ModuleList(nn.LayerNorm(arch.filters) for _ in arch.dilations)
            out_dim = arch.filters
        else:
            cell = nn.LSTM if arch.encoder == "bilstm" else nn.GRU
            self.rnn = cell(
                in_dim,
                arch.hidden,
                num_layers=arch.layers,
                batch_first=True,
                bidirectional=True,
                dropout=arch.dropout if arch.layers > 1 else 0.0,
            )
            out_dim = 2 * arch.hidden
        self.classifier = nn.Linear(out_dim, num_tags)
        self.crf = PartialCRF(num_tags)

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return emissions ``[B, T, num_tags]``. ``char_ids`` gets one extra padding column, so ``C >= 1``."""
        batch, length = word_ids.shape
        char_ids = F.pad(char_ids, (0, 1), value=PAD)  # keeps the char axis at least 1 wide, even for C == 0
        chars = self.char_encoder(char_ids.reshape(batch * length, -1)).reshape(batch, length, -1)
        x = self.dropout(torch.cat([self.word_embed(word_ids), chars], dim=2))

        if self.arch.encoder == "idcnn":
            h = self._idcnn(self.proj(x), lengths, length)
        else:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            h, _ = pad_packed_sequence(out, batch_first=True, total_length=length)
        return self.classifier(self.dropout(h))

    def _idcnn(self, x: torch.Tensor, lengths: torch.Tensor, length: int) -> torch.Tensor:
        """Apply the dilated block ``iterations`` times with shared weights, normalising each position and zeroing padding after each conv."""
        mask = (torch.arange(length, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(2)  # [B,T,1]
        mask = mask.to(x.dtype)
        h = x * mask
        for _ in range(self.arch.iterations):
            for conv, norm in zip(self.convs, self.norms):
                y = conv(h.transpose(1, 2)).transpose(1, 2)
                h = F.relu(norm(y)) * mask
        return h
