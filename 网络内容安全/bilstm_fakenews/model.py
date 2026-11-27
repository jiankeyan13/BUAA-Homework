"""
PyTorch BiLSTM models for binary fake news classification.
Faithfully ports author's Bi_LSTM_Create_Model.py (Embedding 100d -> BiLSTM 100 -> Sigmoid)
and provides regularized/pooled variants for controlled ablations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMClassifier(nn.Module):
    """
    BiLSTM classifier supporting two architecture variants:
    - 'last': Author's baseline architecture (Embedding -> BiLSTM(100) -> last fwd/bwd hidden -> Linear(200, 1))
    - 'pool': Improved variant (Embedding -> Dropout -> BiLSTM(100) -> Masked Mean+Max Pooling -> Dropout -> Linear(400, 1))
    - 'attn': Attention-pooled variant (Embedding -> Dropout -> BiLSTM(100) -> Additive Attention -> Dropout -> Linear(200, 1))
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 100,
        num_layers: int = 1,
        dropout: float = 0.0,
        arch: str = "last",
        pad_idx: int = 0,
    ):
        super().__init__()
        self.arch = arch
        self.pad_idx = pad_idx
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )

        self.head_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if arch == "last":
            self.fc = nn.Linear(hidden_dim * 2, 1)
        elif arch == "pool":
            self.fc = nn.Linear(hidden_dim * 4, 1)
        elif arch == "attn":
            self.attn_w = nn.Linear(hidden_dim * 2, hidden_dim)
            self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
            self.fc = nn.Linear(hidden_dim * 2, 1)
        else:
            raise ValueError(f"Unknown arch: {arch}")

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, T], lengths: [B]
        emb = self.embed_dropout(self.embedding(input_ids))

        packed = pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, _) = self.lstm(packed)

        if self.arch == "last":
            # h_n shape: [num_layers * 2, B, hidden_dim]; take last layer forward & backward
            fwd = h_n[-2]
            bwd = h_n[-1]
            feat = torch.cat([fwd, bwd], dim=-1)  # [B, 2H]
        else:
            out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=input_ids.size(1)
            )  # [B, T, 2H]
            max_t = out.size(1)
            mask = torch.arange(max_t, device=input_ids.device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T]

            if self.arch == "pool":
                mask_f = mask.unsqueeze(-1).float()
                mean_pool = (out * mask_f).sum(dim=1) / lengths.unsqueeze(1).clamp(min=1).float()
                out_masked = out.masked_fill(~mask.unsqueeze(-1), -1e9)
                max_pool = out_masked.max(dim=1).values
                feat = torch.cat([mean_pool, max_pool], dim=-1)  # [B, 4H]
            elif self.arch == "attn":
                scores = self.attn_v(torch.tanh(self.attn_w(out))).squeeze(-1)  # [B, T]
                scores = scores.masked_fill(~mask, -1e9)
                weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]
                feat = (out * weights).sum(dim=1)  # [B, 2H]

        logits = self.fc(self.head_dropout(feat)).squeeze(-1)
        return logits
