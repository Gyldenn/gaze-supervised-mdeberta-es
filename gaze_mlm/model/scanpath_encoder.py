"""GRU encoder over scanpath-reordered token embeddings + one-hot helper."""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ScanpathEncoder(nn.Module):
    """GRU over scanpath-reordered token embeddings.

    Returns per-timestep hidden states so predictions can be made at every
    fixation position (needed for MLM, unlike the classification paper which
    only used the final state).
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        reordered: torch.Tensor,
        scanpath_lengths: torch.Tensor,
        cls_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            reordered: (B, sp_len, H) -- embeddings already reordered by fixation.
            scanpath_lengths: (B,) -- real (unpadded) length of each scanpath.
            cls_embedding: (B, H) -- [CLS] embedding, used as GRU h0.

        Returns:
            (B, sp_len, H) -- per-timestep GRU hidden states.
        """
        x = self.dropout(reordered)

        gru_dtype = next(self.gru.parameters()).dtype
        x = x.to(gru_dtype)

        lengths = scanpath_lengths.clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)

        h0 = cls_embedding.unsqueeze(0).contiguous().to(gru_dtype)
        packed_out, _ = self.gru(packed, h0)

        output, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=reordered.shape[1]
        )
        return output


def build_scanpath_one_hot(
    fixation_token_pos: torch.Tensor,
    scanpath_lengths: torch.Tensor,
    seq_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a differentiable one-hot matrix mapping scanpath steps -> token positions.

    Shape: (B, sp_len, seq_len) where one_hot[b, t, s] = 1 iff at scanpath
    step t the fixation landed on original token position s, and step t is
    within the real (non-padded) scanpath length.
    """
    B, sp_len = fixation_token_pos.shape
    device = fixation_token_pos.device

    token_ids = torch.arange(seq_len, device=device)[None, None, :].expand(B, sp_len, seq_len)
    one_hot = (token_ids == fixation_token_pos.unsqueeze(-1)).to(dtype)

    sp_mask = (
        torch.arange(sp_len, device=device)[None, :] < scanpath_lengths[:, None]
    ).to(dtype)
    one_hot = one_hot * sp_mask.unsqueeze(-1)
    return one_hot
