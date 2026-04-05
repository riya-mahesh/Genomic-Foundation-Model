"""
Custom attention mask for phylo-BERT.

Architecture:
    Input  = [seq1_tokens | seq2_tokens]  (concatenated, no separator)

Attention rules:
    - seq1 token i  : attends to seq1[0..L1-1] only  (cannot see seq2)
    - seq2 token t  : attends to seq1[0..L1-1] + seq2[0..t]  (causal within seq2)

This means:
    - seq1 is the "context" (homolog)
    - seq2 is predicted autoregressively conditioned on the full seq1

Mask layout  (True = allowed, False = blocked):

              seq1          seq2
         [0 .. L1-1]  [L1 .. L1+L2-1]
seq1  [   FULL ATTN  |   ALL ZEROS    ]
seq2  [   FULL ATTN  |  CAUSAL TRIL   ]
"""

import torch


def make_single_phylo_mask(seq1_len: int, seq2_len: int, device: torch.device) -> torch.Tensor:
    """
    Build a (L, L) boolean attention mask for a single (seq1, seq2) pair.
    True  = token CAN attend
    False = token CANNOT attend (will be converted to -inf before the softmax)

    Args:
        seq1_len : number of tokens in seq1  (homolog / context)
        seq2_len : number of tokens in seq2  (query / target)
        device   : torch device

    Returns:
        mask : (L, L) bool tensor   where L = seq1_len + seq2_len
    """
    L = seq1_len + seq2_len
    mask = torch.zeros(L, L, dtype=torch.bool, device=device)

    # ── seq1 attends to seq1 only ────────────────────────────────────
    mask[:seq1_len, :seq1_len] = True

    # ── seq2 attends to all of seq1 ──────────────────────────────────
    mask[seq1_len:, :seq1_len] = True

    # ── seq2 attends causally to seq2 ────────────────────────────────
    causal = torch.tril(
        torch.ones(seq2_len, seq2_len, dtype=torch.bool, device=device)
    )
    mask[seq1_len:, seq1_len:] = causal

    return mask  # (L, L)


def make_batch_phylo_mask(
    seq1_lens: list,
    seq2_lens: list,
    max_total_len: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Build a batched (B, 1, L_max, L_max) float attention mask.
    Padding positions (beyond the actual sequence length) are fully blocked.

    The mask is in additive format:
        0.0   → token CAN attend
        -inf  → token CANNOT attend

    ModernBERT / standard HuggingFace transformers expect this format when
    a 4-D mask is passed as `attention_mask`.

    Args:
        seq1_lens    : list of seq1 lengths, one per batch element
        seq2_lens    : list of seq2 lengths, one per batch element
        max_total_len: maximum total sequence length in the batch (for padding)
        device       : torch device

    Returns:
        batch_mask : (B, 1, L_max, L_max) float32 tensor
    """
    B = len(seq1_lens)
    # Start fully blocked (-inf everywhere)
    batch_mask = torch.full(
        (B, 1, max_total_len, max_total_len),
        fill_value=float("-inf"),
        dtype=torch.float32,
        device=device,
    )

    for i, (s1, s2) in enumerate(zip(seq1_lens, seq2_lens)):
        total = s1 + s2
        bool_mask = make_single_phylo_mask(s1, s2, device)  # (total, total)
        # Convert bool → additive float:  True→0.0, False→-inf
        float_mask = torch.zeros(total, total, dtype=torch.float32, device=device)
        float_mask[~bool_mask] = float("-inf")
        batch_mask[i, 0, :total, :total] = float_mask

    return batch_mask  # (B, 1, L_max, L_max)
