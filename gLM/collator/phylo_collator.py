"""
PhyloCollator — collates (aligned_seq1, aligned_seq2, pid) triples into
model-ready batches for the custom-mask concatenated architecture.

Input format (from dataset):
    (a1, a2, pid)
    a1 : aligned homolog   (seq1 / context)  — may contain '-' gaps
    a2 : aligned query     (seq2 / target)   — may contain '-' gaps
    pid: percent identity (float)

Output batch keys:
    input_ids        : (B, L1_max + L2_max)  — seq1 tokens then seq2 tokens
    attention_mask   : (B, 1, L_total, L_total) float additive mask
    labels           : (B, L1_max + L2_max)  — -100 at seq1 and padding positions
    seq1_lens        : (B,) int tensor — needed by trainer for logging
    seq2_lens        : (B,) int tensor
    percent_identity : (B,) float tensor

Why this architecture?
    seq1 (homolog) is the evolutionary context.
    seq2 (query) is predicted token-by-token conditioned on the full seq1
    and the causal prefix of seq2. This is strictly more informative than
    standard MLM because:
      1. seq1 can never "cheat" by looking at seq2
      2. seq2 prediction uses the full homolog + left context, not a random mask
"""

import torch
from .attention_mask import make_batch_phylo_mask


class PhyloCollator:
    """
    Collates aligned protein sequence pairs into batches for
    the concatenated custom-mask BERT architecture.

    Args:
        tokenizer   : PhyloTokenizerLoader (wraps PreTrainedTokenizerFast)
        max_seq_len : maximum total tokens per sequence (seq1 OR seq2 individually)
    """

    def __init__(self, tokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.gap_token_id = tokenizer.convert_tokens_to_ids("[GAP]")
        self.pad_token_id = tokenizer.pad_token_id

        # Sanity check — [GAP] must NOT map to [UNK]
        unk_id = tokenizer.unk_token_id
        assert self.gap_token_id != unk_id, (
            f"[GAP] token maps to [UNK] (id={unk_id}). "
            "Please use phylo_char_tokenizer which defines [GAP] as id=5."
        )

    def _tokenize(self, seqs: list) -> dict:
        """
        Tokenize a list of sequences (strings with possible [GAP] tokens).
        Gaps in the aligned sequences are already represented as '-' characters;
        we replace them with '[GAP]' so the tokenizer maps them to id=5.
        """
        # Replace '-' with '[GAP]' so tokenizer handles them correctly
        cleaned = ["".join("[GAP]" if c == "-" else c for c in seq) for seq in seqs]
        return self.tokenizer(
            cleaned,
            padding="longest",
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

    def __call__(self, batch):
        """
        Args:
            batch : list of (a1, a2, pid) tuples

        Returns:
            dict with keys:
                input_ids        (B, L_total)
                attention_mask   (B, 1, L_total, L_total)
                labels           (B, L_total)
                seq1_lens        (B,)
                seq2_lens        (B,)
                percent_identity (B,)
        """
        a1s, a2s, pids = zip(*batch)

        # ── Tokenize seq1 and seq2 separately ────────────────────────
        enc1 = self._tokenize(list(a1s))  # (B, L1_max)
        enc2 = self._tokenize(list(a2s))  # (B, L2_max)

        input_ids_1 = enc1["input_ids"]   # (B, L1_max)
        input_ids_2 = enc2["input_ids"]   # (B, L2_max)

        B = input_ids_1.shape[0]
        L1_max = input_ids_1.shape[1]
        L2_max = input_ids_2.shape[1]
        L_total = L1_max + L2_max

        # ── Compute actual (non-padding) lengths ──────────────────────
        # attention_mask from tokenizer: 1=real token, 0=pad
        seq1_lens = enc1["attention_mask"].sum(dim=1).tolist()  # list of ints
        seq2_lens = enc2["attention_mask"].sum(dim=1).tolist()

        # ── Concatenate input_ids: [seq1 | seq2] ─────────────────────
        input_ids = torch.cat([input_ids_1, input_ids_2], dim=1)  # (B, L_total)

        # ── Build custom attention mask ───────────────────────────────
        # Shape: (B, 1, L_total, L_total), float additive (0 or -inf)
        attention_mask = make_batch_phylo_mask(
            seq1_lens=seq1_lens,
            seq2_lens=seq2_lens,
            max_total_len=L_total,
            device=torch.device("cpu"),  # collator runs on CPU; model moves it to GPU
        )

        # ── Build labels ──────────────────────────────────────────────
        # Only supervise seq2 positions; ignore seq1 and all padding
        labels = input_ids.clone()
        # Mask out seq1 region entirely
        labels[:, :L1_max] = -100
        # Mask out padding in seq2 region
        labels[input_ids == self.pad_token_id] = -100

        # ── Sanity checks ─────────────────────────────────────────────
        for i in range(B):
            s1 = seq1_lens[i]
            s2 = seq2_lens[i]
            # All of seq1 should be -100 in labels
            assert (labels[i, :L1_max] == -100).all(), \
                f"Sample {i}: seq1 labels not fully masked"
            # seq2 real tokens should NOT all be -100
            real_seq2_labels = labels[i, L1_max: L1_max + s2]
            assert (real_seq2_labels != -100).any(), \
                f"Sample {i}: seq2 has no real labels to predict"

        return {
            "input_ids": input_ids,                              # (B, L_total)
            "attention_mask": attention_mask,                    # (B, 1, L_total, L_total)
            "labels": labels,                                    # (B, L_total)
            "seq1_lens": torch.tensor(seq1_lens, dtype=torch.long),   # (B,)
            "seq2_lens": torch.tensor(seq2_lens, dtype=torch.long),   # (B,)
            "percent_identity": torch.tensor(pids, dtype=torch.float32),  # (B,)
        }
