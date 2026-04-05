# type: ignore
import time
import numpy as np
import pandas as pd
import torch
import wandb
from sklearn.metrics import roc_auc_score
from transformers import TrainerCallback
from torch.distributed import is_initialized, get_rank, barrier, all_gather_object


class ZeroShotVEPEvaluationCallback(TrainerCallback):
    """
    Evaluates zero-shot variant effect prediction (VEP) during training.

    For the custom-mask phylo architecture (training_type="phylo_concat"):
        - Feed the single query sequence as BOTH seq1 and seq2
          (i.e. concatenate seq with itself, seq1=seq, seq2=seq)
        - The custom mask lets seq2 token t attend to all of seq1 + seq2[0:t]
        - At each position t, extract logits for the query token
        - log_odds = log P(alt | seq) - log P(ref | seq)

    For standard MLM (training_type="MLM"):
        - Mask the variant position, run forward, compare ref vs alt logprobs

    Score negation: higher score = more pathogenic (as in ClinVar convention).
    """

    def __init__(
        self,
        tokenizer,
        input_csv: str,
        trainer,
        max_len: int = 512,
        eval_every_n_steps: int = 2500,
        batch_size: int = 128,
        training_type: str = "phylo_concat",
    ):
        self.tokenizer = tokenizer
        self.input_csv = input_csv
        self.max_len = max_len
        self.eval_every_n_steps = eval_every_n_steps
        self.trainer = trainer
        self.batch_size = batch_size
        self.start_time = time.time()
        self.training_type = training_type

        self.df = pd.read_csv(
            input_csv,
            usecols=["sequence", "pos", "ref", "alt", "label"],
            dtype={"pos": np.int32, "label": np.int8},
        )

    # ──────────────────────────────────────────────────────────────────
    # Dispatch
    # ──────────────────────────────────────────────────────────────────

    def compute_log_odds_batch(self, model, seqs, poses, refs, alts):
        if self.training_type == "MLM":
            return self._log_odds_mlm(model, seqs, poses, refs, alts)
        elif self.training_type in ("phylo_concat", "phylo_encoder_only"):
            return self._log_odds_phylo_concat(model, seqs, poses, refs, alts)
        else:
            raise ValueError(f"Unknown training_type: {self.training_type}")

    # ──────────────────────────────────────────────────────────────────
    # MLM scoring
    # ──────────────────────────────────────────────────────────────────

    def _log_odds_mlm(self, model, seqs, poses, refs, alts):
        """
        Mask the variant position, run forward, compare ref vs alt logprobs.
        log_odds = log P(alt | masked_seq) - log P(ref | masked_seq)
        """
        valid_data = []
        for i, (seq, pos, ref, alt) in enumerate(zip(seqs, poses, refs, alts)):
            if len(seq) <= self.max_len and pos < len(seq) and seq[pos] == ref:
                masked = seq[:pos] + self.tokenizer.mask_token + seq[pos + 1:]
                valid_data.append((i, masked, ref, alt))

        if not valid_data:
            return [None] * len(seqs)

        indices, masked_seqs, valid_refs, valid_alts = zip(*valid_data)

        inputs = self.tokenizer(
            list(masked_seqs),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_len,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits

        mask_token_id = self.tokenizer.mask_token_id
        mask_indices = (inputs["input_ids"] == mask_token_id).nonzero(as_tuple=False)

        results = [None] * len(seqs)
        for (batch_idx, token_idx), input_idx in zip(mask_indices, indices):
            ref_id = self.tokenizer.convert_tokens_to_ids(valid_refs[batch_idx])
            alt_id = self.tokenizer.convert_tokens_to_ids(valid_alts[batch_idx])
            if ref_id is None or alt_id is None:
                continue
            prob = torch.nn.functional.softmax(logits[batch_idx, token_idx], dim=0)
            log_odds = (torch.log(prob[alt_id]) - torch.log(prob[ref_id])).item()
            results[input_idx] = log_odds

        return results

    # ──────────────────────────────────────────────────────────────────
    # Phylo concat scoring
    # ──────────────────────────────────────────────────────────────────

    def _log_odds_phylo_concat(self, model, seqs, poses, refs, alts):
        """
        For the custom-mask concatenated architecture.

        We feed seq as BOTH seq1 and seq2 (seq1=seq, seq2=seq).
        The custom mask means:
          - seq1 attends to itself only
          - seq2 token t attends to full seq1 + seq2[0..t]

        This gives the model the full sequence as context (via seq1) and
        also a causal left-context (via seq2 prefix). We extract logits
        from the seq2 portion at the variant position.

        No masking needed — this is a purely autoregressive evaluation.
        log_odds = log P(alt | seq) - log P(ref | seq)
        """
        from gLM.collator.attention_mask import make_batch_phylo_mask

        results = [None] * len(seqs)
        device = next(model.parameters()).device

        valid_data = []
        for i, (seq, pos, ref, alt) in enumerate(zip(seqs, poses, refs, alts)):
            if len(seq) <= self.max_len and pos < len(seq) and seq[pos] == ref:
                ref_id = self.tokenizer.convert_tokens_to_ids(ref)
                alt_id = self.tokenizer.convert_tokens_to_ids(alt)
                if ref_id is None or alt_id is None:
                    continue
                valid_data.append((i, seq, pos, ref_id, alt_id))

        if not valid_data:
            return results

        indices, valid_seqs, valid_poses, ref_ids, alt_ids = zip(*valid_data)

        # Tokenize seq as BOTH seq1 and seq2
        enc = self.tokenizer(
            list(valid_seqs),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_len,
        )

        input_ids_1 = enc["input_ids"]   # (B, L)
        input_ids_2 = enc["input_ids"]   # same sequence
        seq_lens = enc["attention_mask"].sum(dim=1).tolist()

        B = input_ids_1.shape[0]
        L = input_ids_1.shape[1]
        L_total = L + L  # seq1 concat seq2

        # Concatenate: [seq1 | seq2]
        input_ids = torch.cat([input_ids_1, input_ids_2], dim=1).to(device)

        # Build custom attention mask
        attention_mask = make_batch_phylo_mask(
            seq1_lens=seq_lens,
            seq2_lens=seq_lens,
            max_total_len=L_total,
            device=device,
        )  # (B, 1, L_total, L_total)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits  # (B, L_total, V)

        # Extract logits from seq2 portion at the variant position
        # seq2 starts at offset L in the concatenated sequence
        for batch_idx, (seq, pos, ref_id, alt_id) in enumerate(
            zip(valid_seqs, valid_poses, ref_ids, alt_ids)
        ):
            token_pos_in_seq2 = L + pos  # offset by seq1 length (L = padded L1)
            if token_pos_in_seq2 >= L_total:
                continue

            prob = torch.nn.functional.softmax(
                logits[batch_idx, token_pos_in_seq2], dim=0
            )
            log_odds = (torch.log(prob[alt_id]) - torch.log(prob[ref_id])).item()
            results[indices[batch_idx]] = log_odds

        return results

    # ──────────────────────────────────────────────────────────────────
    # Eval runner (distributed)
    # ──────────────────────────────────────────────────────────────────

    def run_vep_eval(self, model, step_id):
        rank = get_rank() if is_initialized() else 0
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        print(f"[Rank {rank}] Starting zero-shot VEP eval @ step {step_id}", flush=True)

        seqs   = self.df["sequence"].values
        poses  = self.df["pos"].values
        refs   = self.df["ref"].values
        alts   = self.df["alt"].values
        labels = self.df["label"].to_numpy(dtype=np.int8)

        n = len(labels)
        indices = np.arange(n)
        shard_indices = indices[rank::world_size]
        preds_shard = np.full(len(shard_indices), np.nan, dtype=np.float32)

        was_training = model.training
        model.eval()
        start_time = time.time()

        with torch.no_grad():
            for i in range(0, len(shard_indices), self.batch_size):
                batch_ids   = shard_indices[i: i + self.batch_size]
                batch_seqs  = seqs[batch_ids]
                batch_poses = poses[batch_ids]
                batch_refs  = refs[batch_ids]
                batch_alts  = alts[batch_ids]

                batch_scores = self.compute_log_odds_batch(
                    model, batch_seqs, batch_poses, batch_refs, batch_alts
                )

                for j, score in enumerate(batch_scores):
                    if score is not None:
                        # Negate: higher = more pathogenic (ClinVar convention)
                        preds_shard[i + j] = -float(score)

                if i % 10000 == 0:
                    print(
                        f"[Rank {rank}] VEP progress: {i}/{len(shard_indices)}",
                        flush=True,
                    )

        if was_training:
            model.train()

        # All-gather across ranks
        gathered_data = [None] * world_size
        local_data = list(
            zip(
                shard_indices.tolist(),
                preds_shard.tolist(),
                labels[shard_indices].tolist(),
            )
        )
        all_gather_object(gathered_data, local_data)

        if rank == 0:
            flat_preds = np.full(n, np.nan, dtype=np.float32)
            for data in gathered_data:
                for idx, pred, _ in data:
                    flat_preds[idx] = pred

            mask = ~np.isnan(flat_preds)
            if mask.sum() >= 10 and labels[mask].min() != labels[mask].max():
                auc = roc_auc_score(labels[mask], flat_preds[mask])
                print(f"AUC at step {step_id}: {auc:.4f}", flush=True)
                wandb.log(
                    {
                        "zero_shot_vep_auc": auc,
                        "step": step_id,
                        "elapsed_hours": (time.time() - self.start_time) / 3600,
                    }
                )
            else:
                print(
                    f"Skipping AUC at step {step_id}: insufficient data", flush=True
                )

            print(
                f"[TIMER] VEP eval took {time.time() - start_time:.2f}s",
                flush=True,
            )

        if is_initialized():
            barrier()

    # ──────────────────────────────────────────────────────────────────
    # Hooks
    # ──────────────────────────────────────────────────────────────────

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_every_n_steps == 0 and state.global_step > 0:
            self.run_vep_eval(model, step_id=state.global_step)
        return control
