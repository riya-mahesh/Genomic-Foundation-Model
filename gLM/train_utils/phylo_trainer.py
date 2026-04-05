"""
PhyloTrainer — extends HuggingFace Trainer for the custom-mask phylo architecture.

Key responsibilities:
  1. Move the 4D float attention_mask to the correct device before the forward pass.
     HuggingFace Trainer normally only handles 1D/2D attention masks.
  2. Strip non-model keys (seq1_lens, seq2_lens, percent_identity) from the batch
     before passing to the model, but log percent_identity to wandb.
  3. Everything else (DDP, gradient accumulation, checkpointing) is inherited.
"""

import torch
import wandb
from transformers import Trainer
from transformers.trainer import logger


class PhyloTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Override compute_loss to:
          - Pop non-model keys before forward pass
          - Log percent_identity to wandb on rank 0
        """
        # ── Pop metadata keys — not consumed by the model ─────────────
        seq1_lens = inputs.pop("seq1_lens", None)
        seq2_lens = inputs.pop("seq2_lens", None)
        percent_identity = inputs.pop("percent_identity", None)

        # ── Log percent identity ───────────────────────────────────────
        if (
            percent_identity is not None
            and self.args.process_index == 0
            and self.state.global_step % self.args.logging_steps == 0
        ):
            pid_mean = percent_identity.float().mean().item()
            wandb.log(
                {"percent_identity": pid_mean},
                step=self.state.global_step,
            )

        # ── Standard forward + loss ────────────────────────────────────
        outputs = model(**inputs)
        loss = outputs.loss

        return (loss, outputs) if return_outputs else loss

    def _prepare_inputs(self, inputs):
        """
        Override _prepare_inputs to correctly handle the 4D attention_mask.

        HuggingFace's default _prepare_inputs moves tensors to device,
        but ModernBERT may reject a 4D mask if it expects 2D. We move
        everything to device and let ModernBERT handle the mask internally.
        """
        inputs = super()._prepare_inputs(inputs)

        # Ensure attention_mask is float32 (additive format) on the right device
        if "attention_mask" in inputs and inputs["attention_mask"].dtype != torch.float32:
            inputs["attention_mask"] = inputs["attention_mask"].to(torch.float32)

        return inputs
