from transformers import TrainerCallback
import wandb


class PercentIdentityLoggingCallback(TrainerCallback):
    """Logs mean percent identity of training batches to wandb."""

    def on_step_end(self, args, state, control, **kwargs):
        logs = kwargs.get("logs", {})
        if "percent_identity" in logs:
            wandb.log(
                {"percent_identity": logs["percent_identity"]},
                step=state.global_step,
            )