# type: ignore
import os
from dataclasses import dataclass, field
from typing import Literal

import torch
import wandb
from transformers import HfArgumentParser, TrainingArguments

from gLM.callbacks import ZeroShotVEPEvaluationCallback, PercentIdentityLoggingCallback
from gLM.collator import PhyloCollator
from gLM.dataset import (
    Uniref90ArrowDatasetForFASTA,
    Uniref90ArrowEvalDatasetForFASTA,
    Uniref90ArrowDatasetForLMDB,
    Uniref90ArrowEvalDatasetForLMDB,
)
from gLM.models import ProteinBertModel
from gLM.tokenizers import PhyloTokenizerLoader
from gLM.train_utils import PhyloTrainer


# ── Rank-0-only print ──────────────────────────────────────────────────────────
def print_rank0(*args, **kwargs):
    if int(os.environ.get("RANK", "0")) == 0:
        print(*args, **kwargs)


# ══════════════════════════════════════════════════════════════════════════════
# Argument dataclasses
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelArguments:
    tokenizer_path: str = field(
        default="./phylo_char_tokenizer",
        metadata={"help": "Path to the phylo_char_tokenizer directory (must contain [GAP] token)"},
    )
    max_position_embeddings: int = field(
        default=1024,
        metadata={"help": "Max length for a SINGLE sequence (seq1 or seq2). "
                           "Total input = 2 × this value."},
    )
    attn_implementation: Literal["flash_attention_2", "sdpa"] = field(
        default="flash_attention_2",
        metadata={"help": "Attention backend. Use sdpa for debugging on CPU."},
    )


@dataclass
class DataArguments:
    train_dataset_type: Literal["uniref90_arrow_fasta", "uniref90_arrow_lmdb"] = field(
        default="uniref90_arrow_fasta",
        metadata={"help": "Which dataset backend to use"},
    )
    train_dataset_path: str = field(
        default="/gpfs/data/brandeslab/Data/uniref/uniref90_clusters_arrow/train",
        metadata={"help": "Path to the HuggingFace arrow dataset (train split)"},
    )
    val_dataset_path: str = field(
        default="/gpfs/data/brandeslab/Data/uniref/uniref90_clusters_arrow/test",
        metadata={"help": "Path to the HuggingFace arrow dataset (val split)"},
    )
    fasta_path: str = field(
        default="/gpfs/data/brandeslab/Data/uniref/uniref100.fasta",
        metadata={"help": "Path to UniRef100 FASTA (used with uniref90_arrow_fasta)"},
    )
    index_db_path: str = field(
        default="/gpfs/data/brandeslab/User/as12267/uniref100.idx",
        metadata={"help": "Path to SeqIO index DB for FASTA"},
    )
    lmdb_path: str = field(
        default="/gpfs/data/brandeslab/Data/uniref/uniref100_bk.lmdb",
        metadata={"help": "Path to LMDB sequence store (used with uniref90_arrow_lmdb)"},
    )
    vep_input_csv: str = field(
        default="/gpfs/data/brandeslab/Data/clinvar_AA_zero_shot_input.csv",
        metadata={"help": "ClinVar CSV for zero-shot VEP evaluation"},
    )


@dataclass
class CustomTrainingArguments(TrainingArguments):
    # ── Run identity ──────────────────────────────────────────────────
    run_name: str = field(default="phylo_bert_665M")
    output_dir: str = field(default="/gpfs/data/brandeslab/phylo_llm_checkpts")

    # ── Schedule ──────────────────────────────────────────────────────
    max_steps: int = field(default=300_000)
    learning_rate: float = field(default=3e-4)
    lr_scheduler_type: str = field(default="cosine")
    warmup_steps: int = field(default=2000)
    weight_decay: float = field(default=0.01)

    # ── Batch / accumulation ──────────────────────────────────────────
    per_device_train_batch_size: int = field(default=8)
    gradient_accumulation_steps: int = field(default=8)
    per_device_eval_batch_size: int = field(default=16)

    # ── Logging / saving / eval ───────────────────────────────────────
    logging_steps: int = field(default=50)
    save_steps: int = field(default=5000)
    save_total_limit: int = field(default=5)
    eval_strategy: str = field(default="steps")
    eval_steps: int = field(default=5000)
    vep_eval_steps: int = field(default=5000)

    # ── Data loading ──────────────────────────────────────────────────
    dataloader_num_workers: int = field(default=16)
    dataloader_persistent_workers: bool = field(default=True)
    dataloader_prefetch_factor: int = field(default=4)

    # ── Precision / misc ──────────────────────────────────────────────
    bf16: bool = field(default=True)
    fp16: bool = field(default=False)
    report_to: str = field(default="wandb")
    remove_unused_columns: bool = field(default=False)
    group_by_length: bool = field(default=False)
    ddp_find_unused_parameters: bool = field(default=False)
    logging_strategy: str = field(default="steps")
    save_strategy: str = field(default="steps")
    include_num_input_tokens_seen: str = field(default="non_padding")


@dataclass
class WandbArguments:
    wandb_project: str = field(default="phylo-llm")
    wandb_entity: str = field(default="sinha-anushka12-na")
    disable_wandb: bool = field(default=False)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Parse args ────────────────────────────────────────────────────
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, CustomTrainingArguments, WandbArguments)
    )
    model_args, data_args, training_args, wandb_args = (
        parser.parse_args_into_dataclasses()
    )

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    print(
        f"RANK={rank} LOCAL_RANK={local_rank} "
        f"WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
        f"MASTER_ADDR={os.environ.get('MASTER_ADDR')} "
        f"MASTER_PORT={os.environ.get('MASTER_PORT')}"
    )

    # ── WandB ─────────────────────────────────────────────────────────
    if not wandb_args.disable_wandb and rank == 0:
        wandb.init(
            project=wandb_args.wandb_project,
            name=training_args.run_name,
            entity=wandb_args.wandb_entity,
        )
    else:
        wandb.init(mode="disabled")

    # ── Tokenizer ─────────────────────────────────────────────────────
    tokenizer = PhyloTokenizerLoader(model_args.tokenizer_path)

    gap_id = tokenizer.convert_tokens_to_ids("[GAP]")
    dash_id = tokenizer.convert_tokens_to_ids("-")

    print_rank0("=" * 60)
    print_rank0("TOKENIZER CHECKS")
    print_rank0(f"  vocab_size    : {tokenizer.vocab_size}")
    print_rank0(f"  pad_token_id  : {tokenizer.pad_token_id}")
    print_rank0(f"  mask_token_id : {tokenizer.mask_token_id}")
    print_rank0(f"  [GAP] id      : {gap_id}  (must NOT equal unk_id={tokenizer.unk_token_id})")
    print_rank0(f"  '-'   id      : {dash_id}")
    print_rank0("=" * 60)

    assert gap_id != tokenizer.unk_token_id, (
        "[GAP] maps to [UNK] — wrong tokenizer! Use phylo_char_tokenizer."
    )

    # ── Model ─────────────────────────────────────────────────────────
    print_rank0("Building 665M ModernBERT model...")
    model = ProteinBertModel(
        vocab_size=tokenizer.vocab_size,
        tokenizer=tokenizer,
        attn_implementation=model_args.attn_implementation,
    ).build()

    model.gradient_checkpointing_enable()

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print_rank0(f"Model parameters : {n_params:,}")
    print_rank0(f"Hidden size      : {model.config.hidden_size}")
    print_rank0(f"Device           : {device}")

    # ── Output dir ────────────────────────────────────────────────────
    training_args.output_dir = (
        f"{training_args.output_dir}/{training_args.run_name}"
    )
    print_rank0(f"Checkpoints → {training_args.output_dir}")
    print_rank0(f"max_position_embeddings (per seq): {model_args.max_position_embeddings}")
    print_rank0(f"Total input length (seq1+seq2)   : {2 * model_args.max_position_embeddings}")

    # ── Datasets ──────────────────────────────────────────────────────
    if data_args.train_dataset_type == "uniref90_arrow_fasta":
        print_rank0("Dataset backend: FASTA + index")
        train_ds = Uniref90ArrowDatasetForFASTA(
            dataset_path=data_args.train_dataset_path,
            fasta_path=data_args.fasta_path,
            idx_db_path=data_args.index_db_path,
        )
        val_ds = Uniref90ArrowEvalDatasetForFASTA(
            dataset_path=data_args.val_dataset_path,
            fasta_path=data_args.fasta_path,
            idx_db_path=data_args.index_db_path,
        )

    elif data_args.train_dataset_type == "uniref90_arrow_lmdb":
        print_rank0("Dataset backend: LMDB")
        train_ds = Uniref90ArrowDatasetForLMDB(
            dataset_path=data_args.train_dataset_path,
            lmdb_path=data_args.lmdb_path,
        )
        val_ds = Uniref90ArrowEvalDatasetForLMDB(
            dataset_path=data_args.val_dataset_path,
            lmdb_path=data_args.lmdb_path,
        )

    else:
        raise ValueError(f"Unknown train_dataset_type: {data_args.train_dataset_type}")

    print_rank0(f"Val dataset size : {len(val_ds)}")

    # ── Collator ──────────────────────────────────────────────────────
    # max_seq_len applies to EACH of seq1 and seq2 individually.
    # Total tokens per sample = 2 × max_seq_len.
    data_collator = PhyloCollator(
        tokenizer=tokenizer,
        max_seq_len=model_args.max_position_embeddings,
    )
    print_rank0(
        f"PhyloCollator: max_seq_len={model_args.max_position_embeddings} per sequence "
        f"(total={2 * model_args.max_position_embeddings})"
    )

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = PhyloTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # ── Callbacks ─────────────────────────────────────────────────────
    trainer.add_callback(PercentIdentityLoggingCallback())

    trainer.add_callback(
        ZeroShotVEPEvaluationCallback(
            tokenizer=tokenizer,
            input_csv=data_args.vep_input_csv,
            trainer=trainer,
            max_len=model_args.max_position_embeddings,
            batch_size=128,
            eval_every_n_steps=training_args.vep_eval_steps,
            training_type="phylo_concat",
        )
    )

    # ── Train ─────────────────────────────────────────────────────────
    print_rank0("Starting training...")
    trainer.train()

    # ── Save final model ──────────────────────────────────────────────
    if rank == 0:
        final_path = f"{training_args.output_dir}/final_model"
        print_rank0(f"Saving final model to {final_path}")
        trainer.save_model(final_path)
        tokenizer.tokenizer.save_pretrained(final_path)
        print_rank0("Done.")


if __name__ == "__main__":
    main()
