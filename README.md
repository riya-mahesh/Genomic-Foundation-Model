# Phylo-BERT: Custom-Mask Concatenated Architecture

## Architecture Overview

Instead of a standard encoder-only MLM or encoder-decoder setup, this project
uses a **single encoder with a custom 4D attention mask** that encodes two
aligned protein sequences concatenated together.

```
Input tokens:  [ seq1_0  seq1_1  ...  seq1_L1 | seq2_0  seq2_1  ...  seq2_L2 ]
                └─────── homolog (context) ──┘   └──── query (predicted) ────┘
```

### Attention Rules

```
              seq1 tokens        seq2 tokens
           [0 ────── L1-1]   [L1 ──── L1+L2-1]

seq1  [      FULL ATTEND   |    ALL BLOCKED    ]
seq2  [      FULL ATTEND   |    CAUSAL TRIL    ]
```

- **seq1** (homolog): attends only to itself — cannot see seq2
- **seq2** (query): attends to ALL of seq1 + seq2 tokens causally (left-to-right)

### Training Objective

Only seq2 tokens are supervised. The model learns:

```
P(seq2_t | seq1_full, seq2_0, ..., seq2_{t-1})
```

i.e. predict each query residue given the full evolutionary context (homolog)
and the left prefix of the query.

### Why This Is Better Than Standard MLM

| Property | MLM | Phylo-concat |
|----------|-----|--------------|
| Evolutionary context | ❌ none | ✅ full homolog |
| seq1 leaks seq2 | N/A | ❌ blocked by mask |
| Prediction signal | random 15% | every seq2 token |
| VEP scoring | needs masking | direct log-odds |

---

## Project Structure

```
phylo_bert/
├── gLM/
│   ├── collator/
│   │   ├── attention_mask.py    — make_single_phylo_mask / make_batch_phylo_mask
│   │   └── phylo_collator.py    — PhyloCollator: concat + mask + labels
│   ├── train_utils/
│   │   └── phylo_trainer.py     — PhyloTrainer: strips metadata, logs pid
│   ├── callbacks/
│   │   ├── variant_effect.py    — ZeroShotVEPEvaluationCallback
│   │   └── percent_identity.py  — PercentIdentityLoggingCallback
│   ├── dataset/
│   │   ├── uniref90_fasta.py    — FASTA-backed dataset
│   │   └── uniref90_lmdb.py     — LMDB-backed dataset
│   ├── models/
│   │   └── protein_bert.py      — 665M ModernBERT config
│   ├── sequences/
│   │   ├── pairwise_align.py    — parasail NW alignment
│   │   └── seq_fetcher.py       — FASTA index fetcher
│   └── tokenizers/
│       └── phylo_tokenizer.py   — PhyloTokenizerLoader
├── python_scripts/
│   └── train_modernBERT.py      — main training script
├── debug_pipeline.py            — run this before SLURM submission
└── train_phylo.sh               — SLURM job script
```

---

## Tokenizer

Uses `phylo_char_tokenizer` which correctly maps:

| Token  | ID |
|--------|----|
| [PAD]  | 0  |
| [UNK]  | 1  |
| [CLS]  | 2  |
| [SEP]  | 3  |
| [MASK] | 4  |
| [GAP]  | 5  |
| -      | 6  |
| A      | 7  |
| ...    | .. |

The old `char_tokenizer` had `[GAP]` mapping to `[UNK]` (id=1) which
silently corrupted phylo training. Always use `phylo_char_tokenizer`.

---

## Zero-Shot VEP Evaluation

For scoring, the query sequence is fed as BOTH seq1 and seq2:

```
seq1 = query_sequence   (provides full context via seq1 attention)
seq2 = query_sequence   (causal prediction target)
```

At variant position `pos`, logits are read from the seq2 offset
(`L_padded + pos`) and log-odds are computed:

```
score = log P(alt | seq) - log P(ref | seq)
```

No masking required — purely autoregressive.

---

## Quick Start

### 1. Verify the pipeline (no GPU needed)
```bash
module load anaconda3
source /gpfs/share/apps/anaconda3/gpu/2023.09/etc/profile.d/conda.sh
conda activate /gpfs/data/brandeslab/User/as12267/.conda/envs/huggingface_bert
cd /gpfs/data/brandeslab/Project/HuggingfaceTransformer/
python debug_pipeline.py
```

### 2. Submit training job
```bash
sbatch train_phylo.sh
```

### 3. Monitor
```bash
tail -f /gpfs/data/brandeslab/Project/slurm_logs/phylo_bert_665M_<jobid>.out
```

---

## Key Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Model size | 665M | num_hidden_layers=20, hidden_size=1440 |
| max_position_embeddings | 512 | per sequence; total input = 1024 |
| Batch per GPU | 8 | × 4 GPUs × 8 grad accum = 256 effective |
| Learning rate | 3e-4 | cosine decay |
| Warmup steps | 2000 | |
| Max steps | 300,000 | ~22 epochs over UniRef90 |
| VEP eval every | 5000 steps | |
| Save every | 5000 steps | keeps last 5 checkpoints |
