#!/bin/bash
#SBATCH --job-name=phylo_bert_665M
#SBATCH --partition=reservation
#SBATCH --reservation=brandeslab_reservation
#SBATCH --gres=gpu:a100:4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=13-00:00:00
#SBATCH --output=/gpfs/data/brandeslab/Project/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/data/brandeslab/Project/slurm_logs/%x_%j.err

set -euo pipefail

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load anaconda3
source /gpfs/share/apps/anaconda3/gpu/2023.09/etc/profile.d/conda.sh
conda activate /gpfs/data/brandeslab/User/as12267/.conda/envs/huggingface_bert

echo "Python      : $(which python)"
echo "Torch       : $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA avail  : $(python -c 'import torch; print(torch.cuda.is_available())')"
nvidia-smi

# ── Distributed setup ─────────────────────────────────────────────────────────
export WORLD_SIZE=$(( SLURM_NNODES * 4 ))          # 1 node × 4 GPUs
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$master_addr" hostname --ip-address)
export MASTER_PORT=$(( 29500 + RANDOM % 1000 ))

echo "WORLD_SIZE  : $WORLD_SIZE"
echo "MASTER_ADDR : $MASTER_ADDR  ($head_node_ip)"
echo "MASTER_PORT : $MASTER_PORT"

# ── Caches ────────────────────────────────────────────────────────────────────
export HF_HOME=/gpfs/data/brandeslab/User/as12267/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export TOKENIZERS_PARALLELISM=false

# ── WandB ─────────────────────────────────────────────────────────────────────
export WANDB_PROJECT=phylo-llm
export WANDB_API_KEY=ae9049d442db2ba3fa77f7928c1dae68353b3762

# ── Project root ──────────────────────────────────────────────────────────────
cd /gpfs/data/brandeslab/Project/HuggingfaceTransformer/

# ── Launch ────────────────────────────────────────────────────────────────────
torchrun \
    --nnodes=1 \
    --nproc-per-node=4 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --rdzv_endpoint="${head_node_ip}:${MASTER_PORT}" \
    --rdzv_backend=c10d \
    python_scripts/train_modernBERT.py \
        --run_name                    phylo_bert_665M \
        --tokenizer_path              ./phylo_char_tokenizer \
        --max_position_embeddings     512 \
        --attn_implementation         flash_attention_2 \
        --train_dataset_type          uniref90_arrow_fasta \
        --train_dataset_path          /gpfs/data/brandeslab/Data/uniref/uniref90_clusters_arrow/train \
        --val_dataset_path            /gpfs/data/brandeslab/Data/uniref/uniref90_clusters_arrow/test \
        --fasta_path                  /gpfs/data/brandeslab/Data/uniref/uniref100.fasta \
        --index_db_path               /gpfs/data/brandeslab/User/as12267/uniref100.idx \
        --vep_input_csv               /gpfs/data/brandeslab/Data/clinvar_AA_zero_shot_input.csv \
        --output_dir                  /gpfs/data/brandeslab/phylo_llm_checkpts \
        --max_steps                   300000 \
        --learning_rate               3e-4 \
        --lr_scheduler_type           cosine \
        --warmup_steps                2000 \
        --weight_decay                0.01 \
        --per_device_train_batch_size 8 \
        --gradient_accumulation_steps 8 \
        --per_device_eval_batch_size  16 \
        --logging_steps               50 \
        --save_steps                  5000 \
        --save_total_limit            5 \
        --eval_strategy               steps \
        --eval_steps                  5000 \
        --vep_eval_steps              5000 \
        --dataloader_num_workers      16 \
        --dataloader_persistent_workers True \
        --dataloader_prefetch_factor  4 \
        --wandb_project               phylo-llm \
        --wandb_entity                sinha-anushka12-na
