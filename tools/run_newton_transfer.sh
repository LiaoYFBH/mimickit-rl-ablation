#!/bin/bash
# Newton transfer training/evaluation for DeepMimic humanoid.
#
# Typical usage on the remote machine:
#   source /opt/conda/etc/profile.d/conda.sh
#   conda activate mimickit_newton_latest
#   cd /root/gpufree-data/MimicKit
#   bash tools/run_newton_transfer.sh

set -euo pipefail

OUT_ROOT="${OUT_ROOT:-/root/gpufree-data/output}"
ENGINE_CONFIG="${ENGINE_CONFIG:-data/engines/newton_engine.yaml}"
AGENT_CONFIG="${AGENT_CONFIG:-data/agents/deepmimic_humanoid_ppo_agent.yaml}"
BASELINE_MODEL="${BASELINE_MODEL:-$OUT_ROOT/B1_deepmimic_baseline/model.pt}"
NUM_ENVS="${NUM_ENVS:-1024}"
STAGE1_SAMPLES="${STAGE1_SAMPLES:-20000000}"
STAGE2_SAMPLES="${STAGE2_SAMPLES:-20000000}"

run_train() {
    local name=$1
    local env_config=$2
    local model_file=$3
    local max_samples=$4

    local out_dir="$OUT_ROOT/$name"
    local log_file="$OUT_ROOT/${name}.log"

    python -u mimickit/run.py \
        --mode train \
        --num_envs "$NUM_ENVS" \
        --engine_config "$ENGINE_CONFIG" \
        --env_config "$env_config" \
        --agent_config "$AGENT_CONFIG" \
        --model_file "$model_file" \
        --visualize false \
        --logger tb \
        --max_samples "$max_samples" \
        --out_dir "$out_dir" \
        2>&1 | tee "$log_file"
}

run_eval() {
    local name=$1
    local env_config=$2
    local model_file=$3

    local out_dir="$OUT_ROOT/$name"
    local log_file="$OUT_ROOT/${name}.log"

    python -u mimickit/run.py \
        --mode test \
        --num_envs 1 \
        --engine_config "$ENGINE_CONFIG" \
        --env_config "$env_config" \
        --agent_config "$AGENT_CONFIG" \
        --model_file "$model_file" \
        --visualize false \
        --test_episodes 10 \
        --out_dir "$out_dir" \
        2>&1 | tee "$log_file"
}

run_train \
    "B1_newton_ft_stage1" \
    "data/envs/deepmimic_humanoid_env_track_newton_stage1.yaml" \
    "$BASELINE_MODEL" \
    "$STAGE1_SAMPLES"

run_train \
    "B1_newton_ft_stage2" \
    "data/envs/deepmimic_humanoid_env_track_newton_stage2.yaml" \
    "$OUT_ROOT/B1_newton_ft_stage1/model.pt" \
    "$STAGE2_SAMPLES"

run_eval \
    "B1_newton_ft_eval" \
    "data/envs/deepmimic_humanoid_env_track.yaml" \
    "$OUT_ROOT/B1_newton_ft_stage2/model.pt"
