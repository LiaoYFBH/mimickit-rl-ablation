#!/bin/bash
# 消融实验全流程执行脚本
# 在云端 MimicKit 根目录下执行: bash tools/run_all_experiments.sh
#
# 注意:
# 1. 必须先 source /opt/conda/etc/profile.d/conda.sh && conda activate isaaclab
# 2. 必须在 /root/workplace/MimicKit 目录下运行
# 3. 所有输出存到 /root/gpufree-data/output/（49G 大盘）
# 4. 单卡串行执行，当前脚本实际跑 11 个唯一实验
# 5. 首个实验会有 Isaac Lab shader 编译开销，通常比后续实验慢

set -euo pipefail

OUT_ROOT="/root/gpufree-data/output"
ENGINE="data/engines/isaac_lab_engine.yaml"
NUM_ENVS=4096
MAX_SAMPLES=260000000  # ~2000 iterations, 每个实验约 60-80 分钟
COMMON_ARGS="--visualize false --logger tb --max_samples $MAX_SAMPLES"

mkdir -p "$OUT_ROOT"

extract_last_samples() {
    local log_file=$1

    if [ ! -f "$log_file" ]; then
        echo 0
        return
    fi

    local samples_line
    samples_line=$(grep -E '\|[[:space:]]*Samples[[:space:]]*\|' "$log_file" | tail -1 || true)

    if [ -z "$samples_line" ]; then
        echo 0
        return
    fi

    echo "$samples_line" | awk -F'|' '{gsub(/ /, "", $3); print $3 + 0}'
}

is_experiment_complete() {
    local log_file=$1
    local out_dir=$2
    local samples

    if [ ! -f "$out_dir/model.pt" ]; then
        return 1
    fi

    samples=$(extract_last_samples "$log_file")
    [ "${samples:-0}" -ge "$MAX_SAMPLES" ]
}

archive_partial_output() {
    local path=$1

    if [ -e "$path" ]; then
        local ts
        ts=$(date +%Y%m%d_%H%M%S)
        mv "$path" "${path}_partial_${ts}"
    fi
}

run_experiment() {
    local name=$1
    local env_config=$2
    local agent_config=$3
    local extra_args=${4:-""}

    local out_dir="$OUT_ROOT/$name"
    local log_file="$OUT_ROOT/${name}.log"
    local completed_samples=0

    if is_experiment_complete "$log_file" "$out_dir"; then
        completed_samples=$(extract_last_samples "$log_file")
        echo "===== SKIP: $name already complete (samples=$completed_samples) ====="
        return
    fi

    if [ -d "$out_dir" ] || [ -f "$log_file" ]; then
        echo "===== ARCHIVE: found partial output for $name, moving aside before restart ====="
        archive_partial_output "$out_dir"
        archive_partial_output "$log_file"
    fi

    echo ""
    echo "============================================"
    echo "  START: $name"
    echo "  Time:  $(date)"
    echo "  Env:   $env_config"
    echo "  Agent: $agent_config"
    echo "============================================"

    python -u mimickit/run.py \
        --mode train \
        --num_envs $NUM_ENVS \
        --engine_config $ENGINE \
        --env_config $env_config \
        --agent_config $agent_config \
        $COMMON_ARGS \
        --out_dir "$out_dir" \
        $extra_args \
        2>&1 | tee "$log_file"

    echo "===== DONE: $name at $(date) ====="
    echo ""
}

echo "Starting ablation experiment suite at $(date)"
echo "Output root: $OUT_ROOT"
echo ""

# ============ Baselines ============
run_experiment "B1_deepmimic_baseline" \
    "data/envs/deepmimic_humanoid_env_track.yaml" \
    "data/agents/deepmimic_humanoid_ppo_agent.yaml"

run_experiment "B2_amp_baseline" \
    "data/envs/amp_humanoid_env.yaml" \
    "data/agents/amp_humanoid_agent.yaml"

# ============ A1: DeepMimic Reward Ablation ============
run_experiment "A1_1_no_pose_reward" \
    "data/envs/ablation_deepmimic_no_pose_reward.yaml" \
    "data/agents/deepmimic_humanoid_ppo_agent.yaml"

run_experiment "A1_2_no_vel_reward" \
    "data/envs/ablation_deepmimic_no_vel_reward.yaml" \
    "data/agents/deepmimic_humanoid_ppo_agent.yaml"

run_experiment "A1_3_no_keypos_reward" \
    "data/envs/ablation_deepmimic_no_keypos_reward.yaml" \
    "data/agents/deepmimic_humanoid_ppo_agent.yaml"

run_experiment "A1_4_no_rootpose_reward" \
    "data/envs/ablation_deepmimic_no_rootpose_reward.yaml" \
    "data/agents/deepmimic_humanoid_ppo_agent.yaml"

# ============ A2: AMP Reward Structure ============
# A2-1 与 B2 完全相同，因此不重复训练
run_experiment "A2_2_task05_disc05" \
    "data/envs/amp_humanoid_env.yaml" \
    "data/agents/amp_task_humanoid_agent.yaml"

run_experiment "A2_3_task10_disc00" \
    "data/envs/amp_humanoid_env.yaml" \
    "data/agents/ablation_amp_task10_disc00.yaml"

# ============ A3: Training Tricks ============
run_experiment "A3_1_no_early_term" \
    "data/envs/ablation_amp_no_early_term.yaml" \
    "data/agents/amp_humanoid_agent.yaml"

run_experiment "A3_2_wide_contact" \
    "data/envs/ablation_amp_wide_contact.yaml" \
    "data/agents/amp_humanoid_agent.yaml"

run_experiment "A3_3_no_keybody" \
    "data/envs/ablation_amp_no_keybody.yaml" \
    "data/agents/amp_humanoid_agent.yaml"

echo ""
echo "============================================"
echo "  ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================"

# 绘图
echo "Generating plots..."
python tools/plot_ablation.py --exp_dir "$OUT_ROOT" --out_dir "$OUT_ROOT/plots"
echo "Plots saved to $OUT_ROOT/plots/"
