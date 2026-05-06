"""
消融实验曲线绘制脚本
用法:
    python tools/plot_ablation.py --exp_dir /root/gpufree-data/output --out_dir /root/gpufree-data/output/plots

功能:
    1. 从各实验的 TensorBoard events 文件中提取 Test_Return 和 Test_Episode_Length
    2. 按消融组(A1/A2/A3)分组绘制对比曲线
    3. 生成最终汇总柱状图和 CSV 摘要

说明:
    TensorBoard 的 step 使用的是 Samples，因此图的横轴也是 Samples。
"""

import argparse
import csv
import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TB = True
except ImportError:
    HAS_TB = False
    print("WARNING: tensorboard not installed, falling back to log.txt parsing")


# ===== 实验组定义 =====
EXPERIMENTS = {
    # Baselines
    "B1_deepmimic_baseline": "B1: DeepMimic (baseline)",
    "B2_amp_baseline": "B2: AMP (baseline)",

    # A1: DeepMimic reward ablation
    "A1_1_no_pose_reward": "A1-1: No pose reward",
    "A1_2_no_vel_reward": "A1-2: No velocity reward",
    "A1_3_no_keypos_reward": "A1-3: No key_pos reward",
    "A1_4_no_rootpose_reward": "A1-4: No root_pose reward",

    # A2: AMP reward structure
    "A2_1_pure_disc": "A2-1: Pure disc (=B2)",
    "A2_2_task05_disc05": "A2-2: task=0.5, disc=0.5",
    "A2_3_task10_disc00": "A2-3: Pure task (no disc)",

    # A3: Training tricks
    "A3_1_no_early_term": "A3-1: No early termination",
    "A3_2_wide_contact": "A3-2: Wide contact bodies",
    "A3_3_no_keybody": "A3-3: No key bodies",
}

# 按消融组分组
GROUPS = {
    "A1_reward_ablation": {
        "title": "DeepMimic Reward Ablation",
        "exps": ["B1_deepmimic_baseline", "A1_1_no_pose_reward", "A1_2_no_vel_reward",
                 "A1_3_no_keypos_reward", "A1_4_no_rootpose_reward"],
    },
    "A2_amp_reward": {
        "title": "AMP Reward Structure Ablation",
        "exps": ["B2_amp_baseline", "A2_2_task05_disc05", "A2_3_task10_disc00"],
    },
    "A3_training_tricks": {
        "title": "Training Tricks Ablation",
        "exps": ["B2_amp_baseline", "A3_1_no_early_term", "A3_2_wide_contact", "A3_3_no_keybody"],
    },
    "method_comparison": {
        "title": "DeepMimic vs AMP",
        "exps": ["B1_deepmimic_baseline", "B2_amp_baseline"],
    },
}

METRICS = ["Test_Return", "Test_Episode_Length"]


def find_metric_tag(tags, metric):
    """兼容 TB collection 前缀，例如 0_Main/Test_Return"""
    if metric in tags:
        return metric

    suffix = f"/{metric}"
    matches = [tag for tag in tags if tag.endswith(suffix)]
    if matches:
        # 优先主指标 collection
        matches.sort(key=lambda tag: (not tag.startswith("0_Main/"), tag))
        return matches[0]

    return None


def parse_tb_events(exp_path, metric):
    """从 TensorBoard events 文件提取指定 metric 的 (step, value) 序列"""
    tb_dir = os.path.join(exp_path, "tb")
    if not os.path.isdir(tb_dir):
        # 可能 tb 数据直接在 exp_path 下
        tb_dir = exp_path

    event_files = glob.glob(os.path.join(tb_dir, "events.out.tfevents.*"))
    if not event_files:
        return [], []

    ea = EventAccumulator(tb_dir)
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    tag = find_metric_tag(tags, metric)
    if tag is None:
        return [], []

    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values


def parse_log_txt(exp_path, metric):
    """从 MimicKit 的 stdout log 中提取指定 metric，横轴统一用 Samples"""
    log_files = [
        os.path.join(exp_path, "log.txt"),
        exp_path + ".log",  # nohup 的 stdout log
    ]

    steps = []
    values = []

    for log_file in log_files:
        if not os.path.isfile(log_file):
            continue
        with open(log_file, "r") as f:
            current_step = None
            for line in f:
                line = line.strip()
                if "Samples" in line and "|" in line:
                    try:
                        current_step = int(line.split("|")[-1].strip())
                    except ValueError:
                        pass
                if metric in line and "|" in line:
                    try:
                        val = float(line.split("|")[-1].strip())
                        if current_step is not None:
                            steps.append(current_step)
                            values.append(val)
                    except ValueError:
                        pass
        if steps:
            break

    return steps, values


def load_metric(exp_path, metric):
    """尝试 TB 解析，失败则回退到 log.txt"""
    if HAS_TB:
        steps, values = parse_tb_events(exp_path, metric)
        if steps:
            return np.array(steps), np.array(values)

    steps, values = parse_log_txt(exp_path, metric)
    return np.array(steps), np.array(values)


def plot_group_curves(group_name, group_info, exp_dir, out_dir):
    """为一个消融组绘制对比曲线"""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7 * len(METRICS), 5))
    if len(METRICS) == 1:
        axes = [axes]

    for ax, metric in zip(axes, METRICS):
        has_lines = False
        for exp_id in group_info["exps"]:
            exp_path = os.path.join(exp_dir, exp_id)
            if not os.path.isdir(exp_path):
                continue

            steps, values = load_metric(exp_path, metric)
            if len(steps) == 0:
                continue

            label = EXPERIMENTS.get(exp_id, exp_id)
            linewidth = 2.5 if "baseline" in exp_id else 1.5
            linestyle = "-" if "baseline" in exp_id else "--"
            ax.plot(steps, values, label=label, linewidth=linewidth, linestyle=linestyle)
            has_lines = True

        ax.set_xlabel("Samples")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"{group_info['title']} - {metric.replace('_', ' ')}")
        if has_lines:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No runs found yet", ha="center", va="center", transform=ax.transAxes)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(out_dir, f"{group_name}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def collect_experiment_summary(exp_dir):
    rows = []

    for exp_id in EXPERIMENTS:
        exp_path = os.path.join(exp_dir, exp_id)
        if not os.path.isdir(exp_path):
            continue

        steps_r, values_r = load_metric(exp_path, "Test_Return")
        steps_e, values_e = load_metric(exp_path, "Test_Episode_Length")

        if len(values_r) == 0:
            continue

        row = {
            "exp_id": exp_id,
            "label": EXPERIMENTS.get(exp_id, exp_id),
            "last_samples": int(steps_r[-1]) if len(steps_r) > 0 else -1,
            "final_test_return": float(np.mean(values_r[-5:]) if len(values_r) >= 5 else values_r[-1]),
            "final_episode_length": float(
                np.mean(values_e[-5:]) if len(values_e) >= 5 else (values_e[-1] if len(values_e) > 0 else 0.0)
            ),
        }
        rows.append(row)

    return rows


def plot_final_bar_chart(exp_dir, out_dir):
    """绘制所有实验的最终 Test_Return / Episode_Length 柱状图"""
    rows = collect_experiment_summary(exp_dir)

    if not rows:
        print("No experiment data found for bar chart")
        return

    exp_ids = [row["exp_id"] for row in rows]
    labels = [row["label"] for row in rows]
    final_returns = [row["final_test_return"] for row in rows]
    final_ep_lens = [row["final_episode_length"] for row in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # 颜色: baseline 用蓝色, 消融用橙色
    colors = ["#2196F3" if "baseline" in eid else "#FF9800" for eid in exp_ids]

    x = np.arange(len(labels))
    ax1.barh(x, final_returns, color=colors)
    ax1.set_yticks(x)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlabel("Final Test Return (avg last 5 iters)")
    ax1.set_title("Ablation Summary - Test Return")
    ax1.invert_yaxis()

    ax2.barh(x, final_ep_lens, color=colors)
    ax2.set_yticks(x)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel("Final Episode Length (avg last 5 iters)")
    ax2.set_title("Ablation Summary - Episode Length")
    ax2.invert_yaxis()

    plt.tight_layout()
    save_path = os.path.join(out_dir, "ablation_summary.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def save_summary_csv(exp_dir, out_dir):
    rows = collect_experiment_summary(exp_dir)
    if not rows:
        print("No experiment data found for CSV summary")
        return

    save_path = os.path.join(out_dir, "ablation_summary.csv")
    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["exp_id", "label", "last_samples", "final_test_return", "final_episode_length"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default="/root/gpufree-data/output", help="Root dir containing all experiment outputs")
    parser.add_argument("--out_dir", default="/root/gpufree-data/output/plots", help="Dir to save plots")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Scanning experiments in: {args.exp_dir}")
    print(f"Saving plots to: {args.out_dir}")

    # 各消融组曲线
    for group_name, group_info in GROUPS.items():
        print(f"\nPlotting group: {group_name}")
        plot_group_curves(group_name, group_info, args.exp_dir, args.out_dir)

    # 汇总柱状图
    print("\nPlotting summary bar chart")
    plot_final_bar_chart(args.exp_dir, args.out_dir)
    save_summary_csv(args.exp_dir, args.out_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
