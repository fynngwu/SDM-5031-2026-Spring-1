"""Plot training curves and test gap comparison across experiments."""

import re
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/home/wufy/homework/deeplearning/SDM-5031-2026-Spring/TSP/POMO"
OUT = "/home/wufy/homework/deeplearning/SDM-5031-2026-Spring/docs"

# ---------------------------------------------------------------------------
# 1. Parse training logs
# ---------------------------------------------------------------------------
def parse_log(path):
    epochs, scores, losses = [], [], []
    with open(path) as f:
        for line in f:
            m = re.search(r"Epoch (\d+): Train \(100%\)\s+Score: ([\d.]+),\s+Loss: ([-\d.]+)", line)
            if m:
                epochs.append(int(m.group(1)))
                scores.append(float(m.group(2)))
                losses.append(float(m.group(3)))
    return epochs, scores, losses

logs = {
    "M1 (Leader Reward)": f"{BASE}/result/20260424_214625_train__tsp_n100__M1_leader_reward_a40/log.txt",
    "Exp4 (HNCS Choice)": f"{BASE}/result/20260427_000941_train__tsp_n100__exp4_hncs_choice_3000to3100/log.txt",
}

data = {}
for name, path in logs.items():
    epochs, scores, losses = parse_log(path)
    data[name] = {"epochs": epochs, "scores": scores, "losses": losses}

# Baseline: only mean score from docs (no per-epoch log available)
baseline_mean_score = 7.789897

# ---------------------------------------------------------------------------
# 2. Test gap data (from docs)
# ---------------------------------------------------------------------------
instances = ["pr124", "pr226", "eil101", "kroC100", "kroA100",
             "kroA200", "ch150", "pr299", "kroB150", "kroE100"]
instance_sizes = [124, 226, 101, 100, 100, 200, 150, 299, 150, 100]

aug_gap = {
    "Baseline":  [0.366, 3.615, 0.159, 0.174, 0.399, 1.570, 0.460, 13.635, 1.167, 0.440],
    "M1 (Leader Reward)": [0.105, 3.765, 0.159, 0.067, 0.348, 2.091, 0.460, 11.994, 0.478, 0.480],
    "M3 (Dist Bias)":     [0.601, 1.876, 0.159, 0.241, 0.460, 1.488, 0.460, 5.208, 0.440, 0.358],
    "Exp4 (HNCS Choice)": [0.554, 3.662, 0.159, 0.241, 0.883, 2.217, 0.398, 12.720, 1.730, 0.553],
}

no_aug_gap = {
    "Baseline":  [0.544, 4.183, 0.159, 0.699, 1.504, 2.996, 0.506, 16.599, 3.230, 1.001],
    "M1 (Leader Reward)": [1.186, 4.835, 0.159, 0.607, 1.363, 2.670, 0.460, 18.381, 2.377, 0.816],
    "M3 (Dist Bias)":     [0.601, 3.381, 0.159, 0.598, 1.898, 2.411, 0.567, 5.208, 2.725, 1.020],
    "Exp4 (HNCS Choice)": [0.554, 3.835, 0.636, 1.128, 1.715, 3.071, 0.444, 15.640, 2.752, 1.418],
}

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})

colors = {
    "M1 (Leader Reward)": "#2196F3",
    "Exp4 (HNCS Choice)": "#F44336",
    "Baseline": "#9E9E9E",
    "M3 (Dist Bias)": "#4CAF50",
}

# ---------------------------------------------------------------------------
# Figure 1: Training Score Curves
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Score
for name in ["M1 (Leader Reward)", "Exp4 (HNCS Choice)"]:
    d = data[name]
    ax1.plot(d["epochs"], d["scores"], label=name, color=colors[name], linewidth=1.2)
ax1.axhline(baseline_mean_score, color=colors["Baseline"], linestyle="--", linewidth=1.2,
            label=f"Baseline mean ({baseline_mean_score})")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train Score")
ax1.set_title("Training Score (Epochs 3001–3100)")
ax1.legend(loc="upper right")
ax1.set_xlim(3001, 3100)

# Loss
for name in ["M1 (Leader Reward)", "Exp4 (HNCS Choice)"]:
    d = data[name]
    ax2.plot(d["epochs"], d["losses"], label=name, color=colors[name], linewidth=1.2)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Train Loss")
ax2.set_title("Training Loss (Epochs 3001–3100)")
ax2.legend(loc="upper right")
ax2.set_xlim(3001, 3100)

fig.tight_layout()
fig.savefig(f"{OUT}/fig_training_curves.png", dpi=150)
print("Saved fig_training_curves.png")

# ---------------------------------------------------------------------------
# Figure 2: Aug 8x Gap per Instance (grouped bar)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

x = np.arange(len(instances))
width = 0.2
offsets = [-1.5, -0.5, 0.5, 1.5]

for i, name in enumerate(["Baseline", "M1 (Leader Reward)", "M3 (Dist Bias)", "Exp4 (HNCS Choice)"]):
    vals = aug_gap[name]
    bars = ax.bar(x + offsets[i] * width, vals, width, label=name, color=colors[name], edgecolor="white")

ax.set_xlabel("Instance (size)")
ax.set_ylabel("Aug 8x Gap (%)")
ax.set_title("Aug 8x Gap Comparison per TSPLIB Instance")
labels = [f"{inst}\n({sz})" for inst, sz in zip(instances, instance_sizes)]
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.legend(loc="upper left")
ax.set_ylim(0, 16)

fig.tight_layout()
fig.savefig(f"{OUT}/fig_aug_gap_per_instance.png", dpi=150)
print("Saved fig_aug_gap_per_instance.png")

# ---------------------------------------------------------------------------
# Figure 3: Average Gap Summary (bar)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))

names = ["Baseline", "M1\n(Leader Reward)", "M3\n(Dist Bias)", "Exp4\n(HNCS Choice)"]
short = ["Baseline", "M1 (Leader Reward)", "M3 (Dist Bias)", "Exp4 (HNCS Choice)"]
avg_aug = [np.mean(aug_gap[n]) for n in short]
avg_no_aug = [np.mean(no_aug_gap[n]) for n in short]
bar_colors = [colors[n] for n in short]

x = np.arange(len(names))
w = 0.35
b1 = ax.bar(x - w/2, avg_no_aug, w, label="No-Aug", color="#B0BEC5", edgecolor="white")
b2 = ax.bar(x + w/2, avg_aug, w, label="Aug 8x", color=bar_colors, edgecolor="white")

for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=9)
for bar in b2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=9)

ax.set_ylabel("Average Gap (%)")
ax.set_title("Average Gap Summary (TSPLIB Val Set)")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.legend()
ax.set_ylim(0, max(max(avg_no_aug), max(avg_aug)) + 0.8)

fig.tight_layout()
fig.savefig(f"{OUT}/fig_avg_gap_summary.png", dpi=150)
print("Saved fig_avg_gap_summary.png")

# ---------------------------------------------------------------------------
# Figure 4: Radar / table summary
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis("off")

table_data = []
headers = ["Instance", "Size", "Baseline", "M1", "M3", "Exp4"]
for i, inst in enumerate(instances):
    table_data.append([
        inst, str(instance_sizes[i]),
        f"{aug_gap['Baseline'][i]:.3f}",
        f"{aug_gap['M1 (Leader Reward)'][i]:.3f}",
        f"{aug_gap['M3 (Dist Bias)'][i]:.3f}",
        f"{aug_gap['Exp4 (HNCS Choice)'][i]:.3f}",
    ])
table_data.append(["Avg", "", f"{np.mean(aug_gap['Baseline']):.3f}",
                    f"{np.mean(aug_gap['M1 (Leader Reward)']):.3f}",
                    f"{np.mean(aug_gap['M3 (Dist Bias)']):.3f}",
                    f"{np.mean(aug_gap['Exp4 (HNCS Choice)']):.3f}"])

table = ax.table(cellText=table_data, colLabels=headers, loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.0, 1.5)

# Color the Avg row
for j in range(len(headers)):
    table[(len(table_data), j)].set_facecolor("#E3F2FD")

ax.set_title("Aug 8x Gap (%) — All Experiments", pad=20, fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_gap_table.png", dpi=150)
print("Saved fig_gap_table.png")

print("\nAll figures saved to docs/")
