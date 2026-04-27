# SDM-5031-2026-Spring: Deep Reinforcement Learning for TSP

## Project Overview

基于 POMO (Kwon et al.) 求解 TSP 的课程项目。在原始 POMO checkpoint-3000 基础上，设计并实验了不同的改进方法。

- **Baseline**: 原始 POMO, checkpoint-3100, TSPLIB val Aug 8x avg gap 2.198%
- **M1** (Leader Reward, α=40): 缩放 advantage 但保留 leader 原值, Aug gap 1.995%
- **M3** (Distance Bias): 推理时加距离 bias, 无需再训练, Aug gap **1.129%** (最优)
- **Exp4** (HNCS Choice Gate): decoder 加 choice_mlp 门控, 冻结 backbone, Aug gap 2.312% (劣于 baseline)

## Branches

| Branch | Description |
|--------|-------------|
| `master` | Baseline, 原始 POMO 代码 |
| `leader-reward-alpha40` | Leader Reward 机制, Aug gap 1.995% |
| `inference-distance-bias` | 推理时加距离 bias, 无需再训练, Aug gap 1.129% (最优) |
| `frozen-bb-choice-gate` | Decoder 加 choice_mlp 门控, 冻结 backbone, Aug gap 2.312% (劣于 baseline) |

## How to Run

```bash
# Training
cd TSP/POMO && uv run python train.py

# Testing (TSPLIB val set)
cd TSP/POMO && uv run python test.py

# Plot comparison charts
uv run python scripts/plot_comparison.py
```

## Key Files

- `TSP/POMO/TSPModel.py` — 模型定义 (M3, Exp4 的改动在此)
- `TSP/POMO/TSPTrainer.py` — 训练逻辑 (M1 的 leader reward 在此)
- `TSP/POMO/train.py` — 训练入口和配置
- `TSP/POMO/test.py` — TSPLIB 测试脚本
- `docs/M1_leader_reward.md` — Leader Reward 实验记录
- `docs/M3_DAR_distance_bias.md` — Distance Bias 实验记录
- `docs/exp4_hncs_choice.md` — Choice Gate 实验记录
- `docs/fig_*.png` — 对比图表

## Conventions

- 不要在 commit message 中加 Co-Authored-By
- 实验文档写完后 commit 到对应分支
- 用 `uv run` 执行 Python 脚本
