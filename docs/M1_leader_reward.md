# M1: POMO + Leader Reward

## Method

在原始 POMO (Kwon et al.) 的基础上，仅添加 Leader Reward 机制，从 checkpoint-3000 继续训练 100 轮到 epoch 3100。

Leader Reward：将所有 POMO rollout 的 advantage 缩小 α 倍，但保留 leader（最优 rollout）的原始 advantage 不缩放，从而突出最优解的梯度信号。

```python
advantage = reward - reward.mean(dim=1, keepdim=True)
leader_val, leader_idx = advantage.max(dim=1, keepdim=True)
advantage = advantage / alpha       # 整体缩小
advantage.scatter_(1, leader_idx, leader_val)  # leader 恢复原值
loss = -(advantage * log_prob).mean()
```

参考: Leader Reward (论文), 其中主训练阶段使用 α=40。

## Training Configuration

**分支**: M1-leader-reward (从 commit 30f104f)

**起点**: checkpoint-3000 (原始 POMO, 3000 epochs)
- Epochs: 3001 → 3100 (继续 100 epochs)
- α (leader_alpha): 40
- POMO size: 100
- Batch size: 64
- Episodes/epoch: 100,000
- Optimizer: Adam (延续 checkpoint 的 optimizer state)
- LR scheduler: MultiStepLR, milestone=[3001], gamma=0.1 (epoch 3001+ 时 lr=1e-5)

**代码修改** (仅两处):
1. `TSP/POMO/TSPTrainer.py`:
   - 添加 `leader_alpha` 参数
   - 在 `_train_one_batch` 中计算 advantage 后添加 3 行 leader reward 逻辑
2. `TSP/POMO/train.py`:
   - 设置 `leader_alpha: 40`
   - 启用 `model_load` 从 checkpoint-3000 加载

**训练命令**:
```bash
cd TSP/POMO
uv run python train.py
```

**训练时间**: ~10 min/epoch × 100 = 约 16-17 小时
**训练结果**: `TSP/POMO/result/20260424_214625_train__tsp_n100__M1_leader_reward_a40/checkpoint-3100.pt`

## Test Configuration

**测试脚本**: `TSP/POMO/test.py`
```bash
cd TSP/POMO
uv run python test.py
```

**测试配置**:
- TSPLIB val set (10 instances)
- POMO size: 100
- Augmentation: 8x (默认)
- 每个实例取 100 个 POMO rollout 的最优解

## Results

### Baseline (原始 POMO, checkpoint-3100)

测试时间: 2026-04-24

| Instance | Size | Optimal | No-Aug Score | No-Aug Gap | Aug Score | Aug Gap |
|----------|------|---------|-------------|------------|-----------|---------|
| pr124 | 124 | 59030 | 59351 | 0.544% | 59246 | 0.366% |
| pr226 | 226 | 80369 | 83731 | 4.183% | 83274 | 3.615% |
| eil101 | 101 | 629 | 630 | 0.159% | 630 | 0.159% |
| kroC100 | 100 | 20749 | 20894 | 0.699% | 20785 | 0.174% |
| kroA100 | 100 | 21282 | 21602 | 1.504% | 21367 | 0.399% |
| kroA200 | 200 | 29368 | 30248 | 2.996% | 29829 | 1.570% |
| ch150 | 150 | 6528 | 6561 | 0.506% | 6558 | 0.460% |
| pr299 | 299 | 48191 | 56190 | 16.599% | 54762 | 13.635% |
| kroB150 | 150 | 26130 | 26974 | 3.230% | 26435 | 1.167% |
| kroE100 | 100 | 22068 | 22289 | 1.001% | 22165 | 0.440% |
| **Avg** | | | | **3.142%** | | **2.198%** |

### M1 (+Leader Reward, checkpoint-3100)

测试时间: 2026-04-26

| Instance | Size | Optimal | No-Aug Score | No-Aug Gap | Aug Score | Aug Gap |
|----------|------|---------|-------------|------------|-----------|---------|
| pr124 | 124 | 59030 | 59730 | 1.186% | 59092 | 0.105% |
| pr226 | 226 | 80369 | 84255 | 4.835% | 83395 | 3.765% |
| eil101 | 101 | 629 | 630 | 0.159% | 630 | 0.159% |
| kroC100 | 100 | 20749 | 20875 | 0.607% | 20763 | 0.067% |
| kroA100 | 100 | 21282 | 21572 | 1.363% | 21356 | 0.348% |
| kroA200 | 200 | 29368 | 30152 | 2.670% | 29982 | 2.091% |
| ch150 | 150 | 6528 | 6558 | 0.460% | 6558 | 0.460% |
| pr299 | 299 | 48191 | 57049 | 18.381% | 53971 | 11.994% |
| kroB150 | 150 | 26130 | 26751 | 2.377% | 26255 | 0.478% |
| kroE100 | 100 | 22068 | 22248 | 0.816% | 22174 | 0.480% |
| **Avg** | | | | **3.285%** | | **1.995%** |

### Comparison

| Metric | Baseline | M1 (+Leader Reward) | Improvement |
|--------|----------|---------------------|-------------|
| Avg Gap (No-Aug) | 3.142% | 3.285% | +0.143% (worse) |
| Avg Gap (Aug 8x) | 2.198% | 1.995% | **-0.203% (better)** |

## Conclusion

- **No-Aug**: Leader Reward 略差 (+0.143%)
- **Aug 8x**: Leader Reward 更好 (**-0.203%**)

Augmentation 下 Leader Reward 有明显提升，符合预期（训练时只用了 augment 数据）。No-Aug 的差异可能源于训练目标与测试评估方式不完全匹配。

训练曲线对比（epochs 3001-3100）：
- Baseline mean score: 7.789897
- M1 mean score: 7.780438
- **训练改进**: 0.009459 (0.121%) ↓

## Files

- 代码修改: `TSP/POMO/TSPTrainer.py`, `TSP/POMO/train.py`
- 训练结果: `TSP/POMO/result/20260424_214625_train__tsp_n100__M1_leader_reward_a40/checkpoint-3100.pt`
- 测试脚本: `TSP/POMO/test.py`
- 测试日志: `TSP/POMO/result_lib/20260426_205322_aug8_test_TSPLIB_POMO/` (M1)
- 测试日志: `TSP/POMO/result_lib/20260426_205339_aug8_test_TSPLIB_POMO/` (Baseline)
