# Exp4: HNCS Choice Gate for POMO Decoding

## Method

在原始 POMO (Kwon et al.) 的 decoder single-head attention 前添加一个 choice_mlp 门控模块，对 multi-head attention 输出做 element-wise 门控，然后与 single-head key 计算注意力分数。

```python
choice_gate = self.choice_mlp(encoded_last_node)
score = torch.matmul(mh_atten_out * choice_gate, self.single_head_key)
```

choice_mlp 结构：`Linear(128→128) → ELU → Linear(128→128)`，初始化为恒等映射（weight=0, bias=1），使训练初期不影响预训练 backbone。

从 checkpoint-3000 继续训练 100 轮到 epoch 3100。**optimizer 重置**（只训练新增的 choice_mlp 参数，backbone 冻结于加载状态）。

## Training Configuration

**分支**: exp4-hncs-choice

**起点**: checkpoint-3000 (原始 POMO, 3000 epochs)
- Epochs: 3001 → 3100 (继续 100 epochs)
- POMO size: 100
- Batch size: 64
- Episodes/epoch: 100,000
- Optimizer: Adam, lr=1e-4 (全新，不加载 checkpoint 的 optimizer state)
- LR scheduler: MultiStepLR, milestone=[3001], gamma=0.1 (epoch 3001+ 时 lr=1e-5)

**代码修改** (三个文件):
1. `TSP/POMO/TSPModel.py`:
   - `TSP_Decoder.__init__`: 添加 `self.choice_mlp` (两层 Linear+ELU)
   - `TSP_Decoder._calculate_single_head_attention`: `mh_atten_out` 乘以 `choice_gate` 后再计算 score
2. `TSP/POMO/TSPTrainer.py`:
   - `load_model` 改为 `strict=False`，允许新增参数 missing
   - 不加载 optimizer state 和 scheduler state，全新初始化
3. `TSP/POMO/train.py`:
   - 启用 `model_load` 从 checkpoint-3000 加载
   - log 描述改为 `exp4_hncs_choice_3000to3100`

**训练时间**: ~10 min/epoch × 100 = 约 16-17 小时
**训练结果**: `TSP/POMO/result/20260427_000941_train__tsp_n100__exp4_hncs_choice_3000to3100/checkpoint-3100.pt`

## Test Configuration

**测试脚本**: `TSP/POMO/test.py`
```bash
cd TSP/POMO
uv run python test.py --checkpoint_path ./result/20260427_000941_train__tsp_n100__exp4_hncs_choice_3000to3100/checkpoint-3100.pt --augmentation_enable true --aug_factor 8 --output_json ./result_lib/exp4_hncs_choice_ckpt3100.json
```

**测试配置**:
- TSPLIB val set (10 instances)
- POMO size: 100
- Augmentation: 8x (默认)
- 每个实例取 100 个 POMO rollout 的最优解

## Training Curves (Epochs 3001–3100)

| Metric | Baseline (原始 POMO) | M1 (+Leader Reward) | Exp4 (HNCS Choice) |
|--------|---------------------|---------------------|-------------------|
| Avg Score | 7.7899 | **7.7800** | 7.7967 |
| Avg Loss | ~-0.050 | 0.0002 | -0.0502 |
| Score Range | — | 7.7768–7.7910 | 7.7948–7.7988 |

训练 score 在 100 epochs 内无明显下降趋势，处于停滞状态。

## Test Results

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

### Exp4 (HNCS Choice, checkpoint-3100)

测试时间: 2026-04-27

| Instance | Size | Optimal | No-Aug Score | No-Aug Gap | Aug Score | Aug Gap |
|----------|------|---------|-------------|------------|-----------|---------|
| pr124 | 124 | 59030 | 59357 | 0.554% | 59357 | 0.554% |
| pr226 | 226 | 80369 | 83451 | 3.835% | 83312 | 3.662% |
| eil101 | 101 | 629 | 633 | 0.636% | 630 | 0.159% |
| kroC100 | 100 | 20749 | 20983 | 1.128% | 20799 | 0.241% |
| kroA100 | 100 | 21282 | 21647 | 1.715% | 21470 | 0.883% |
| kroA200 | 200 | 29368 | 30270 | 3.071% | 30019 | 2.217% |
| ch150 | 150 | 6528 | 6557 | 0.444% | 6554 | 0.398% |
| pr299 | 299 | 48191 | 55728 | 15.640% | 54321 | 12.720% |
| kroB150 | 150 | 26130 | 26849 | 2.752% | 26582 | 1.730% |
| kroE100 | 100 | 22068 | 22381 | 1.418% | 22190 | 0.553% |
| **Avg** | | | | **3.119%** | | **2.312%** |

### All Experiments Comparison

| Metric | Baseline POMO | M1 (Leader Reward) | M3 (Dist Bias, 推理 only) | Exp4 (HNCS Choice) |
|--------|:---:|:---:|:---:|:---:|
| Avg No-Aug Gap | 3.142% | 3.285% | **1.857%** | 3.119% |
| Avg Aug 8x Gap | 2.198% | 1.995% | **1.129%** | **2.312%** |

逐实例 Aug Gap 对比:

| Instance | Baseline | M1 | M3 | Exp4 | Exp4 Δ vs Baseline |
|----------|:---:|:---:|:---:|:---:|:---:|
| pr124 | 0.366% | 0.105% | 0.601% | 0.554% | +0.188% |
| pr226 | 3.615% | 3.765% | 1.876% | 3.662% | +0.047% |
| eil101 | 0.159% | 0.159% | 0.159% | 0.159% | +0.000% |
| kroC100 | 0.174% | 0.067% | 0.241% | 0.241% | +0.067% |
| kroA100 | 0.399% | 0.348% | 0.460% | 0.883% | +0.484% |
| kroA200 | 1.570% | 2.091% | 1.488% | 2.217% | +0.647% |
| ch150 | 0.460% | 0.460% | 0.460% | 0.398% | -0.062% |
| pr299 | 13.635% | 11.994% | 5.208% | 12.720% | -0.915% |
| kroB150 | 1.167% | 0.478% | 0.440% | 1.730% | +0.563% |
| kroE100 | 0.440% | 0.480% | 0.358% | 0.553% | +0.113% |
| **Avg** | **2.198%** | **1.995%** | **1.129%** | **2.312%** | **+0.114%** |

## Conclusion

**Exp4 整体表现最差**，Aug 8x 平均 gap 2.312%，比 Baseline (2.198%) 差 0.114%。

- **中大规模实例退化严重**：kroA200 (+0.647%)、kroB150 (+0.563%)、kroA100 (+0.484%) 均明显劣于 Baseline
- **仅 pr299** 有改善 (12.720% vs 13.635%，-0.915%)，ch150 微弱改善 (-0.062%)，不足以弥补其他退化
- 训练 score 曲线停滞（100 epochs 无下降趋势），说明 choice_mlp 没有有效学习

**可能原因**:
1. Backbone 冻结 + 新模块从头训练，梯度配合不佳——backbone 的表示是为无门控的 score 计算优化的，新增门控打破了这种匹配
2. 100 epochs 对 choice_mlp 的收敛可能不够，但训练曲线无改善趋势说明不是训练不足的问题
3. 门控位置（乘在 mh_atten_out 上）可能不是最优选择，直接影响了已学好 attention 分布

## Files

- 代码修改: `TSP/POMO/TSPModel.py`, `TSP/POMO/TSPTrainer.py`, `TSP/POMO/train.py`
- 训练结果: `TSP/POMO/result/20260427_000941_train__tsp_n100__exp4_hncs_choice_3000to3100/checkpoint-3100.pt`
- 测试结果 JSON: `TSP/POMO/result_lib/exp4_hncs_choice_ckpt3100.json`
- Branch: `exp4-hncs-choice`
