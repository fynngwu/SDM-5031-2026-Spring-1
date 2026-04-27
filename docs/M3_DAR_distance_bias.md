# M3: Distance-Aware Bias for POMO Decoding

## Method

本实验不重新训练模型，只在推理时对 decoder 的 single-head attention score 加入距离 bias，用来验证 DAR 中 distance-aware reshaping 的效果。

原始 POMO decoder 在最后一步先得到 attention score：

```python
score_scaled = score / sqrt_embedding_dim
score_clipped = logit_clipping * torch.tanh(score_scaled)
score_masked = score_clipped + ninf_mask
probs = F.softmax(score_masked, dim=2)
```

M3 修改为先构造距离 bias：

```python
b_ij = -log(d_ij), if j is in topK nearest nodes of i
b_ij = -d_ij, otherwise
```

然后在 softmax 之前加入：

```python
score_scaled = score / sqrt_embedding_dim + dist_bias
```

这样比在 `probs = softmax(...)` 之后再乘 `exp(b)` 更接近论文 Eq.(7)-(9)，因为 bias 作用在 score/logit 阶段，而不是概率后处理阶段。

## Code Change

**分支**: `exp3-dar-distance-bias`

**文件**: `TSP/POMO/TSPModel.py`

最小改动如下：

1. `TSPModel.pre_forward` 中缓存 pairwise distance：
   - `self.dist = torch.cdist(reset_state.problems, reset_state.problems, p=2).clamp_min(1e-6)`
2. `TSPModel.forward` 中根据 `state.current_node` 取当前节点到所有节点的距离，构造 topK mask 和 `dist_bias`。
3. `TSP_Decoder.forward` 增加可选参数 `dist_bias=None`，并在 score scaling 后、tanh clipping 前加上 bias。

当前实验固定：

- `K = 20`
- topK 最近节点: `-log(distance)`
- 其他节点: `-distance`
- 不改模型参数，不改 checkpoint，不做再训练

## Evaluation Setup

### Dataset

TSPLIB validation set，共 10 个实例：

`pr124`, `pr226`, `eil101`, `kroC100`, `kroA100`, `kroA200`, `ch150`, `pr299`, `kroB150`, `kroE100`

### Baseline

Baseline 使用 `docs/M1_leader_reward.md` 中记录的 **原始 POMO checkpoint-3100** 测试结果。

Checkpoint:

```text
TSP/POMO/result/saved_tsp100_model2_longTrain/checkpoint-3100.pt
```

Baseline 测试配置：

- POMO size: 100
- Augmentation: 8x
- TSPLIB val set
- 结果来源: `docs/M1_leader_reward.md`, Baseline section

### M3 Bias Test

使用同一个原始 POMO checkpoint-3100，只增加推理阶段 distance bias。

命令：

```bash
uv run python TSP/POMO/test.py --use_cuda false --epoch 3100 --output_json ./result_lib/exp3_dar_bias_ckpt3100.json
```

输出文件：

```text
TSP/POMO/result_lib/exp3_dar_bias_ckpt3100.json
```

测试时间：2026-04-26

## Results

### Instance-level Comparison

| Instance | Size | Optimal | Baseline No-Aug | M3 No-Aug | Δ No-Aug Gap | Baseline Aug | M3 Aug | Δ Aug Gap |
|----------|------|---------|-----------------|-----------|--------------|--------------|--------|-----------|
| pr124 | 124 | 59030 | 59351 (0.544%) | 59385 (0.601%) | +0.057% | 59246 (0.366%) | 59385 (0.601%) | +0.235% |
| pr226 | 226 | 80369 | 83731 (4.183%) | 83086 (3.381%) | -0.802% | 83274 (3.615%) | 81877 (1.876%) | -1.739% |
| eil101 | 101 | 629 | 630 (0.159%) | 630 (0.159%) | +0.000% | 630 (0.159%) | 630 (0.159%) | +0.000% |
| kroC100 | 100 | 20749 | 20894 (0.699%) | 20873 (0.598%) | -0.101% | 20785 (0.174%) | 20799 (0.241%) | +0.067% |
| kroA100 | 100 | 21282 | 21602 (1.504%) | 21686 (1.898%) | +0.394% | 21367 (0.399%) | 21380 (0.460%) | +0.061% |
| kroA200 | 200 | 29368 | 30248 (2.996%) | 30076 (2.411%) | -0.585% | 29829 (1.570%) | 29805 (1.488%) | -0.082% |
| ch150 | 150 | 6528 | 6561 (0.506%) | 6565 (0.567%) | +0.061% | 6558 (0.460%) | 6558 (0.460%) | +0.000% |
| pr299 | 299 | 48191 | 56190 (16.599%) | 50701 (5.208%) | -11.391% | 54762 (13.635%) | 50701 (5.208%) | -8.427% |
| kroB150 | 150 | 26130 | 26974 (3.230%) | 26842 (2.725%) | -0.505% | 26435 (1.167%) | 26245 (0.440%) | -0.727% |
| kroE100 | 100 | 22068 | 22289 (1.001%) | 22293 (1.020%) | +0.019% | 22165 (0.440%) | 22147 (0.358%) | -0.082% |

### Summary

| Metric | Original POMO checkpoint-3100 | M3 + Distance Bias | Change |
|--------|-------------------------------|--------------------|--------|
| Avg Gap (No-Aug) | 3.142% | 1.857% | **-1.285% better** |
| Avg Gap (Aug 8x) | 2.198% | 1.129% | **-1.069% better** |

## Observations

1. **M3 明显改善大规模实例**：`pr299` 的 Aug Gap 从 13.635% 降到 5.208%，是整体平均提升的主要来源。
2. **中大规模实例整体更受益**：`pr226`, `kroA200`, `kroB150`, `kroE100` 的 Aug Gap 均下降。
3. **小规模 100-node 实例提升不稳定**：`kroC100`, `kroA100` 的 Aug Gap 略差，说明固定 `K=20` 对不同规模可能不是最优。
4. **不需要再训练即可生效**：该实验只改 inference decoding，不改变 checkpoint 权重。

## Conclusion

在原始 POMO checkpoint-3100 上加入 DAR-style distance bias 后，TSPLIB validation 的平均结果明显更好：

- No-Aug 平均 gap 从 3.142% 降到 1.857%
- Aug 8x 平均 gap 从 2.198% 降到 1.129%

该结果说明，简单的距离先验可以在不重新训练模型的情况下改善推理阶段的节点选择，尤其对 `pr299` 这类更大规模实例改善明显。不过小规模实例上存在轻微退化，后续可以继续测试不同 `K` 值或按 problem size 自适应设置 `K`。

## Files

- Code: `TSP/POMO/TSPModel.py`
- Baseline reference: `docs/M1_leader_reward.md`
- Bias result JSON: `TSP/POMO/result_lib/exp3_dar_bias_ckpt3100.json`
- Branch: `exp3-dar-distance-bias`
