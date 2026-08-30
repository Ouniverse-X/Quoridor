# Quoridor 本地自我对弈 AI

本目录实现完全本地的 AlphaZero 式训练闭环：规则模拟、PUCT MCTS、
自我对弈、训练、竞技和模型晋级均只使用本机 CPU/GPU。

## 组成

1. `quoridor_engine.py`：清晰、严格的参考规则裁判。
2. `fast_engine.py`：供 MCTS 使用的位掩码快速引擎。
3. `encoding.py`、`spec.py`：固定的 canonical 状态和 132 动作契约。
4. `model.py`、`checkpoint.py`：策略价值网络与版本化 checkpoint。
5. `mcts.py`、`self_play.py`：PUCT 搜索与本地自我对弈。
6. `sample_store.py`、`replay_buffer.py`：校验过的 NPZ 数据和 Replay。
7. `trainer.py`、`train.py`：MCTS 访问分布训练。
8. `arena.py`、`promotion.py`：成对竞技和原子晋级。

## 安装

```bash
python -m pip install -r requirements-ai.txt
```

## 自动运行多个 generation

项目提供三套配置：

- `configs/train-smoke.json`：CPU 一代端到端验证。
- `configs/train-small.json`：单张 A800 的 5 代试验。
- `configs/train-production.json`：扩大局数和搜索预算的正式配置。

先检查计划，不写入任何训练文件：

```bash
python -m ai.loop \
  --config configs/train-small.json \
  --dry-run
```

启动或继续 5 代训练：

```bash
python -m ai.loop \
  --config configs/train-small.json
```

首次运行时如果 `checkpoints/best.pt` 不存在，总控会使用本地 heuristic
bootstrap 数据训练 generation 0，并冻结为初始 best。之后每代自动执行：

```text
best → MCTS 自我对弈 → Replay → candidate 训练 → Arena → 晋级/拒绝
```

状态保存在 `logs/training/state.json`，每代详情保存在
`logs/training/gNNNN.json`。中断后重复同一命令即可从已提交的 shard 或
candidate checkpoint 继续。也可显式覆盖范围和设备：

```bash
python -m ai.loop \
  --config configs/train-small.json \
  --start-generation 3 \
  --generations 2 \
  --device cuda:3
```

本机若存在 Conda cuDNN 动态库冲突，可在启动前使用：

```bash
export LD_LIBRARY_PATH=/home/beihang/anaconda3/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/cuda-12.1/lib64:/usr/lib/nvidia
```

## 生成第 0 代启动数据

以下命令用于手动执行单个阶段；通常直接使用 `ai.loop` 即可。

```bash
python -m ai.bootstrap \
  --games 100 \
  --strategy heuristic \
  --output data/g0000.npz
```

启动数据只用于训练初始模型；之后的数据必须由本地 MCTS 自我对弈生成。

## 自我对弈

```bash
python -m ai.self_play \
  --checkpoint checkpoints/best.pt \
  --device cuda:1 \
  --autocast \
  --generation 1 \
  --games 256 \
  --simulations 128 \
  --output data/replay
```

每个样本保存 canonical planes、132 维根访问次数、合法动作掩码和终局价值。

## 训练 candidate

```bash
python -m ai.train \
  --data data/replay \
  --device cuda:1 \
  --best-checkpoint checkpoints/best.pt \
  --checkpoint checkpoints/candidate.pt \
  --generation 1 \
  --max-steps 1000 \
  --batch-size 2048
```

训练目标为合法动作掩码下的 MCTS soft policy cross-entropy 与 value MSE。

## 竞技与晋级

```bash
python -m ai.promotion \
  --candidate checkpoints/candidate.pt \
  --best checkpoints/best.pt \
  --device cuda:1 \
  --games 200 \
  --simulations 128 \
  --seed 42
```

默认要求 candidate 得分率至少 55%，且配对 Bootstrap 单侧 95% 置信区间
下界高于 50%。未达标时不会修改 `best.pt`。

## 测试

```bash
pytest -q
python benchmarks/bench_engine.py
```
