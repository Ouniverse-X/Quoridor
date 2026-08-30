# Quoridor

一个 Canvas 网页版 Quoridor 墙棋，以及完全本地运行的 AlphaZero 式
策略价值网络、PUCT MCTS、自我对弈训练和模型晋级管线。

## 网页游戏

直接用浏览器打开 `index.html` 即可运行双人或启发式人机模式。

## 本地 AI 训练

```bash
python -m pip install -r requirements-ai.txt
python -m ai.loop --config configs/train-smoke.json
python -m ai.loop --config configs/train-small.json --dry-run
python -m ai.loop --config configs/train-small.json
```

训练输出默认写入已被 Git 忽略的 `data/`、`checkpoints/` 和 `logs/`。
详细参数和手动阶段命令见 [AI 训练说明](ai/README.md)。

## 测试

```bash
pytest -q
python benchmarks/bench_engine.py
```
