# HAMMER 复现项目

复现论文: **HAMMER: Hamiltonian Curiosity Augmented Large Language Model Reinforcement**

## 快速开始

### 1. 环境准备

```bash
# 在 AutoDL 上运行
bash setup_autodl.sh
source venv/bin/activate
```

### 2. 训练

**3B 模型（快速验证）:**
```bash
python train_hammer.py --config config/default.yaml
```

**7B 模型（主实验）:**
```bash
python train_hammer.py --config config/default_7b.yaml
```

**对比实验（随机排序）:**
```bash
# 修改 config/default.yaml 中的 curriculum_type: "random"
python train_hammer.py --config config/default.yaml --output_dir outputs/random_3b
```

**对比实验（难度排序）:**
```bash
# 修改 config/default.yaml 中的 curriculum_type: "difficulty"
python train_hammer.py --config config/default.yaml --output_dir outputs/difficulty_3b
```

### 3. 评估

```bash
python evaluate.py --model_path outputs/hammer_3b/best_model --dataset gsm8k
```

## 项目结构

```
hammer_reproduce/
├── config/              # 配置文件
│   ├── default.yaml     # 3B 模型配置
│   └── default_7b.yaml  # 7B 模型配置
├── src/
│   ├── hammer/          # HAMMER 核心实现
│   │   └── core.py      # 调度器、嵌入、路径求解
│   └── rl/              # RL 算法
│       └── grpo.py      # GRPO 实现
├── train_hammer.py      # 主训练脚本
├── setup_autodl.sh      # 环境准备脚本
└── README.md            # 本文件
```

## 关键实现

### HAMMER 核心组件

1. **SemanticEmbedder**: 使用 sentence-transformers 计算语义嵌入
2. **DiversityCalculator**: 计算样本间多样性（余弦距离）
3. **HamiltonianPathSolver**: 贪心算法求解近似 TSP
4. **HAMMERScheduler**: 整合上述组件，动态调度样本

### 对比基线

- **RandomScheduler**: 随机打乱样本
- **DifficultyScheduler**: 按问题长度排序（简单到困难）

## 实验计划

| 实验 | 模型 | 调度策略 | 目的 |
|------|------|----------|------|
| 主实验 | 3B/7B | HAMMER | 验证论文结果 |
| 消融1 | 3B | Random | 验证调度策略有效性 |
| 消融2 | 3B | Difficulty | 对比传统课程学习 |
| 消融3 | 3B | HAMMER + greedy | 对比不同路径算法 |

## 预期结果

根据论文，HAMMER 相比基线应有 **3%-4%** 的准确率提升。

## 注意事项

1. **显存**: 7B 模型在 RTX 5090 32GB 上需要调小 batch size
2. **时间**: 完整训练需要数小时到一天
3. **随机性**: RL 训练有随机性，建议多次运行取平均

## 问题排查

**Q: CUDA OOM?**
A: 减小 batch_size 和 group_size

**Q: 训练不稳定?**
A: 降低 learning_rate，增加 warmup_steps

**Q: 效果不明显?**
A: 检查 reorder_frequency 是否合适，尝试不同 path_algorithm
