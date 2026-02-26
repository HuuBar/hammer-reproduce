# HAMMER 复现计划

## 一、目标
复现论文 HAMMER: Hamiltonian Curiosity Augmented Large Language Model Reinforcement

## 二、硬件配置
- **GPU**: RTX 5090 32GB × 1
- **CPU**: 16核 Xeon Gold 6459C
- **内存**: 90GB
- **存储**: 50GB+ (可扩容)

## 三、模型选择
| 模型 | 显存需求 | 用途 |
|------|----------|------|
| Qwen2.5-3B-Instruct | ~8GB | 快速验证、消融实验 |
| Qwen2.5-7B-Instruct | ~16GB | 主实验、与论文对比 |

## 四、数据集
论文使用的数据集（需要确认）：
1. **GSM8K** - 数学推理
2. **MATH** - 竞赛级数学题
3. 可能还有其他推理基准

## 五、复现步骤

### Phase 1: 环境准备
1. 基础环境: Python 3.10+, PyTorch 2.0+, CUDA 12.0+
2. 安装依赖: transformers, datasets, accelerate, peft
3. 下载模型: Qwen2.5-3B/7B
4. 准备数据集: GSM8K, MATH

### Phase 2: 基础 RL 框架
1. 实现 GRPO 基线
2. 实现 PPO 基线（可选）
3. 实现 reward 计算（答案匹配）

### Phase 3: HAMMER 核心
1. 语义嵌入模块（使用 LLM 隐藏层或 sentence encoder）
2. 多样性指标计算
3. 哈密顿路径求解（贪心/TSP 近似）
4. 样本排序策略

### Phase 4: 训练流程
1. 标准 RL 训练循环
2. 动态样本重排序（每隔 N 步）
3. 日志记录和评估

### Phase 5: 对比实验
1. 随机排序 (Random)
2. 难度排序 (Difficulty-based)
3. HAMMER (多样性排序)

### Phase 6: 消融实验
1. 不同多样性度量
2. 不同路径求解算法
3. 重排序频率

## 六、代码结构
```
hammer_reproduce/
├── config/              # 配置文件
├── src/
│   ├── models/          # 模型加载和推理
│   ├── data/            # 数据集处理
│   ├── rl/              # RL 算法（GRPO/PPO）
│   ├── hammer/          # HAMMER 核心实现
│   │   ├── embedding.py     # 语义嵌入
│   │   ├── diversity.py     # 多样性计算
│   │   ├── hamiltonian.py   # 哈密顿路径
│   │   └── scheduler.py     # 样本调度
│   └── utils/           # 工具函数
├── scripts/             # 训练脚本
├── experiments/         # 实验配置
└── README.md
```

## 七、评估指标
- 准确率 (Accuracy)
- 训练稳定性（loss 曲线）
- 多样性指标（生成结果的多样性）
- 与论文对比：3%-4% 提升

## 八、时间安排
| 阶段 | 预计时间 | 产出 |
|------|----------|------|
| Phase 1-2 | 1-2 天 | 基础框架可运行 |
| Phase 3 | 2-3 天 | HAMMER 核心实现 |
| Phase 4-5 | 2-3 天 | 完整训练流程 |
| Phase 6 | 1-2 天 | 消融实验 |
| 总计 | 6-10 天 | 完整复现 |

## 九、风险点
1. 论文未开源，部分细节需要推测
2. 哈密顿路径求解开销
3. 训练时间较长（需要多组对比实验）

## 十、下一步
等待确认后，开始生成代码。
