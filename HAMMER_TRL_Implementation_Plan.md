# HAMMER 论文复现计划 - 基于 TRL 成熟方案

## 1. 现状分析

### 1.1 已有实现的问题
- **自定义 GRPO 实现**：原有 `train_hammer.py` 使用自定义的 GRPOTrainer，可能存在以下问题：
  - 数值稳定性未充分验证
  - 缺乏分布式训练支持
  - 缺少与 Transformers 生态的深度集成
  - 训练效率优化不足

### 1.2 为什么选择 TRL
TRL (Transformer Reinforcement Learning) 是 Hugging Face 维护的成熟 RLHF 训练框架：
- ✅ **经过大规模验证**：被众多研究和生产环境使用
- ✅ **持续维护更新**：紧跟最新研究进展（如 GRPO、DPO 等）
- ✅ **深度集成 Transformers**：无缝兼容 PEFT、DeepSpeed、FSDP 等
- ✅ **性能优化**：支持 vLLM 加速、梯度检查点、混合精度等
- ✅ **社区支持**：完善的文档和活跃的社区

---

## 2. TRL GRPOTrainer 架构分析

### 2.1 核心组件

```
TRL GRPOTrainer
├── 模型管理
│   ├── 策略模型 (Policy Model)
│   ├── 参考模型 (Reference Model) - 用于 KL 散度
│   └── PEFT 集成 (LoRA/QLoRA)
├── 数据流
│   ├── 数据格式：{prompt, answer, ...}
│   ├── 组采样 (num_generations)
│   └── 批次处理 (generation_batch_size)
├── 训练循环
│   ├── _prepare_inputs() - 生成 completions
│   ├── _calculate_rewards() - 计算奖励
│   ├── compute_loss() - GRPO 损失计算
│   └── training_step() - 单步训练
└── 奖励函数
    ├── 模型奖励 (PretrainedModel)
    └── 自定义函数 (Callable)
```

### 2.2 关键参数对照

| HAMMER 原配置 | TRL GRPOConfig | 说明 |
|--------------|----------------|------|
| `group_size` | `num_generations` | 每组生成的样本数 |
| `clip_eps` | `clip_epsilon` | PPO 裁剪参数 |
| `kl_coef` | `beta` | KL 散度系数 |
| `max_new_tokens` | `max_completion_length` | 最大生成长度 |
| `learning_rate` | `learning_rate` | 学习率 |
| `temperature` | `temperature` | 采样温度 |

---

## 3. 耦合点分析与改造策略

### 3.1 TRL 与 HAMMER 的耦合点

```
┌─────────────────────────────────────────────────────────────┐
│                      TRL GRPOTrainer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   模型加载    │  │   训练循环    │  │     奖励计算      │  │
│  │  (标准接口)   │  │  (标准实现)   │  │   (可自定义)      │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
│         │                 │                   ↑             │
│         └─────────────────┴───────────────────┘             │
│                           │                                 │
│                    HAMMER 需要介入的点                        │
│                           │                                 │
│  ┌────────────────────────┼────────────────────────┐       │
│  │                        ↓                        │       │
│  │  ┌──────────────┐  ┌──────────────┐  ┌────────┐ │       │
│  │  │ HAMMER调度器  │  │  数据格式转换 │  │ 奖励函数│ │       │
│  │  │(课程学习排序)│  │ (Dataset格式)│  │(答案匹配)│       │
│  │  └──────────────┘  └──────────────┘  └────────┘ │       │
│  └─────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 改造策略

#### 策略 1：数据层改造（必要）
**问题**：TRL 期望的数据格式与 HAMMER 不同
- TRL: `{prompt: str, answer: str, ...}`
- HAMMER: 自定义 `Sample` 类

**方案**：
1. 创建数据转换函数 `prepare_dataset_trl_format()`
2. 在 Dataset 中保留 `answer` 字段供奖励函数使用
3. 可选：集成 HAMMER 调度器进行数据重排序

#### 策略 2：奖励函数（必要）
**问题**：需要自定义答案匹配逻辑

**方案**：
1. 实现符合 TRL 接口的奖励函数
2. 函数签名：`reward_func(prompts, completions, **kwargs) -> List[float]`
3. 从 `kwargs` 中获取 `answer` 字段进行匹配

#### 策略 3：HAMMER 调度器集成（核心创新点）
**问题**：TRL 使用标准随机采样，无法支持课程学习

**方案**：
1. **方案 A**：自定义 Sampler（侵入性较强）
2. **方案 B**：预处理阶段重排序数据集（推荐）
   - 在每个 epoch 开始前，使用 HAMMER 调度器重排序
   - 创建新的 Dataset 实例传入 Trainer
   - 利用 TRL 的 `shuffle_dataset=False` 保持顺序

---

## 4. 实施计划

### Phase 1: 基础迁移（1-2 天）

**目标**：使用 TRL 跑通基础 GRPO 训练

**步骤**：
1. ✅ 安装 TRL 和相关依赖
2. ✅ 创建 `train_hammer_trl.py` 脚本
3. ✅ 实现数据格式转换
4. ✅ 实现奖励函数
5. ⬜ 调试运行，确保基础训练正常

**验证标准**：
- 能正常启动训练
- loss 正常下降
- 奖励值合理变化

### Phase 2: HAMMER 调度器集成（2-3 天）

**目标**：将 HAMMER 课程学习集成到 TRL 流程

**步骤**：
1. ⬜ 实现自定义 Trainer 类继承 `GRPOTrainer`
2. ⬜ 重写 `get_train_dataloader()` 方法，集成调度器
3. ⬜ 实现每个 epoch 重新排序逻辑
4. ⬜ 验证调度器效果（多样性、难度曲线）

**验证标准**：
- 每个 epoch 数据顺序按预期改变
- 训练效果优于随机采样

### Phase 3: 完整复现（2-3 天）

**目标**：复现论文实验结果

**步骤**：
1. ⬜ 配置与论文一致的实验参数
2. ⬜ 在 GSM8K/MATH 数据集上训练
3. ⬜ 与论文指标对比
4. ⬜ 消融实验（对比不同调度策略）

**验证标准**：
- 准确率接近论文报告值
- 消融实验结果符合预期

### Phase 4: 优化与文档（1-2 天）

**目标**：代码优化和文档完善

**步骤**：
1. ⬜ 性能优化（vLLM、DeepSpeed 等）
2. ⬜ 代码重构和注释
3. ⬜ 撰写技术文档
4. ⬜ 创建可复现的脚本和配置

---

## 5. 代码架构设计

### 5.1 文件结构

```
hammer_reproduce/
├── train_hammer_trl.py          # 主训练脚本（基于 TRL）
├── src/
│   ├── hammer/
│   │   ├── core.py              # HAMMER 调度器（保持原有）
│   │   └── trl_integration.py   # TRL 集成模块（新增）
│   └── rl/
│       └── grpo.py              # 保留原实现作为 fallback
├── config/
│   ├── trl_default.yaml         # TRL 版本配置
│   └── trl_gsm8k.yaml           # GSM8K 实验配置
└── scripts/
    ├── run_trl_training.sh      # 训练脚本
    └── evaluate.sh              # 评估脚本
```

### 5.2 核心类设计

```python
# src/hammer/trl_integration.py

class HammerGRPOTrainer(GRPOTrainer):
    """
    继承 TRL GRPOTrainer，集成 HAMMER 调度器
    """
    
    def __init__(self, scheduler=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scheduler = scheduler
        self.current_epoch = 0
    
    def get_train_dataloader(self):
        """重写数据加载，集成 HAMMER 调度"""
        if self.scheduler is not None:
            # 使用调度器重排序数据
            scheduled_dataset = self._apply_scheduler()
            self.train_dataset = scheduled_dataset
        return super().get_train_dataloader()
    
    def _apply_scheduler(self):
        """应用 HAMMER 调度器重排序"""
        # 将 TRL Dataset 转换为 HAMMER Samples
        samples = self._dataset_to_samples(self.train_dataset)
        # 调度排序
        scheduled = self.scheduler.schedule(samples, self.state.global_step)
        # 转回 Dataset
        return self._samples_to_dataset(scheduled)


def create_hammer_reward_func(tokenizer, answer_extractor):
    """
    创建符合 TRL 接口的 HAMMER 奖励函数
    
    Args:
        tokenizer: 用于解码 completion
        answer_extractor: 答案提取器（处理 \boxed{} 等）
    
    Returns:
        reward_func: Callable[[List[str], List[str], ...], List[float]]
    """
    def reward_func(prompts, completions, **kwargs):
        answers = kwargs.get('answer', [])
        rewards = []
        for completion, answer in zip(completions, answers):
            pred = answer_extractor.extract(completion)
            gt = answer_extractor.extract(answer)
            reward = 1.0 if pred == gt else 0.0
            rewards.append(reward)
        return rewards
    return reward_func
```

---

## 6. 风险与应对

| 风险 | 可能性 | 影响 | 应对措施 |
|------|--------|------|----------|
| TRL API 与 HAMMER 不兼容 | 中 | 高 | 深入研究 TRL 源码，必要时提交 PR 或使用 fork |
| 调度器集成后效果不佳 | 中 | 中 | 对比实验，分析原因，调整调度策略 |
| 训练速度不如预期 | 低 | 中 | 启用 vLLM、DeepSpeed 等加速选项 |
| 复现结果与论文有差距 | 中 | 高 | 仔细核对超参数，进行消融实验定位问题 |

---

## 7. 时间线

```
Day 1-2:  Phase 1 - 基础迁移
Day 3-5:  Phase 2 - HAMMER 调度器集成
Day 6-8:  Phase 3 - 完整复现
Day 9-10: Phase 4 - 优化与文档
```

---

## 8. 成功标准

1. **功能完成**
   - ✅ 基于 TRL 的训练脚本正常运行
   - ✅ HAMMER 调度器成功集成
   - ✅ 支持 GSM8K 和 MATH 数据集

2. **性能指标**
   - GSM8K 准确率 ≥ 论文报告值 ± 2%
   - 训练速度 ≥ 原自定义实现的 1.5 倍

3. **代码质量**
   - 代码结构清晰，文档完善
   - 可复现的实验配置
   - 通过代码审查

---

## 9. 附录：TRL 关键源码参考

### 9.1 数据格式要求
```python
# TRL 期望的数据格式
dataset = Dataset.from_dict({
    "prompt": ["问题1...", "问题2...", ...],
    "answer": ["答案1", "答案2", ...],  # 用于奖励函数
})
```

### 9.2 奖励函数接口
```python
def reward_func(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    prompts: 输入提示列表
    completions: 模型生成的完成列表
    **kwargs: 包含数据集中的其他字段（如 answer）
    
    Returns: 每个样本的奖励值列表
    """
    pass
```

### 9.3 关键配置参数
```python
GRPOConfig(
    num_generations=8,          # 每组生成数量（原 group_size）
    max_completion_length=512,  # 最大生成长度
    temperature=0.7,            # 采样温度
    clip_epsilon=0.2,           # PPO 裁剪参数
    beta=0.01,                  # KL 系数（原 kl_coef）
    # ... 其他训练参数
)
```
