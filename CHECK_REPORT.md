# HAMMER 复现 - 代码检查报告

## 文件清单

### 配置文件 (config/)
- ✅ `default.yaml` - 3B 模型配置
- ✅ `default_7b.yaml` - 7B 模型配置

### 核心代码 (src/)
- ✅ `src/hammer/core.py` - HAMMER 核心实现
  - SemanticEmbedder: 语义嵌入
  - DiversityCalculator: 多样性计算
  - HamiltonianPathSolver: 哈密顿路径求解
  - HAMMERScheduler: HAMMER 调度器
  - DifficultyScheduler: 难度基线
  - RandomScheduler: 随机基线

- ✅ `src/rl/grpo.py` - GRPO 算法实现
  - GRPOTrainer: 训练器
  - compute_reward: 奖励计算
  - compute_grpo_advantages: 优势计算

### 训练脚本
- ✅ `train_hammer.py` - 主训练脚本
- ✅ `evaluate.py` - 评估脚本
- ✅ `run_comparison.py` - 对比实验脚本

### 环境准备
- ✅ `setup_autodl.sh` - AutoDL 环境准备

### 文档
- ✅ `README.md` - 项目说明
- ✅ `PLAN.md` - 复现计划
- ✅ `REPORT_TEMPLATE.md` - 报告模板

## 功能检查

### 已实现功能
- [x] HAMMER 核心调度算法
- [x] GRPO 强化学习训练
- [x] 多样性计算（余弦距离）
- [x] 哈密顿路径求解（贪心算法）
- [x] 三种调度策略（HAMMER/难度/随机）
- [x] 模型训练和评估
- [x] 对比实验自动化

### 待验证功能
- [ ] 实际运行测试
- [ ] 显存占用测试
- [ ] 训练稳定性测试
- [ ] 结果复现验证

## 已知限制

1. **哈密顿路径算法**: 使用贪心近似，非最优解，但计算快
2. **难度估计**: 简单使用问题长度，可改进为模型预测
3. **奖励计算**: 简单答案匹配，未处理复杂情况

## 运行前检查清单

- [ ] SSH 连接到 AutoDL 机器
- [ ] 上传代码到机器
- [ ] 运行 `bash setup_autodl.sh`
- [ ] 检查 CUDA 可用性
- [ ] 运行 `python train_hammer.py --config config/default.yaml` 测试
- [ ] 监控显存使用
- [ ] 确认训练正常后，运行完整实验

## 预期问题及解决方案

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| CUDA OOM | batch_size 太大 | 减小 batch_size 和 group_size |
| 训练发散 | 学习率太高 | 降低 learning_rate |
| 效果不佳 | 超参数不合适 | 调整 reorder_frequency 和 path_algorithm |
| 下载失败 | 网络问题 | 使用镜像源或预下载模型 |

## 下一步操作

1. 用户提供 SSH 信息
2. 连接机器并上传代码
3. 运行环境准备脚本
4. 开始训练（先 3B 验证，后 7B 主实验）
5. 运行对比实验
6. 生成复现报告

## 预计时间

- 环境准备: 10-20 分钟
- 3B 模型训练: 2-4 小时
- 7B 模型训练: 4-8 小时
- 对比实验: 6-12 小时（取决于配置）
- 总计: 1-2 天

---

**状态**: 代码准备完毕，等待 SSH 连接开始复现
