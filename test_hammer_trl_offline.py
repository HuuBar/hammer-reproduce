"""
HAMMER-TRL 集成测试程序（离线版）
无需下载模型，快速验证核心组件
"""

import sys
import re
from pathlib import Path
from datasets import Dataset

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """测试必要的模块是否能正确导入"""
    print("=" * 60)
    print("Test 1: 模块导入测试")
    print("=" * 60)
    
    tests = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("trl", "TRL"),
        ("peft", "PEFT"),
        ("datasets", "Datasets"),
    ]
    
    results = []
    for module, name in tests:
        try:
            __import__(module)
            print(f"✅ {name}: 导入成功")
            results.append(True)
        except ImportError as e:
            print(f"❌ {name}: 导入失败 - {e}")
            results.append(False)
    
    # 测试 TRL 特定组件
    try:
        from trl import GRPOTrainer, GRPOConfig
        print("✅ TRL GRPOTrainer/GRPOConfig: 导入成功")
        results.append(True)
    except ImportError as e:
        print(f"❌ TRL GRPOTrainer: 导入失败 - {e}")
        results.append(False)
    
    # 测试 HAMMER 组件
    try:
        from src.hammer.core import Sample, RandomScheduler
        print("✅ HAMMER Core: 导入成功")
        results.append(True)
    except ImportError as e:
        print(f"❌ HAMMER Core: 导入失败 - {e}")
        results.append(False)
    
    success = all(results)
    print(f"\n结果: {'通过' if success else '失败'} ({sum(results)}/{len(results)})")
    return success


def test_data_format_conversion():
    """测试数据格式转换"""
    print("\n" + "=" * 60)
    print("Test 2: 数据格式转换测试")
    print("=" * 60)
    
    try:
        # 创建模拟的 TRL 格式数据
        trl_data = Dataset.from_dict({
            'prompt': ['问题1', '问题2', '问题3'],
            'answer': ['答案1', '答案2', '答案3'],
            'extra_field': ['extra1', 'extra2', 'extra3']
        })
        
        print(f"✅ TRL Dataset 创建成功: {len(trl_data)} 条")
        print(f"   字段: {list(trl_data.features.keys())}")
        
        # 测试转换为 HAMMER Samples
        from src.hammer.core import Sample
        
        samples = []
        for i, item in enumerate(trl_data):
            samples.append(Sample(
                id=i,
                question=item.get('prompt', ''),
                answer=item.get('answer', '')
            ))
        
        print(f"✅ 转换为 HAMMER Samples 成功: {len(samples)} 条")
        
        # 测试转换回 TRL Dataset
        converted_data = []
        for sample in samples:
            converted_data.append({
                'prompt': sample.question,
                'answer': sample.answer,
            })
        converted_dataset = Dataset.from_list(converted_data)
        
        print(f"✅ 转换回 TRL Dataset 成功: {len(converted_dataset)} 条")
        
        # 验证数据一致性
        assert len(trl_data) == len(converted_dataset), "数据长度不一致"
        assert trl_data['prompt'] == converted_dataset['prompt'], "prompt 数据不一致"
        assert trl_data['answer'] == converted_dataset['answer'], "answer 数据不一致"
        
        print("✅ 数据一致性验证通过")
        print("\n结果: 通过")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n结果: 失败")
        return False


def test_reward_function():
    """测试奖励函数"""
    print("\n" + "=" * 60)
    print("Test 3: 奖励函数测试")
    print("=" * 60)
    
    try:
        # 定义答案提取函数
        def extract_answer(text):
            if not text:
                return ""
            # 尝试提取 \boxed{}
            match = re.search(r'\\boxed\{([^}]+)\}', text)
            if match:
                return match.group(1).strip()
            # 尝试提取 #### (GSM8K 格式)
            match = re.search(r'####\s*(.+)', text)
            if match:
                return match.group(1).strip()
            # 尝试提取最后一行的数字
            text_stripped = text.strip()
            lines = text_stripped.split('\n')
            for line in reversed(lines):
                numbers = re.findall(r'\d+', line)
                if numbers:
                    return numbers[-1].strip()
            # 返回最后一行
            return lines[-1].strip() if lines else text_stripped
        
        # 定义奖励函数（符合 TRL 接口）
        def reward_func(prompts, completions, **kwargs):
            answers = kwargs.get('answer', [])
            rewards = []
            for completion, answer in zip(completions, answers):
                pred = extract_answer(completion)
                gt = extract_answer(answer)
                
                if pred == gt:
                    reward = 1.0
                elif pred and gt and (pred in gt or gt in pred):
                    reward = 0.5
                else:
                    reward = 0.0
                rewards.append(reward)
            return rewards
        
        # 测试用例
        test_cases = [
            {
                'prompts': ['问题1', '问题2'],
                'completions': ['答案是 \\boxed{42}', '最终答案是 100'],
                'answer': ['42', '100'],
                'expected': [1.0, 1.0]
            },
            {
                'prompts': ['问题3'],
                'completions': ['答案是 \\boxed{50}'],
                'answer': ['100'],
                'expected': [0.0]  # 不匹配
            },
            {
                'prompts': ['问题4'],
                'completions': ['答案是 12345'],
                'answer': ['#### 12345'],
                'expected': [1.0]  # 应该匹配
            }
        ]
        
        all_passed = True
        for i, test in enumerate(test_cases):
            rewards = reward_func(test['prompts'], test['completions'], answer=test['answer'])
            passed = rewards == test['expected']
            status = "✅" if passed else "❌"
            print(f"{status} 测试用例 {i+1}: {rewards} (期望: {test['expected']})")
            if not passed:
                all_passed = False
        
        print(f"\n结果: {'通过' if all_passed else '失败'}")
        return all_passed
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n结果: 失败")
        return False


def test_scheduler_integration():
    """测试 HAMMER 调度器"""
    print("\n" + "=" * 60)
    print("Test 4: HAMMER 调度器测试")
    print("=" * 60)
    
    try:
        from src.hammer.core import Sample, RandomScheduler
        
        # 创建测试样本
        samples = [
            Sample(id=i, question=f"问题{i}", answer=f"答案{i}")
            for i in range(10)
        ]
        
        print(f"✅ 创建 {len(samples)} 个测试样本")
        
        # 测试随机调度器
        scheduler = RandomScheduler()
        scheduled = scheduler.schedule(samples, step=0)
        
        print(f"✅ 调度器运行成功")
        print(f"   原始顺序: {[s.id for s in samples]}")
        print(f"   调度后: {[s.id for s in scheduled]}")
        
        # 验证样本数量一致
        assert len(scheduled) == len(samples), "调度后样本数量不一致"
        
        print("✅ 样本数量验证通过")
        print("\n结果: 通过")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n结果: 失败")
        return False


def test_trl_config():
    """测试 TRL GRPOConfig"""
    print("\n" + "=" * 60)
    print("Test 5: TRL GRPOConfig 配置测试")
    print("=" * 60)
    
    try:
        from trl import GRPOConfig
        
        # 创建配置
        config = GRPOConfig(
            output_dir="./test_output",
            num_generations=4,
            max_completion_length=128,
            temperature=0.7,
        )
        
        print("✅ GRPOConfig 创建成功")
        print(f"   num_generations: {config.num_generations}")
        print(f"   max_completion_length: {config.max_completion_length}")
        print(f"   temperature: {config.temperature}")
        
        print("\n结果: 通过")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n结果: 失败")
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("HAMMER-TRL 集成测试套件（离线版）")
    print("=" * 60)
    print()
    
    tests = [
        ("模块导入测试", test_imports),
        ("数据格式转换测试", test_data_format_conversion),
        ("奖励函数测试", test_reward_function),
        ("HAMMER 调度器测试", test_scheduler_integration),
        ("TRL Config 配置测试", test_trl_config),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name} 发生异常: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # 打印总结报告
    print("\n" + "=" * 60)
    print("测试总结报告")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{status}: {name}")
    
    print("-" * 60)
    print(f"总计: {passed}/{total} 通过 ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 所有测试通过！可以开始正式训练。")
        print("\n下一步:")
        print("1. 确认训练配置 (fast.yaml)")
        print("2. 运行 train_hammer_trl.py 开始训练")
    else:
        print(f"\n⚠️ 有 {total - passed} 个测试失败，请修复后再开始训练。")
    
    # 写入结果文件
    with open("test_report.txt", "w") as f:
        f.write("HAMMER-TRL 集成测试报告\n")
        f.write("=" * 60 + "\n\n")
        for name, result in results:
            f.write(f"{'[PASS]' if result else '[FAIL]'} {name}\n")
        f.write("\n" + "-" * 60 + "\n")
        f.write(f"总计: {passed}/{total} 通过 ({passed/total*100:.1f}%)\n")
        f.write(f"\n结果: {'通过' if passed == total else '失败'}\n")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
