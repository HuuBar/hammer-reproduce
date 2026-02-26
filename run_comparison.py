"""
运行对比实验的脚本
一键运行所有基线对比
"""

import subprocess
import json
from pathlib import Path
from datetime import datetime


def run_experiment(config_path: str, output_dir: str, name: str):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")
    
    cmd = [
        "python", "train_hammer.py",
        "--config", config_path,
        "--output_dir", output_dir
    ]
    
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def run_comparison_experiments():
    """运行所有对比实验"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = f"outputs/comparison_{timestamp}"
    
    experiments = [
        {
            "name": "HAMMER (Diversity)",
            "config": "config/default.yaml",
            "output": f"{base_dir}/hammer_diversity",
            "modification": None
        },
        {
            "name": "Random Baseline",
            "config": "config/default.yaml",
            "output": f"{base_dir}/random",
            "modification": "random"
        },
        {
            "name": "Difficulty Baseline",
            "config": "config/default.yaml",
            "output": f"{base_dir}/difficulty",
            "modification": "difficulty"
        }
    ]
    
    results = {}
    
    for exp in experiments:
        # 修改配置
        if exp["modification"]:
            import yaml
            with open(exp["config"], 'r') as f:
                config = yaml.safe_load(f)
            
            config['hammer']['curriculum_type'] = exp["modification"]
            
            # 保存临时配置
            temp_config = f"config/temp_{exp['modification']}.yaml"
            with open(temp_config, 'w') as f:
                yaml.dump(config, f)
            
            config_path = temp_config
        else:
            config_path = exp["config"]
        
        # 运行实验
        success = run_experiment(config_path, exp["output"], exp["name"])
        
        # 评估
        if success:
            eval_cmd = [
                "python", "evaluate.py",
                "--model_path", f"{exp['output']}/best_model",
                "--dataset", "gsm8k",
                "--max_samples", "100"
            ]
            subprocess.run(eval_cmd)
        
        results[exp["name"]] = {
            "success": success,
            "output_dir": exp["output"]
        }
    
    # 汇总结果
    print(f"\n{'='*60}")
    print("Experiment Summary")
    print(f"{'='*60}\n")
    
    for name, result in results.items():
        status = "✓" if result["success"] else "✗"
        print(f"{status} {name}: {result['output_dir']}")
    
    # 保存汇总
    with open(f"{base_dir}/summary.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAll results saved to: {base_dir}")


if __name__ == "__main__":
    run_comparison_experiments()
