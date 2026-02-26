"""
HAMMER 训练脚本
整合 HAMMER 调度器和 GRPO 训练
"""

import os
import yaml
import torch
import argparse
from pathlib import Path
from typing import Optional
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import wandb
from tqdm import tqdm
import json

from src.hammer.core import (
    SemanticEmbedder,
    DiversityCalculator,
    HamiltonianPathSolver,
    HAMMERScheduler,
    DifficultyScheduler,
    RandomScheduler,
    Sample
)
from src.rl.grpo_optimized import OptimizedGRPOTrainer as GRPOTrainer, compute_reward


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_dataset(dataset_name: str, split: str = "train", max_samples: int = -1):
    """
    准备数据集
    
    Args:
        dataset_name: 数据集名称 (gsm8k, math)
        split: 数据分割
        max_samples: 最大样本数 (-1 表示全部)
    """
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main", split=split)
        # GSM8K 格式: question, answer
        samples = []
        for i, item in enumerate(dataset):
            if max_samples > 0 and i >= max_samples:
                break
            samples.append(Sample(
                id=i,
                question=item['question'],
                answer=item['answer'].split("####")[-1].strip()
            ))
        return samples
    
    elif dataset_name == "math":
        dataset = load_dataset("hendrycks/competition_math", split=split)
        samples = []
        for i, item in enumerate(dataset):
            if max_samples > 0 and i >= max_samples:
                break
            samples.append(Sample(
                id=i,
                question=item['problem'],
                answer=item['solution']
            ))
        return samples
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def evaluate(model, tokenizer, eval_samples, max_new_tokens=512):
    """评估模型"""
    model.eval()
    correct = 0
    total = 0
    
    for sample in tqdm(eval_samples, desc="Evaluating"):
        # 生成回答
        inputs = tokenizer(
            sample.question,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.0,  # 评估时 greedy
                do_sample=False,
            )
        
        generated_text = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        # 计算奖励
        reward = compute_reward(generated_text, sample.answer)
        if reward >= 1.0:  # 完全正确
            correct += 1
        total += 1
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def train_with_hammer(config: dict):
    """
    使用 HAMMER 进行训练
    
    Args:
        config: 配置字典
    """
    # 1. 初始化
    model_name = config['model']['name']
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. 加载模型和 tokenizer
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # 修复词汇表大小不匹配问题 - 调整模型以适应 tokenizer
    if len(tokenizer) != model.config.vocab_size:
        print(f"Warning: Tokenizer vocab size ({len(tokenizer)}) != Model vocab size ({model.config.vocab_size})")
        print("Resizing model embeddings to match tokenizer...")
        model.resize_token_embeddings(len(tokenizer))
        print(f"Model embeddings resized to: {len(tokenizer)}")
    
    # 3. 应用 LoRA (参数高效微调)
    use_lora = config['training'].get('use_lora', True)
    if use_lora:
        print("Applying LoRA for parameter-efficient fine-tuning...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config['training'].get('lora_r', 16),
            lora_alpha=config['training'].get('lora_alpha', 32),
            lora_dropout=config['training'].get('lora_dropout', 0.05),
            target_modules=config['training'].get('lora_target_modules', ['q_proj', 'v_proj', 'k_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']),
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        print("LoRA applied successfully!")
    
    # 4. 准备参考模型（用于 KL 散度）
    print("Loading reference model...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    # 同样调整参考模型的 embeddings
    if len(tokenizer) != ref_model.config.vocab_size:
        ref_model.resize_token_embeddings(len(tokenizer))
    ref_model.eval()
    # 参考模型不需要梯度
    for param in ref_model.parameters():
        param.requires_grad = False
    
    # 5. 准备数据集
    print("Preparing dataset...")
    train_samples = prepare_dataset(
        config['data']['dataset_name'],
        split=config['data']['split'],
        max_samples=config['data'].get('max_samples', -1)
    )
    
    # 加载评估集
    eval_samples = prepare_dataset(
        config['evaluation']['eval_dataset'],
        split=config['evaluation']['eval_split'],
        max_samples=100  # 评估时只取部分
    )
    
    print(f"Train samples: {len(train_samples)}")
    print(f"Eval samples: {len(eval_samples)}")
    
    # 5. 初始化调度器
    scheduler_type = config['hammer']['curriculum_type']
    
    if scheduler_type == "diversity":
        print("Using HAMMER scheduler (diversity-based)")
        embedder = SemanticEmbedder(config['hammer']['embedding_model'])
        diversity_calc = DiversityCalculator(config['hammer']['diversity_metric'])
        path_solver = HamiltonianPathSolver(config['hammer']['path_algorithm'])
        scheduler = HAMMERScheduler(
            embedder=embedder,
            diversity_calc=diversity_calc,
            path_solver=path_solver,
            reorder_frequency=config['hammer']['reorder_frequency']
        )
    elif scheduler_type == "difficulty":
        print("Using difficulty-based scheduler")
        scheduler = DifficultyScheduler(config['hammer']['difficulty_estimator'])
    else:
        print("Using random scheduler")
        scheduler = RandomScheduler()
    
    # 6. 初始化 GRPO 训练器
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        learning_rate=float(config['training']['learning_rate']),
        group_size=int(config['training']['group_size']),
        clip_eps=float(config['training']['clip_eps']),
        kl_coef=float(config['training']['kl_coef']),
        max_new_tokens=int(config['training'].get('max_new_tokens', 512)),
        temperature=float(config['model'].get('temperature', 0.7)),
        gradient_accumulation_steps=int(config['training'].get('gradient_accumulation_steps', 4)),
    )
    trainer.set_reference_model(ref_model)
    
    # 7. 初始化 wandb
    if config['logging'].get('wandb_project'):
        wandb.init(
            project=config['logging']['wandb_project'],
            name=config['logging'].get('wandb_run_name', 'hammer-run'),
            config=config
        )
    
    # 8. 训练循环
    print("Starting training...")
    global_step = 0
    best_accuracy = 0.0
    
    for epoch in range(config['training']['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['training']['num_epochs']}")
        
        # 调度样本
        scheduled_samples = scheduler.schedule(train_samples, global_step)
        
        # 训练
        epoch_metrics = []
        progress_bar = tqdm(scheduled_samples, desc=f"Training")
        
        for sample in progress_bar:
            # 添加模板
            question = config['data']['template'].format(question=sample.question)
            
            # 训练步骤
            metrics = trainer.train_step(
                question=question,
                ground_truth=sample.answer
            )
            
            epoch_metrics.append(metrics)
            global_step += 1
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'reward': f"{metrics['mean_reward']:.4f}"
            })
            
            # 日志记录
            if global_step % config['training']['logging_steps'] == 0:
                avg_metrics = {
                    k: sum(m[k] for m in epoch_metrics[-10:]) / min(len(epoch_metrics), 10)
                    for k in epoch_metrics[0].keys()
                }
                
                if config['logging'].get('wandb_project'):
                    wandb.log({f"train/{k}": v for k, v in avg_metrics.items()}, step=global_step)
        
        # Epoch 结束，强制更新优化器
        trainer.optimizer_step()
        
        # 评估
        if global_step % config['training']['eval_steps'] == 0:
            print(f"\nEvaluating at step {global_step}...")
            accuracy = evaluate(
                model, tokenizer, eval_samples,
                max_new_tokens=config['evaluation']['max_new_tokens']
            )
            print(f"Accuracy: {accuracy:.4f}")
            
            if config['logging'].get('wandb_project'):
                wandb.log({"eval/accuracy": accuracy}, step=global_step)
            
            # 保存最佳模型
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                save_path = output_dir / "best_model"
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
                    print(f"Saved best model to {save_path}")
                
                model.train()
            
            # 保存 checkpoint
            if global_step % config['training']['save_steps'] == 0:
                save_path = output_dir / f"checkpoint-{global_step}"
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
    
    # 9. 最终评估
    print("\nFinal evaluation...")
    final_accuracy = evaluate(
        model, tokenizer, eval_samples,
        max_new_tokens=config['evaluation']['max_new_tokens']
    )
    print(f"Final accuracy: {final_accuracy:.4f}")
    
    # 保存最终模型
    final_path = output_dir / "final_model"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    
    # 保存训练结果
    results = {
        "final_accuracy": final_accuracy,
        "best_accuracy": best_accuracy,
        "total_steps": global_step,
        "config": config
    }
    with open(output_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nTraining complete! Results saved to {output_dir}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 覆盖输出目录
    if args.output_dir:
        config['training']['output_dir'] = args.output_dir
    
    # 训练
    results = train_with_hammer(config)
    
    return results


if __name__ == "__main__":
    main()
