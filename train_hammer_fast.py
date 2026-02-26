"""
基于 TRL 最佳实践的 HAMMER 训练脚本
使用成熟的 GRPO 实现 + vLLM 加速
"""

import os
import yaml
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
from typing import List, Dict, Optional
import numpy as np
from tqdm import tqdm

# 尝试导入 vLLM 加速生成
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
    print("vLLM available - using accelerated generation")
except ImportError:
    VLLM_AVAILABLE = False
    print("vLLM not available - using standard generation")


class SimpleGRPOTrainer:
    """
    简化版 GRPO 训练器，基于 TRL 设计思路
    核心优化：
    1. 使用 vLLM 加速生成（如果可用）
    2. Batch 化所有操作
    3. 使用梯度检查点减少显存
    """
    
    def __init__(
        self,
        model,
        ref_model,
        tokenizer,
        learning_rate: float = 1e-6,
        group_size: int = 4,
        kl_coef: float = 0.01,
        max_new_tokens: int = 256,  # 减小生成长度
        temperature: float = 0.7,
        use_vllm: bool = False,
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
        )
        
        self.group_size = group_size
        self.kl_coef = kl_coef
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        # 启用梯度检查点节省显存
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled")
        
        # 初始化 vLLM（如果可用且启用）
        self.vllm_model = None
        if use_vllm and VLLM_AVAILABLE:
            try:
                self.vllm_model = LLM(
                    model=model.config._name_or_path,
                    tensor_parallel_size=1,
                    gpu_memory_utilization=0.4,  # 限制 vLLM 显存使用
                )
                print("vLLM initialized successfully")
            except Exception as e:
                print(f"vLLM initialization failed: {e}")
                self.vllm_model = None
    
    def generate_with_vllm(self, prompts: List[str]) -> List[List[str]]:
        """使用 vLLM 批量生成"""
        if self.vllm_model is None:
            return None
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            n=self.group_size,  # 每个 prompt 生成 n 个回答
        )
        
        outputs = self.vllm_model.generate(prompts, sampling_params)
        
        results = []
        for output in outputs:
            texts = [o.text for o in output.outputs]
            results.append(texts)
        
        return results
    
    @torch.no_grad()
    def generate_group(self, prompts: List[str]) -> List[List[str]]:
        """批量生成回答"""
        # 尝试使用 vLLM
        if self.vllm_model is not None:
            results = self.generate_with_vllm(prompts)
            if results is not None:
                return results
        
        # 回退到标准生成
        all_texts = []
        for prompt in prompts:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.model.device)
            
            texts = []
            for _ in range(self.group_size):
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                text = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                texts.append(text)
            
            all_texts.append(texts)
        
        return all_texts
    
    def compute_rewards(self, generated_texts: List[List[str]], answers: List[str]) -> List[List[float]]:
        """批量计算奖励"""
        import re
        
        all_rewards = []
        for texts, answer in zip(generated_texts, answers):
            rewards = []
            for text in texts:
                match = re.search(r'\\boxed\{([^}]+)\}', text)
                if match:
                    pred = match.group(1).strip().replace(' ', '').replace(',', '')
                else:
                    pred = text.strip().split('\n')[-1].strip().replace(' ', '').replace(',', '')
                
                gt = answer.replace(' ', '').replace(',', '')
                
                if pred == gt:
                    rewards.append(1.0)
                elif pred in gt or gt in pred:
                    rewards.append(0.5)
                else:
                    rewards.append(0.0)
            
            all_rewards.append(rewards)
        
        return all_rewards
    
    def compute_advantages(self, rewards: List[List[float]]) -> List[List[float]]:
        """计算优势值"""
        all_advantages = []
        for reward_list in rewards:
            rewards_array = np.array(reward_list)
            mean = rewards_array.mean()
            std = rewards_array.std()
            
            if std < 1e-8:
                advantages = [0.0] * len(reward_list)
            else:
                advantages = ((rewards_array - mean) / (std + 1e-8)).tolist()
            
            all_advantages.append(advantages)
        
        return all_advantages
    
    def train_step(self, prompts: List[str], answers: List[str]) -> Dict[str, float]:
        """批量训练步骤"""
        self.model.train()
        
        # 1. 批量生成
        generated_groups = self.generate_group(prompts)
        
        # 2. 批量计算奖励
        rewards = self.compute_rewards(generated_groups, answers)
        
        # 3. 批量计算优势
        advantages = self.compute_advantages(rewards)
        
        # 4. 准备训练数据（批量）
        all_full_texts = []
        all_advantages = []
        
        for prompt, texts, advs in zip(prompts, generated_groups, advantages):
            for text, adv in zip(texts, advs):
                all_full_texts.append(prompt + text)
                all_advantages.append(adv)
        
        # 5. 批量编码
        tokens = self.tokenizer(
            all_full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.model.device)
        
        # 6. 构建标签（mask 掉 prompt 部分）
        labels = tokens['input_ids'].clone()
        prompt_tokens = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        
        # 对每个样本 mask 掉 prompt
        group_idx = 0
        for i, prompt_len in enumerate(prompt_tokens['input_ids'].shape[1] for _ in prompts):
            for _ in range(self.group_size):
                actual_len = min(prompt_len, labels.shape[1])
                labels[group_idx, :actual_len] = -100
                group_idx += 1
        
        # 7. 计算 log probs（批量）
        outputs = self.model(
            input_ids=tokens['input_ids'],
            attention_mask=tokens['attention_mask'],
            labels=labels,
        )
        
        logits = outputs.logits
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        
        # 计算每个 token 的 log prob
        target_labels = labels[:, 1:].clone()
        target_labels = torch.where(
            target_labels == -100,
            torch.tensor(0, device=target_labels.device),
            target_labels
        )
        
        log_probs = log_probs[:, :-1, :].gather(
            dim=-1,
            index=target_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        mask = (labels[:, 1:] != -100).float()
        log_probs = log_probs * mask
        
        # 每个样本的平均 log prob
        sample_log_probs = log_probs.sum(dim=-1) / (mask.sum(dim=-1) + 1e-8)
        
        # 8. 计算损失
        advantages_tensor = torch.tensor(all_advantages, device=self.model.device, dtype=torch.float32)
        
        # GRPO 损失: -advantage * log_prob
        loss = -(advantages_tensor * sample_log_probs).mean()
        
        # 9. 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return {
            'loss': loss.item(),
            'mean_reward': np.mean([r for group in rewards for r in group]),
            'mean_advantage': np.mean(all_advantages),
        }


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_dataset(dataset_name: str, split: str = "train", max_samples: int = -1):
    """准备数据集"""
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main", split=split)
        samples = []
        for i, item in enumerate(dataset):
            if max_samples > 0 and i >= max_samples:
                break
            samples.append({
                'question': item['question'],
                'answer': item['answer'].split("####")[-1].strip()
            })
        return samples
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # 设置环境
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    
    model_name = config['model']['name']
    print(f"Loading model: {model_name}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # 修复词汇表不匹配
    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    # 应用 LoRA
    if config['training'].get('use_lora', True):
        print("Applying LoRA...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config['training'].get('lora_r', 16),
            lora_alpha=config['training'].get('lora_alpha', 32),
            lora_dropout=config['training'].get('lora_dropout', 0.05),
            target_modules=config['training'].get('lora_target_modules', 
                ['q_proj', 'v_proj', 'k_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    # 加载参考模型
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    if len(tokenizer) != ref_model.config.vocab_size:
        ref_model.resize_token_embeddings(len(tokenizer))
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    
    # 准备数据
    print("Preparing dataset...")
    train_samples = prepare_dataset(
        config['data']['dataset_name'],
        split=config['data']['split'],
        max_samples=config['data'].get('max_samples', 1000)  # 默认 1000 个样本
    )
    
    print(f"Train samples: {len(train_samples)}")
    
    # 初始化训练器
    trainer = SimpleGRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        learning_rate=float(config['training']['learning_rate']),
        group_size=int(config['training']['group_size']),
        kl_coef=float(config['training']['kl_coef']),
        max_new_tokens=int(config['training'].get('max_new_tokens', 256)),
        temperature=float(config['model'].get('temperature', 0.7)),
        use_vllm=False,  # 暂时禁用，需要额外安装
    )
    
    # 训练循环
    print("Starting training...")
    num_epochs = config['training']['num_epochs']
    batch_size = config['training'].get('batch_size', 4)  # 批量大小
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        epoch_metrics = []
        
        # 批量处理
        for i in tqdm(range(0, len(train_samples), batch_size), desc="Training"):
            batch = train_samples[i:i+batch_size]
            prompts = [config['data']['template'].format(question=s['question']) for s in batch]
            answers = [s['answer'] for s in batch]
            
            metrics = trainer.train_step(prompts, answers)
            epoch_metrics.append(metrics)
            
            if i % 10 == 0:
                print(f"Step {i}: loss={metrics['loss']:.4f}, reward={metrics['mean_reward']:.4f}")
        
        # Epoch 统计
        avg_loss = np.mean([m['loss'] for m in epoch_metrics])
        avg_reward = np.mean([m['mean_reward'] for m in epoch_metrics])
        print(f"Epoch {epoch+1} - avg_loss: {avg_loss:.4f}, avg_reward: {avg_reward:.4f}")
    
    # 保存模型
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir / "final_model")
    tokenizer.save_pretrained(output_dir / "final_model")
    print(f"Model saved to {output_dir / 'final_model'}")


if __name__ == "__main__":
    main()
