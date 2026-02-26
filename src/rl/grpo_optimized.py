"""
优化版 GRPO 算法实现
基于业界最佳实践：
1. Batch 生成多个回答
2. Batch 计算 log probs
3. 梯度累积
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from transformers import PreTrainedModel, PreTrainedTokenizer
import numpy as np


def compute_reward(predicted: str, ground_truth: str) -> float:
    """计算奖励（答案匹配）"""
    import re
    
    match = re.search(r'\\boxed\{([^}]+)\}', predicted)
    if match:
        pred_answer = match.group(1).strip()
    else:
        pred_answer = predicted.strip().split('\n')[-1].strip()
    
    pred_answer = pred_answer.replace(' ', '').replace(',', '')
    gt_answer = ground_truth.replace(' ', '').replace(',', '')
    
    if pred_answer == gt_answer:
        return 1.0
    if pred_answer in gt_answer or gt_answer in pred_answer:
        return 0.5
    return 0.0


def compute_grpo_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """计算 GRPO 优势值"""
    rewards = np.array(rewards)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    if std_reward < eps:
        return [0.0] * len(rewards)
    
    advantages = (rewards - mean_reward) / (std_reward + eps)
    return advantages.tolist()


class OptimizedGRPOTrainer:
    """优化版 GRPO 训练器"""
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        learning_rate: float = 1e-6,
        group_size: int = 4,
        clip_eps: float = 0.2,
        kl_coef: float = 0.01,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        gradient_accumulation_steps: int = 4,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        self.ref_model = None
        self.accumulated_steps = 0
        
    def set_reference_model(self, ref_model: PreTrainedModel):
        """设置参考模型"""
        self.ref_model = ref_model
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def generate_group(self, question: str) -> List[str]:
        """批量生成多个回答（优化版）"""
        # 编码输入一次
        inputs = self.tokenizer(
            question,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.model.device)
        
        # 批量生成：使用更大的 batch size 一次性生成所有回答
        # 通过重复输入来实现批量生成
        batch_inputs = {
            'input_ids': inputs['input_ids'].repeat(self.group_size, 1),
            'attention_mask': inputs['attention_mask'].repeat(self.group_size, 1),
        }
        
        # 一次性生成所有回答
        outputs = self.model.generate(
            **batch_inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            num_return_sequences=self.group_size,
        )
        
        # 解码所有回答
        generated_texts = []
        input_len = inputs['input_ids'].shape[1]
        for output in outputs:
            generated_text = self.tokenizer.decode(
                output[input_len:],
                skip_special_tokens=True
            )
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def compute_log_probs_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        model: PreTrainedModel,
    ) -> torch.Tensor:
        """批量计算对数概率"""
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        
        logits = outputs.logits
        log_probs = F.log_softmax(logits, dim=-1)
        
        # 准备目标标签
        target_labels = labels[:, 1:].clone()
        target_labels = torch.where(
            target_labels == -100,
            torch.tensor(0, device=target_labels.device),
            target_labels
        )
        
        # 批量 gather
        log_probs = log_probs[:, :-1, :].gather(
            dim=-1,
            index=target_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        # 应用 mask
        mask = (labels[:, 1:] != -100).float()
        log_probs = log_probs * mask
        
        # 平均
        sum_log_probs = log_probs.sum(dim=-1)
        num_tokens = mask.sum(dim=-1)
        avg_log_probs = sum_log_probs / (num_tokens + 1e-8)
        
        return avg_log_probs
    
    def train_step(
        self,
        question: str,
        ground_truth: str,
    ) -> Dict[str, float]:
        """单步训练（优化版）"""
        self.model.train()
        
        # 1. 批量生成回答
        generated_texts = self.generate_group(question)
        
        # 2. 计算奖励
        rewards = [compute_reward(text, ground_truth) for text in generated_texts]
        
        # 3. 计算优势
        advantages = compute_grpo_advantages(rewards)
        
        # 4. 批量准备数据
        full_texts = [question + text for text in generated_texts]
        
        # 批量编码
        tokens = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.model.device)
        
        # 批量构建标签
        labels = tokens['input_ids'].clone()
        question_tokens = self.tokenizer(
            question,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        q_len = question_tokens['input_ids'].shape[1]
        
        # 将问题部分的标签设为 -100（批量操作）
        for i in range(labels.shape[0]):
            actual_q_len = min(q_len, labels.shape[1])
            labels[i, :actual_q_len] = -100
        
        # 5. 批量计算 log probs
        current_log_probs = self.compute_log_probs_batch(
            tokens['input_ids'],
            tokens['attention_mask'],
            labels,
            self.model,
        )
        
        # 参考模型的 log probs
        if self.ref_model is not None:
            with torch.no_grad():
                ref_log_probs = self.compute_log_probs_batch(
                    tokens['input_ids'],
                    tokens['attention_mask'],
                    labels,
                    self.ref_model,
                )
            kl_penalty = current_log_probs - ref_log_probs
        else:
            kl_penalty = torch.zeros_like(current_log_probs)
        
        # 6. 批量计算损失
        advantages_tensor = torch.tensor(advantages, device=self.model.device, dtype=torch.float32)
        policy_loss = -(advantages_tensor * current_log_probs).mean()
        kl_loss = self.kl_coef * kl_penalty.mean()
        loss = policy_loss + kl_loss
        
        # 7. 梯度累积
        loss = loss / self.gradient_accumulation_steps
        loss.backward()
        
        self.accumulated_steps += 1
        
        # 只在累积足够步数后更新参数
        metrics = {
            'loss': loss.item() * self.gradient_accumulation_steps,
            'policy_loss': policy_loss.item(),
            'kl_loss': kl_loss.item(),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
        }
        
        if self.accumulated_steps >= self.gradient_accumulation_steps:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.accumulated_steps = 0
        
        return metrics
    
    def optimizer_step(self):
        """强制执行优化器步骤（用于 epoch 结束）"""
        if self.accumulated_steps > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.accumulated_steps = 0
