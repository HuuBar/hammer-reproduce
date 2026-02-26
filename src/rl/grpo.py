"""
GRPO 算法实现
基于 Hugging Face TRL 的修改版本
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from transformers import PreTrainedModel, PreTrainedTokenizer
import numpy as np
from collections import defaultdict


@dataclass
class GRPOSample:
    """GRPO 训练样本"""
    question: str
    answer: str
    generated_texts: List[str]  # 组内生成的多个回答
    rewards: List[float]  # 每个回答的奖励
    

def compute_reward(predicted: str, ground_truth: str) -> float:
    """
    计算奖励（答案匹配）
    
    从生成文本中提取答案并与 ground truth 比较
    """
    # 简单实现：提取 \\boxed{} 中的内容
    import re
    
    # 尝试从 predicted 中提取答案
    match = re.search(r'\\boxed\{([^}]+)\}', predicted)
    if match:
        pred_answer = match.group(1).strip()
    else:
        # 如果没有 \\boxed，取最后一行
        pred_answer = predicted.strip().split('\n')[-1].strip()
    
    # 标准化答案（移除空格等）
    pred_answer = pred_answer.replace(' ', '').replace(',', '')
    gt_answer = ground_truth.replace(' ', '').replace(',', '')
    
    # 精确匹配
    if pred_answer == gt_answer:
        return 1.0
    
    # 部分匹配（包含关系）
    if pred_answer in gt_answer or gt_answer in pred_answer:
        return 0.5
    
    return 0.0


def compute_grpo_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """
    计算 GRPO 优势值
    
    A_i = (r_i - mean(r)) / (std(r) + eps)
    
    Args:
        rewards: 组内奖励列表
        eps: 数值稳定性常数
        
    Returns:
        优势值列表
    """
    rewards = np.array(rewards)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    advantages = (rewards - mean_reward) / (std_reward + eps)
    return advantages.tolist()


class GRPOTrainer:
    """GRPO 训练器"""
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        learning_rate: float = 1e-6,
        group_size: int = 8,
        clip_eps: float = 0.2,
        kl_coef: float = 0.01,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate
        )
        
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        # 参考模型（用于 KL 散度计算）
        self.ref_model = None
        
    def set_reference_model(self, ref_model: PreTrainedModel):
        """设置参考模型"""
        self.ref_model = ref_model
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
    
    def generate_group(
        self,
        question: str,
        num_samples: Optional[int] = None
    ) -> List[str]:
        """
        为一组问题生成多个回答
        
        Args:
            question: 输入问题
            num_samples: 生成样本数（默认为 group_size）
            
        Returns:
            生成的文本列表
        """
        if num_samples is None:
            num_samples = self.group_size
        
        # 编码输入
        inputs = self.tokenizer(
            question,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        
        generated_texts = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                # 生成
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                # 解码
                generated_text = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                generated_texts.append(generated_text)
        
        return generated_texts
    
    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算对数概率
        
        Args:
            input_ids: 输入 token IDs
            attention_mask: 注意力掩码
            labels: 标签（-100 表示忽略）
            
        Returns:
            每个样本的平均对数概率
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        # 获取 logits
        logits = outputs.logits
        
        # 计算 log probs
        log_probs = F.log_softmax(logits, dim=-1)
        
        # 准备目标标签（移位以对齐预测）
        target_labels = labels[:, 1:].clone()
        
        # 将 -100 替换为 0（避免 gather 出错），后面会用 mask 忽略
        target_labels = torch.where(target_labels == -100, torch.tensor(0, device=target_labels.device), target_labels)
        
        # 获取真实标签的 log prob
        log_probs = log_probs[:, :-1, :].gather(
            dim=-1,
            index=target_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        # 应用 mask（忽略 -100 的位置）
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
        old_generated_texts: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            question: 问题
            ground_truth: 标准答案
            old_generated_texts: 已生成的文本（用于重用）
            
        Returns:
            训练指标字典
        """
        self.model.train()
        
        # 1. 生成组内样本
        if old_generated_texts is None:
            generated_texts = self.generate_group(question)
        else:
            generated_texts = old_generated_texts
        
        # 2. 计算奖励
        rewards = [compute_reward(text, ground_truth) for text in generated_texts]
        
        # 3. 计算优势
        advantages = compute_grpo_advantages(rewards)
        
        # 4. 准备训练数据
        batch_data = []
        for text, advantage in zip(generated_texts, advantages):
            full_text = question + text
            
            # 编码
            tokens = self.tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            )
            
            # 构建标签（只计算生成部分的 loss）
            labels = tokens['input_ids'].clone()
            question_tokens = self.tokenizer(
                question,
                return_tensors="pt",
                truncation=True
            )
            # 将问题部分的标签设为 -100
            q_len = min(question_tokens['input_ids'].shape[1], labels.shape[1])
            labels[:, :q_len] = -100
            
            batch_data.append({
                'input_ids': tokens['input_ids'][0],
                'attention_mask': tokens['attention_mask'][0],
                'labels': labels[0],
                'advantage': advantage
            })
        
        # 5. 计算损失
        total_loss = 0.0
        total_policy_loss = 0.0
        total_kl_loss = 0.0
        
        for data in batch_data:
            # 当前模型的 log prob
            current_log_prob = self.compute_log_probs(
                data['input_ids'].unsqueeze(0).to(self.model.device),
                data['attention_mask'].unsqueeze(0).to(self.model.device),
                data['labels'].unsqueeze(0).to(self.model.device)
            )
            
            # 参考模型的 log prob（用于 KL 散度）
            if self.ref_model is not None:
                with torch.no_grad():
                    ref_log_prob = self.compute_log_probs(
                        data['input_ids'].unsqueeze(0).to(self.ref_model.device),
                        data['attention_mask'].unsqueeze(0).to(self.ref_model.device),
                        data['labels'].unsqueeze(0).to(self.ref_model.device)
                    )
                kl_penalty = current_log_prob - ref_log_prob
            else:
                kl_penalty = 0.0
            
            # GRPO 损失: -advantage * log_prob + kl_penalty
            advantage = torch.tensor(data['advantage'], device=self.model.device)
            policy_loss = -advantage * current_log_prob
            kl_loss = self.kl_coef * kl_penalty
            loss = policy_loss + kl_loss
            
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_kl_loss += kl_loss.item() if isinstance(kl_loss, torch.Tensor) else 0.0
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        
        return {
            'loss': total_loss / len(batch_data),
            'policy_loss': total_policy_loss / len(batch_data),
            'kl_loss': total_kl_loss / len(batch_data),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
        }
