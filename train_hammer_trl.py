#!/usr/bin/env python3
"""HAMMER Training with TRL GRPOTrainer"""

import os
import yaml
import torch
import argparse
from pathlib import Path
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset, Dataset
from trl import GRPOTrainer, GRPOConfig
import re

from src.hammer.core import Sample, RandomScheduler

def load_config(config_path: str):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def extract_answer(text: str) -> str:
    if not text:
        return ""
    match = re.search(r'\\boxed\{([^}]+)\}', text)
    if match:
        return match.group(1).strip()
    match = re.search(r'####\s*(.+)', text)
    if match:
        return match.group(1).strip()
    lines = text.strip().split('\n')
    for line in reversed(lines):
        numbers = re.findall(r'\d+', line)
        if numbers:
            return numbers[-1].strip()
    return lines[-1].strip() if lines else text.strip()

def reward_func(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    answers = kwargs.get('answer', [])
    rewards = []
    for completion, answer in zip(completions, answers):
        pred = extract_answer(completion)
        gt = extract_answer(answer) if isinstance(answer, str) else str(answer)
        if pred == gt:
            reward = 1.0
        elif pred and gt and (pred in gt or gt in pred):
            reward = 0.5
        else:
            reward = 0.0
        rewards.append(reward)
    return rewards

def prepare_dataset(config: dict, split: str = "train", max_samples: int = -1) -> Dataset:
    dataset_name = config['data']['dataset_name']
    template = config['data']['template']
    
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main", split=split)
        data = []
        for i, item in enumerate(dataset):
            if max_samples > 0 and i >= max_samples:
                break
            answer_text = item['answer']
            answer = answer_text.split("####")[-1].strip() if "####" in answer_text else answer_text.strip()
            data.append({'prompt': template.format(question=item['question']), 'answer': answer})
        return Dataset.from_list(data)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="fast.yaml")
    args = parser.parse_args()
    
    config = load_config(args.config)
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("HAMMER Training with TRL")
    print("=" * 60)
    
    # Prepare datasets
    print("\nPreparing datasets...")
    train_dataset = prepare_dataset(config, max_samples=config['data'].get('max_samples', 1000))
    print(f"Train: {len(train_dataset)} samples")
    
    # Load model and tokenizer
    print("\nLoading model...")
    model_name = config['model']['name']
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    # Apply LoRA
    if config['training'].get('use_lora', True):
        print("Applying LoRA...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config['training'].get('lora_r', 16),
            lora_alpha=config['training'].get('lora_alpha', 32),
            lora_dropout=config['training'].get('lora_dropout', 0.05),
            target_modules=['q_proj', 'v_proj', 'k_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    # GRPO Config
    training_args = GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=config['training']['num_epochs'],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 4),
        learning_rate=float(config['training']['learning_rate']),
        logging_steps=config['training']['logging_steps'],
        save_steps=config['training']['save_steps'],
        num_generations=config['training'].get('group_size', 8),
        max_completion_length=config['training'].get('max_new_tokens', 512),
        temperature=config['model'].get('temperature', 0.7),
        bf16=torch.cuda.is_available(),
    )
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_func,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save
    print("\nSaving model...")
    trainer.save_model(output_dir / "final_model")
    print(f"Training complete! Model saved to {output_dir / 'final_model'}")

if __name__ == "__main__":
    main()
