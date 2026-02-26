"""
评估脚本
"""

import torch
import argparse
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from src.rl.grpo import compute_reward
from train_hammer import prepare_dataset


def evaluate_model(model_path: str, dataset_name: str = "gsm8k", 
                   max_samples: int = -1, max_new_tokens: int = 512):
    """评估模型在指定数据集上的准确率"""
    
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    model.eval()
    
    print(f"Loading dataset {dataset_name}...")
    eval_samples = prepare_dataset(dataset_name, split="test", max_samples=max_samples)
    
    print(f"Evaluating on {len(eval_samples)} samples...")
    correct = 0
    total = 0
    results = []
    
    for sample in tqdm(eval_samples):
        # 生成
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
                temperature=0.0,
                do_sample=False,
            )
        
        generated_text = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        # 计算奖励
        reward = compute_reward(generated_text, sample.answer)
        is_correct = reward >= 1.0
        
        if is_correct:
            correct += 1
        total += 1
        
        results.append({
            'question': sample.question,
            'answer': sample.answer,
            'generated': generated_text,
            'correct': is_correct,
            'reward': reward
        })
    
    accuracy = correct / total if total > 0 else 0.0
    
    # 保存结果
    output = {
        'model_path': model_path,
        'dataset': dataset_name,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'samples': results
    }
    
    output_path = Path(model_path) / "eval_results.json"
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nAccuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"Results saved to {output_path}")
    
    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()
    
    evaluate_model(args.model_path, args.dataset, args.max_samples, args.max_new_tokens)


if __name__ == "__main__":
    main()
