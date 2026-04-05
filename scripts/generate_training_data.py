#!/usr/bin/env python3
"""Generate model-based training data for codec training.

Uses the target LLM (Qwen2.5-7B) to generate responses to GSM8K
training questions. This ensures the codec is trained on data that
matches the distribution it will see during evaluation (the model's
own generated text, not gold answers).

Usage:
    python scripts/generate_training_data.py \
        --backbone qwen2.5-7b \
        --max_samples 2000 \
        --max_new_tokens 256 \
        --output_path data/model_generated_gsm8k.pt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch
from tqdm import tqdm
from src.models.backbone import load_backbone
from src.data.gsm8k import load_gsm8k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="qwen2.5-7b")
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--output_path", default="data/model_generated_gsm8k.pt")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for generation (1 for simplicity)")
    args = parser.parse_args()
    
    print(f"Loading backbone: {args.backbone}")
    backbone = load_backbone(args.backbone, load_in_4bit=args.load_in_4bit)
    tokenizer = backbone.tokenizer
    device = next(backbone.model.parameters()).device
    
    # Load GSM8K train questions
    raw_data = load_gsm8k("train", tokenizer=None, max_samples=args.max_samples)
    
    print(f"Generating responses for {len(raw_data)} questions...")
    generated_data = []
    
    for i, item in enumerate(tqdm(raw_data, desc="Generating")):
        prompt = item["prompt"]
        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            output = backbone.model.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        
        response_ids = output[0, prompt_ids.shape[1]:].cpu()
        
        generated_data.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids.cpu().squeeze(0),
            "response_ids": response_ids,
            "answer": item.get("answer", ""),
            "id": item["id"],
        })
        
        if (i + 1) % 100 == 0:
            print(f"  Generated {i+1}/{len(raw_data)}, "
                  f"avg response length: {sum(len(d['response_ids']) for d in generated_data) / len(generated_data):.0f} tokens")
    
    # Save
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generated_data, output_path)
    
    print(f"\nSaved {len(generated_data)} generated samples to {output_path}")
    print(f"Average response length: {sum(len(d['response_ids']) for d in generated_data) / len(generated_data):.0f} tokens")


if __name__ == "__main__":
    main()
