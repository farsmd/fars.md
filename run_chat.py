#!/usr/bin/env python3
"""Run MiniMind-3 (64M) chat inference on CPU and print a small test set.

Usage:
    python run_chat.py --weights ./weights/minimind-3

The weights folder is the transformers-format release of
jingyaogong/minimind-3 (Hugging Face / ModelScope), loaded with
trust_remote_code exactly like upstream eval_llm.py does.
"""
import argparse, time, warnings
warnings.filterwarnings('ignore')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROMPTS = [
    ("zh", "你有什么特长？"),
    ("zh", "解释什么是机器学习"),
    ("en", "What is machine learning? Answer in one short paragraph."),
    ("en", "Write a Python function that computes the Fibonacci sequence."),
    ("fa", "هوش مصنوعی چیست؟"),
    ("fa", "سلام، تو کی هستی؟"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='./weights/minimind-3')
    ap.add_argument('--max-new-tokens', type=int, default=120)
    args = ap.parse_args()

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.weights)
    model = AutoModelForCausalLM.from_pretrained(args.weights, trust_remote_code=True)
    model = model.eval().to('cpu')
    n = sum(p.numel() for p in model.parameters())
    print(f"== MiniMind loaded on CPU | parameters: {n/1e6:.1f}M ==")

    for lang, prompt in PROMPTS:
        conv = [{"role": "user", "content": prompt}]
        try:
            text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors='pt').input_ids
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=True, temperature=0.85, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        dt = time.time() - t0
        ans = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        print(f"\n--- [{lang}] Q: {prompt}\n--- A ({dt:.1f}s): {ans.strip()}")

if __name__ == '__main__':
    main()
