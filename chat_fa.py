#!/usr/bin/env python3
"""اجرای مدل فارسی fars.md — ادامهٔ متن یا گفت‌وگو (چت).

چک‌پوینت‌ها با قالب HF ذخیره شده‌اند (config.json + model.safetensors +
فایل‌های توکنایزر، همان خروجی save_pretrained در train_pretrain_fa.py و
train_sft_fa.py). موتور از پوشهٔ model/ همین مخزن لود می‌شود — خودبسنده.

استفاده:
    # ادامهٔ متن با مدل پیش‌آموزش‌دیده (بلوک ۱/۲):
    python chat_fa.py --ckpt runs/full2/final --prompt "تهران پایتخت ایران است و"

    # حالت تعاملی (خط‌به‌خط از ورودی):
    python chat_fa.py --ckpt runs/full2/final

    # گفت‌وگو با مدل SFT (قالب ChatML):
    python chat_fa.py --ckpt runs/sft1/final --chat --prompt "هوش مصنوعی چیست؟"

روی GPU اگر باشد، وگرنه CPU.
"""
import argparse, glob, os, sys, warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'))

import torch
from transformers import AutoTokenizer
from model_minimind import MiniMindConfig, MiniMindForCausalLM


def load_model(ckpt, device):
    cfg = MiniMindConfig.from_pretrained(ckpt)
    model = MiniMindForCausalLM(cfg)
    from safetensors.torch import load_file
    sd = {}
    for shard in sorted(glob.glob(os.path.join(ckpt, 'model*.safetensors'))):
        sd.update(load_file(shard))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # lm_head با امبدینگ تای شده است؛ نبودنش در فایل طبیعی است.
    real_missing = [k for k in missing if 'lm_head' not in k]
    if real_missing or unexpected:
        print(f'هشدار وزن‌ها: missing={real_missing} unexpected={unexpected}', file=sys.stderr)
    model = model.eval().to(device)
    tok = AutoTokenizer.from_pretrained(ckpt)
    return model, tok


def generate(model, tok, device, ids, max_new, temperature, top_p):
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                             temperature=temperature, top_p=top_p,
                             pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
    return tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='پوشهٔ چک‌پوینت (final)')
    ap.add_argument('--prompt', default=None, help='یک پرامپت واحد؛ بدون آن حالت تعاملی')
    ap.add_argument('--chat', action='store_true', help='قالب گفت‌وگو (ChatML) — برای مدل SFT')
    ap.add_argument('--max-new', type=int, default=120)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-p', type=float, default=0.95)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    model, tok = load_model(args.ckpt, device)
    n = sum(p.numel() for p in model.parameters())
    print(f'== fars.md loaded on {device} | parameters: {n/1e6:.1f}M ==', file=sys.stderr)

    history = []

    def run_one(text):
        if args.chat:
            history.append({'role': 'user', 'content': text})
            prompt_text = tok.apply_chat_template(history, tokenize=False,
                                                  add_generation_prompt=True)
            ids = tok(prompt_text, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
            ans = generate(model, tok, device, ids, args.max_new, args.temperature, args.top_p)
            history.append({'role': 'assistant', 'content': ans})
            return ans
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        cont = generate(model, tok, device, ids, args.max_new, args.temperature, args.top_p)
        return text + ' ' + cont

    if args.prompt is not None:
        print(run_one(args.prompt))
        return
    print('حالت تعاملی — بنویس و Enter بزن (exit برای خروج)', file=sys.stderr)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line.lower() in ('exit', 'quit'):
            break
        print(run_one(line))
        print('---')


if __name__ == '__main__':
    main()
