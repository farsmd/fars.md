#!/usr/bin/env python3
"""fars.md — مرحلهٔ ۳: پیش‌آموزش مدل فارسی از وزن‌های تصادفی.

Uses the MiniMind model engine, vendored into this repo under model/
(originally from jingyaogong/minimind, Apache-2.0 — see model/NOTICE.md),
with OUR Persian tokenizer (tokenizer-fa/, vocab 16,000) and OUR Persian
corpus. One script, two modes:
  smoke (CPU, small config, minutes):  python3 train_pretrain_fa.py --mode smoke
  full  (GPU/Colab, 768x8 config):     python3 train_pretrain_fa.py --mode full
Data: lines are tokenized once, packed into a uint16 stream with EOS between
lines, then random fixed-length blocks are sampled each step.
Outputs in --out: tokens.npy (cache), train.log lines on stdout,
samples_before.txt, samples_after.txt, final/ (save_pretrained checkpoint).
Continuation: --init runs/full1/final loads trained weights instead of
random init (more steps of random-block sampling over the same stream).
"""
import argparse, math, os, sys, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
# The engine is vendored in this repo under model/ (see model/NOTICE.md), so
# no external clone is needed; it takes precedence. The upstream paths stay
# only as a legacy fallback for old checkouts.
sys.path.insert(0, os.path.join(_HERE, 'upstream', 'model'))
sys.path.insert(0, os.path.join(_HERE, '..', 'upstream', 'model'))
sys.path.insert(0, os.path.join(_HERE, 'model'))

PROMPTS = ["تهران پایتخت ایران است و", "هوش مصنوعی", "در روزگاران قدیم، مردی"]

def build_token_stream(tok, corpus, n_lines, cache):
    if os.path.exists(cache):
        return np.load(cache)
    from transformers import AutoTokenizer
    ids_all = []
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    batch = []
    def flush():
        if batch:
            enc = tok(batch, add_special_tokens=False)['input_ids']
            for e in enc:
                ids_all.extend(e)
                ids_all.append(eos)
            batch.clear()
    with open(corpus, encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if n_lines and i >= n_lines:
                break
            line = line.strip()
            if line:
                batch.append(line)
                if len(batch) >= 2000:
                    flush()
    flush()
    arr = np.array(ids_all, dtype=np.uint16)
    np.save(cache, arr)
    return arr

def sample_text(model, tok, device, max_new=40):
    model.eval()
    out = []
    for p in PROMPTS:
        ids = tok(p, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                                 temperature=0.8, top_p=0.95,
                                 pad_token_id=tok.pad_token_id)
        out.append(f"PROMPT: {p}\nCONT: {tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)}\n")
    model.train()
    return '\n'.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--corpus', default='data/fa_corpus_clean.txt')
    ap.add_argument('--tokenizer', default='project/tokenizer-fa')
    ap.add_argument('--out', default='runs/smoke1')
    ap.add_argument('--lines', type=int, default=None)
    ap.add_argument('--hidden', type=int, default=None)
    ap.add_argument('--layers', type=int, default=None)
    ap.add_argument('--seq', type=int, default=None)
    ap.add_argument('--bsz', type=int, default=None)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--save-every', type=int, default=0, help='save a resumable snapshot every N steps (0=off; full mode defaults to 500)')
    ap.add_argument('--init', default=None, help='load initial weights from this checkpoint dir instead of random init (continue training)')
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()

    if args.mode == 'smoke':
        cfg = dict(lines=120_000, hidden=384, layers=8, seq=256, bsz=8, steps=250)
    else:
        cfg = dict(lines=0, hidden=768, layers=8, seq=512, bsz=16, steps=6000)
    save_every = args.save_every or (500 if args.mode == 'full' else 0)
    for k, v in vars(args).items():
        if v is not None and k in cfg:
            cfg[k] = v

    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)
    print(f'mode={args.mode} device={device} cfg={cfg}', flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stream = build_token_stream(tok, args.corpus, cfg['lines'], os.path.join(args.out, 'tokens.npy'))
    print(f'token stream: {len(stream):,} tokens', flush=True)

    from model_minimind import MiniMindConfig, MiniMindForCausalLM
    mc = MiniMindConfig(hidden_size=cfg['hidden'], num_hidden_layers=cfg['layers'],
                        vocab_size=len(tok), flash_attn=(device == 'cuda'))
    model = MiniMindForCausalLM(mc).to(device)
    if args.init:
        # Load weights via safetensors into the freshly built model.
        # (from_pretrained loads in inference mode; its tensors then crash
        # autograd with "Inference tensors cannot be saved for backward".)
        import glob
        from safetensors.torch import load_file
        sd = {}
        for shard in sorted(glob.glob(os.path.join(args.init, 'model*.safetensors'))):
            sd.update(load_file(shard))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'init: weights loaded from {args.init} '
              f'(missing={len(missing)} unexpected={len(unexpected)})', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'params: {n_params/1e6:.1f}M', flush=True)

    with open(os.path.join(args.out, 'samples_before.txt'), 'w', encoding='utf-8') as f:
        f.write(sample_text(model, tok, device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(5, cfg['steps'] // 20)
    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        t = (step - warmup) / max(1, cfg['steps'] - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
    seq, bsz = cfg['seq'], cfg['bsz']
    max_start = len(stream) - seq - 1
    g = torch.Generator().manual_seed(42)
    model.train()
    t0 = time.time()
    loss_hist = []
    for step in range(1, cfg['steps'] + 1):
        starts = torch.randint(0, max_start, (bsz,), generator=g).numpy()
        batch = np.stack([stream[s:s + seq + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(batch[:, :-1]).to(device)
        y = torch.from_numpy(batch[:, 1:]).to(device)
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == 'cuda')):
            logits = model(x).logits
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_hist.append(loss.item())
        if step % 10 == 0 or step == 1:
            print(f'step {step}/{cfg["steps"]} loss {np.mean(loss_hist[-10:]):.3f} '
                  f'({(time.time()-t0):.0f}s)', flush=True)
        if save_every and step % save_every == 0 and step < cfg['steps']:
            snap = os.path.join(args.out, 'latest')
            model.save_pretrained(snap)
            tok.save_pretrained(snap)
            print(f'snapshot saved at step {step} -> {snap}', flush=True)

    final_dir = os.path.join(args.out, 'final')
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    with open(os.path.join(args.out, 'samples_after.txt'), 'w', encoding='utf-8') as f:
        f.write(sample_text(model, tok, device))
    print(f'DONE params={n_params/1e6:.1f}M tokens_seen={cfg["steps"]*seq*bsz:,} '
          f'loss_first10={np.mean(loss_hist[:10]):.3f} loss_last10={np.mean(loss_hist[-10:]):.3f} '
          f'time={time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
