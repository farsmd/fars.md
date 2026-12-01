#!/usr/bin/env python3
"""fars.md — مرحلهٔ ۴: آموزش تکمیلی SFT (دستورپذیری) مدل فارسی.

Takes the pretrained Persian model (e.g. runs/full2/final, an HF
safetensors checkpoint) and fine-tunes it on chat data so it learns to
ANSWER instead of just continuing text. Uses the MiniMind engine vendored
in this repo under model/ (originally jingyaogong/minimind, Apache-2.0 —
see model/NOTICE.md), our Persian tokenizer (tokenizer-fa/, vocab 16,000)
and the SFT data built by build_sft_data.py (data/sft_v1.jsonl).

The SFTDataset below copies upstream trainer/train_full_sft.py +
dataset/lm_dataset.py faithfully: conversations are rendered with the
tokenizer's ChatML chat template, and the loss is masked to assistant
turns only (labels are -100 everywhere except the span after the tokenized
"<|im_start|>assistant\n" up to and including the closing "<|im_end|>\n").
A Persian system prompt is injected into ~20% of the examples that do not
already have one, and the empty <think> scaffold the template adds to
assistant turns is stripped ~80% of the time (both exactly like upstream).

Differences from upstream, all forced by our setup:
  * data is read as plain JSONL (no `datasets` dependency);
  * init weights come from an HF safetensors directory (--init), not from
    upstream .pth checkpoints;
  * checkpoints are saved in HF format (save_pretrained) so sampling and
    later stages treat them exactly like the pretraining checkpoints;
  * the system-prompt pool is Persian (loaded from sft_system_prompts.json
    next to the data file when build_sft_data.py wrote one, else the
    built-in copy below).

Example (GPU):
  python3 train_sft_fa.py --data data/sft_v1.jsonl --init runs/full2/final \
      --out runs/sft1 --epochs 2 --bsz 16 --lr 1e-5 --seq 768
"""
import argparse, glob, json, math, os, random, sys, time
import torch
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
# The engine is vendored in this repo under model/ (see model/NOTICE.md), so
# no external clone is needed; it takes precedence. The upstream paths stay
# only as a legacy fallback for old checkouts.
sys.path.insert(0, os.path.join(_HERE, 'upstream', 'model'))
sys.path.insert(0, os.path.join(_HERE, '..', 'upstream', 'model'))
sys.path.insert(0, os.path.join(_HERE, 'model'))

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# Persian system prompts, injected into ~20% of examples without one.
# build_sft_data.py carries the same pool and writes it to
# data/sft_system_prompts.json; that sidecar wins when present.
PERSIAN_SYSTEM_PROMPTS = [
    'تو یک دستیار فارسی‌زبان هستی. دقیق و کوتاه پاسخ بده.',
    'تو دستیار هوشمند فارسی‌زبانی هستی؛ پاسخ‌هایت روشن، درست و مفید باشد.',
    'تو یک دستیار فارسی‌زبان دانا هستی. به پرسش‌های کاربر با دقت پاسخ بده.',
    'تو دستیاری فارسی‌زبان هستی که به زبان ساده و روان توضیح می‌دهد.',
    'تو یک دستیار فارسی‌زبان و قابل اعتماد هستی؛ اگر چیزی را نمی‌دانی، صادقانه بگو.',
    'تو دستیار فارسی‌زبان کاربر هستی. پاسخ‌ها را مرتب و کامل بنویس.',
    'تو یک دستیار فارسی‌زبان هستی و همیشه به فارسی پاسخ می‌دهی.',
    'تو دستیاری فارسی‌زبان هستی؛ پاسخ دقیق بده و از حدس بی‌پایه پرهیز کن.',
    'تو یک دستیار فارسی‌زبان مهربان و صبور هستی. قدم‌به‌قدم توضیح بده.',
    'تو دستیار فارسی‌زبان هستی. پاسخ‌های کوتاه و کاربردی بده، مگر اینکه توضیح کامل لازم باشد.',
]


def resolve_path(p):
    """Accept paths relative to the CWD, this script's dir, or the lab root."""
    if p is None:
        return None
    for cand in (p, os.path.join(_HERE, p), os.path.join(_HERE, '..', p)):
        if os.path.exists(cand):
            return cand
    return p


# --- dataset: masking logic copied from upstream dataset/lm_dataset.py ---

def pre_processing_chat(conversations, system_prompts, add_system_ratio=0.2):
    # tool-use conversations are kept untouched (same as upstream)
    if any(conv.get('tools') for conv in conversations):
        return conversations
    # probabilistically prepend a system prompt
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(system_prompts)}] + conversations
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # remove the empty think scaffold with ~80% probability (same as upstream)
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content


class SFTDataset(Dataset):
    """JSONL of {"conversations": [{role, content}, ...]} with assistant-only loss."""

    def __init__(self, jsonl_path, tokenizer, max_length=1024, system_prompts=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompts = system_prompts or PERSIAN_SYSTEM_PROMPTS
        self.samples = []
        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line)['conversations'])
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get('role') == 'system' and message.get('tools'):
                tools = json.loads(message['tools']) if isinstance(message['tools'], str) else message['tools']
            if message.get('tool_calls') and isinstance(message['tool_calls'], str):
                message['tool_calls'] = json.loads(message['tool_calls'])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools
        )

    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        conversations = pre_processing_chat(self.samples[index], self.system_prompts)
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# --- training ---

def get_lr(step, total_steps, lr, warmup_ratio=0.0):
    """Upstream schedule: optional linear warmup, then cosine decay to 0."""
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        return lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def load_system_prompts(data_path):
    """Prefer the pool build_sft_data.py wrote next to the data file."""
    sidecar = os.path.join(os.path.dirname(os.path.abspath(data_path)), 'sft_system_prompts.json')
    if os.path.exists(sidecar):
        with open(sidecar, encoding='utf-8') as f:
            pool = json.load(f)
        if pool:
            print(f'system prompts: {len(pool)} loaded from {sidecar}', flush=True)
            return pool
    return PERSIAN_SYSTEM_PROMPTS


def chat_sample(model, tok, device, prompt_text='سلام، تو کی هستی؟', max_new=60):
    """One chat reply via the chat template, to prove the full loop works."""
    model.eval()
    messages = [{'role': 'user', 'content': prompt_text}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                             temperature=0.8, top_p=0.95,
                             eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id)
    new_ids = gen[0][ids.shape[1]:].tolist()
    stopped = tok.eos_token_id in new_ids
    raw = tok.decode(new_ids, skip_special_tokens=False)
    clean = tok.decode(new_ids, skip_special_tokens=True)
    model.train()
    return raw, clean, stopped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/sft_v1.jsonl')
    ap.add_argument('--tokenizer', default='tokenizer-fa')
    ap.add_argument('--init', default=None,
                    help='HF safetensors checkpoint dir to start from (e.g. runs/full2/final)')
    ap.add_argument('--out', default='runs/sft1')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bsz', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--warmup-ratio', type=float, default=0.0)
    ap.add_argument('--seq', type=int, default=768)
    ap.add_argument('--save-every', type=int, default=1000,
                    help='save a snapshot to <out>/latest every N steps (0=off)')
    ap.add_argument('--hidden', type=int, default=768)
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='use only the first N examples (smoke tests)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    data_path = resolve_path(args.data)
    tok_path = resolve_path(args.tokenizer)
    print(f'device={device} data={data_path} out={args.out} epochs={args.epochs} '
          f'bsz={args.bsz} lr={args.lr} seq={args.seq}', flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_path)
    if len(tok) != 16000:
        print(f'WARNING: tokenizer vocab is {len(tok)}, expected 16000', flush=True)

    system_prompts = load_system_prompts(data_path)
    ds = SFTDataset(data_path, tok, max_length=args.seq, system_prompts=system_prompts)
    if args.limit:
        ds.samples = ds.samples[:args.limit]
    print(f'examples: {len(ds):,}', flush=True)

    from model_minimind import MiniMindConfig, MiniMindForCausalLM
    mc = MiniMindConfig(hidden_size=args.hidden, num_hidden_layers=args.layers,
                        vocab_size=len(tok), flash_attn=(device == 'cuda'))
    model = MiniMindForCausalLM(mc).to(device)
    if args.init:
        # Load weights via safetensors into the freshly built model (same
        # approach as train_pretrain_fa.py; from_pretrained would load in
        # inference mode and its tensors crash autograd).
        from safetensors.torch import load_file
        init_dir = resolve_path(args.init)
        sd = {}
        for shard in sorted(glob.glob(os.path.join(init_dir, 'model*.safetensors'))):
            sd.update(load_file(shard))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'init: weights loaded from {init_dir} '
              f'(missing={len(missing)} unexpected={len(unexpected)})', flush=True)
        if missing:
            print(f'  missing keys: {missing[:8]}', flush=True)
        if unexpected:
            print(f'  unexpected keys: {unexpected[:8]}', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'params: {n_params/1e6:.1f}M', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(ds) / args.bsz)
    total_steps = steps_per_epoch * args.epochs
    print(f'total steps: {total_steps} ({steps_per_epoch}/epoch)', flush=True)

    model.train()
    t0 = time.time()
    loss_hist = []
    gstep = 0
    done = False
    for epoch in range(args.epochs):
        g = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(ds, batch_size=args.bsz, shuffle=True,
                            generator=g, num_workers=0)
        for x, y in loader:
            gstep += 1
            x, y = x.to(device), y.to(device)
            for pg in opt.param_groups:
                pg['lr'] = get_lr(gstep, total_steps, args.lr, args.warmup_ratio)
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == 'cuda')):
                res = model(x, labels=y)
                loss = res.loss + (res.aux_loss if res.aux_loss is not None else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_hist.append(loss.item())
            if gstep % 10 == 0 or gstep == 1:
                print(f'step {gstep}/{total_steps} loss {sum(loss_hist[-10:]) / len(loss_hist[-10:]):.3f} '
                      f'({(time.time() - t0):.0f}s)', flush=True)
            if args.save_every and gstep % args.save_every == 0 and gstep < total_steps:
                snap = os.path.join(args.out, 'latest')
                model.save_pretrained(snap)
                tok.save_pretrained(snap)
                print(f'snapshot saved at step {gstep} -> {snap}', flush=True)
            if gstep >= total_steps:
                done = True
                break
        if done:
            break

    final_dir = os.path.join(args.out, 'final')
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    raw, clean, stopped = chat_sample(model, tok, device)
    with open(os.path.join(args.out, 'chat_sample.txt'), 'w', encoding='utf-8') as f:
        f.write(f'RAW: {raw}\nCLEAN: {clean}\nSTOPPED_AT_EOS: {stopped}\n')
    print(f'CHAT SAMPLE raw={raw!r}', flush=True)
    print(f'CHAT SAMPLE clean={clean!r} stopped_at_eos={stopped}', flush=True)
    print(f'DONE params={n_params/1e6:.1f}M steps={gstep} '
          f'loss_first10={sum(loss_hist[:10]) / max(1, len(loss_hist[:10])):.3f} '
          f'loss_last10={sum(loss_hist[-10:]) / len(loss_hist[-10:]):.3f} '
          f'time={time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
