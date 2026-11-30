# fars.md — مدل زبانی کوچک فارسی، ساخته‌شده از ریشه

**fars.md** is a small Persian language model built entirely from scratch —
Persian corpus, Persian tokenizer, pretraining and SFT — following the
[jingyaogong/minimind](https://github.com/jingyaogong/minimind) method.
Every stage is committed and released in this repo; see `ROADMAP.md` for the
plan and `JOURNAL.md` for the from-zero progress log.

This repo began as a lab running upstream **MiniMind** — a 64M-parameter
language model trained entirely from scratch — on plain CPU hardware
(`RESULTS.md` holds the real outputs), then moved on to building the
Persian model itself.

- Upstream project: [jingyaogong/minimind](https://github.com/jingyaogong/minimind) (Apache-2.0)
- Model: `minimind-3` — 64M dense, 8 layers, d_model 768, 6,400-token vocab, 32K context
- This repo holds our own runner scripts, notes and experiment results only;
  upstream code and weights stay in their own folders and are credited above.

## Quick start (CPU inference)

```bash
git clone https://github.com/jingyaogong/minimind upstream   # reference code
python -m venv venv && ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install transformers huggingface_hub numpy
# download the transformers-format weights into ./weights/minimind-3
./venv/bin/python run_chat.py --weights ./weights/minimind-3
```

## Honest expectations

A 64M model is a teaching model: it chats, but it hallucinates and its
reasoning is weak. Its value here is the pipeline — tokenizer, pretraining,
SFT, LoRA, DPO/RL — all readable and runnable end to end. A real personal
clone needs a much larger base model plus fine-tuning on the knowledge base;
this lab is step one of that road.

## Roadmap

- [x] Run minimind-3 chat inference on CPU
- [ ] Try the Persian prompts and document the tokenizer's Persian behaviour
- [ ] Train a Persian-capable tokenizer (upstream pipeline)
- [ ] Mini pretrain + SFT run on a rented GPU (upstream mini datasets)
- [ ] LoRA fine-tune on the owner's knowledge base (v1)
