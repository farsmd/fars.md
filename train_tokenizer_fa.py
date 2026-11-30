#!/usr/bin/env python3
"""fars.md — مرحلهٔ ۲: آموزش توکنایزر فارسی (BPE) از صفر روی پیکرهٔ فارسی.

Adapted from jingyaogong/minimind trainer/train_tokenizer.py (Apache-2.0):
same ByteLevel BPE design and the same special tokens / chat template as
MiniMind (so the tokenizer stays drop-in compatible with the MiniMind model
code), but trained on plain Persian text lines instead of jsonl, with a
16,000-token vocabulary for Persian morphology.

Input : data/fa_corpus_clean.txt (one text line per line)
Output: project/tokenizer-fa/{tokenizer.json, tokenizer_config.json}
Sampling: every 4th line, capped at 1.6M lines (~450 MB of text) — plenty
for a 16k BPE vocabulary and keeps CPU training time sane.
"""
import json, os, sys
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

SRC = sys.argv[1] if len(sys.argv) > 1 else 'data/fa_corpus_clean.txt'
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else 'project/tokenizer-fa'
VOCAB_SIZE = 16000
SPECIAL_TOKENS_NUM = 36
SAMPLE_EVERY = 4
SAMPLE_CAP = 1_600_000

SPECIAL = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
    "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
]
ADDITIONAL = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]

def texts():
    kept = 0
    with open(SRC, encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i % SAMPLE_EVERY:
                continue
            line = line.strip()
            if line:
                kept += 1
                yield line
                if kept >= SAMPLE_CAP:
                    break
    print(f'sampled lines: {kept}')

def main():
    all_special = SPECIAL + ADDITIONAL + \
        [f"<|buffer{i}|>" for i in range(1, SPECIAL_TOKENS_NUM - len(SPECIAL + ADDITIONAL) + 1)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special)
    tok.train_from_iterator(texts(), trainer=trainer)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIAL)

    os.makedirs(OUT_DIR, exist_ok=True)
    tok.save(os.path.join(OUT_DIR, 'tokenizer.json'))
    tok.model.save(OUT_DIR)
    with open(os.path.join(OUT_DIR, 'tokenizer.json'), encoding='utf-8') as f:
        data = json.load(f)
    for t in data.get('added_tokens', []):
        if t['content'] not in SPECIAL:
            t['special'] = False
    with open(os.path.join(OUT_DIR, 'tokenizer.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    added_decoder = {}
    for t in all_special:
        idx = tok.token_to_id(t)
        added_decoder[str(idx)] = {
            "content": t, "lstrip": False, "normalized": False, "rstrip": False,
            "single_word": False, "special": t in SPECIAL}
    # قالب گفت‌وگو از tokenizer_config پروژهٔ مرجع MiniMind گرفته شده (Apache-2.0)
    upstream_cfg = json.load(open('upstream/model/tokenizer_config.json', encoding='utf-8')) \
        if os.path.exists('upstream/model/tokenizer_config.json') else {}
    config = {
        "add_bos_token": False, "add_eos_token": False, "add_prefix_space": False,
        "added_tokens_decoder": added_decoder,
        "additional_special_tokens": [t for t in SPECIAL if t != "<|endoftext|>"],
        "bos_token": "<|im_start|>", "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>", "legacy": True, "model_max_length": 131072,
        "pad_token": "<|endoftext|>", "sp_model_kwargs": {},
        "spaces_between_special_tokens": False, "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>", "audio_token": "<|audio_pad|>", "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>", "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>", "audio_eos_token": "<|audio_end|>",
        "chat_template": upstream_cfg.get('chat_template'),
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    with open(os.path.join(OUT_DIR, 'tokenizer_config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print(f'done. vocab={tok.get_vocab_size()} -> {OUT_DIR}')

if __name__ == '__main__':
    main()
