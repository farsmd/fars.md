#!/usr/bin/env python3
"""fars.md — مرحلهٔ ۴ (داده): ساخت دادهٔ SFT فارسی برای دستورپذیر کردن مدل.

Builds data/sft_v1.jsonl (~35k examples) in the upstream MiniMind SFT
format: one JSON object per line, {"conversations": [{"role", "content"},
...]}, with NO system messages baked in — train_sft_fa.py injects a
Persian system prompt into ~20% of examples at load time, from the pool
below (also written to data/sft_system_prompts.json for the trainer).

Sources (all public HF datasets; counts are targets, actuals are printed):
  * mshojaei77/persian-gk        — ALL ~5,897 multi-turn conversations.
    NOTE: the field is `messages`, not `conversations`, and every original
    system prompt is English / persona-loaded, so system messages are
    stripped entirely (our Persian pool replaces them at training time).
  * CohereLabs/aya_dataset       — language_code == 'pes', ~9,000 sampled,
    human annotations (annotation_type original-/re-annotations) preferred.
  * PNLPhub/FarsInstruct         — ~10,000 sampled across the QA /
    summarization / reading-comprehension configs (persian_qa, pn_sum,
    wiki_sum, p3_qa_translated, parsinlu_multiple_choice); translation
    configs (parsinlu_en_fa, parsinlu_fa_en) capped at 2,000 total.
    All configs share one schema: inputs / outputs.
  * sinarashidi/alpaca-persian   — ~5,000 sampled. NOTE: the dataset is a
    single `text` field in "### Human: ... ### Assistant: ..." format, so
    pairs are parsed out of it; rows whose answer is mostly English are
    dropped (untranslated leftovers).
  * synthetic wiki QA            — ~5,000 generated Q/A pairs from Persian
    Wikipedia article leads: «X چیست؟» / «X کجاست؟» / «X کیست؟» /
    «دربارهٔ X توضیح بده», answer = first <=3 sentences of the lead.
    NOTE: data/fa_corpus_clean.txt has no article boundaries or titles
    (extract_fa.py wrote it flat), so titles+leads are re-read from the
    original dump data/fawiki.xml.bz2 — the same source the corpus was
    extracted from — with strict quality filters (title must appear in
    the first sentence, length bounds, no disambiguation/list pages).

Output data/ is gitignored: the JSONL stays out of git, like the corpus.
"""
import argparse, bz2, hashlib, json, os, random, re, sys, time
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, 'model'))

# Persian system prompts: NOT baked into the JSONL. train_sft_fa.py loads
# this pool (from the sidecar JSON written next to the output) and injects
# one into ~20% of examples that do not already carry a system message.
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

FA_CHARS = re.compile(r'[\u0600-\u06FF]')


def resolve_path(p):
    """Accept paths relative to the CWD, this script's dir, or the lab root."""
    for cand in (p, os.path.join(_HERE, p), os.path.join(_HERE, '..', p)):
        if os.path.exists(cand):
            return cand
    return p


def clean_text(s):
    if s is None:
        return ''
    s = str(s).replace('\r\n', '\n').strip()
    s = re.sub(r'[ \t]+', ' ', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()


def fa_letter_ratio(s):
    """Share of Persian-script letters among all letters in s."""
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    fa = sum(1 for c in letters if '\u0600' <= c <= '\u06FF')
    return fa / len(letters)


def valid_pair(user, assistant, max_user=12000, max_assistant=6000):
    return (2 <= len(user) <= max_user and 2 <= len(assistant) <= max_assistant)


def conv(user, assistant):
    return {'conversations': [
        {'role': 'user', 'content': user},
        {'role': 'assistant', 'content': assistant},
    ]}


def load_with_retry(fn, tries=4):
    """HF hub rate limits (429) are common on this VM's shared egress IP."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - report and retry anything hub-side
            last = e
            wait = 45 * (i + 1)
            print(f'  load failed ({type(e).__name__}: {str(e)[:120]}); '
                  f'retry {i + 1}/{tries} in {wait}s', flush=True)
            time.sleep(wait)
    raise last


def stream_sample(stream, cap, scan_limit, rng):
    """Reservoir-sample up to `cap` rows from a (possibly huge) stream."""
    reservoir = []
    seen = 0
    for row in stream:
        seen += 1
        if len(reservoir) < cap:
            reservoir.append(row)
        else:
            j = rng.randint(0, seen - 1)
            if j < cap:
                reservoir[j] = row
        if seen >= scan_limit:
            break
    return reservoir, seen


# --- source 1: persian-gk (multi-turn, system prompts stripped) ---

def source_persian_gk():
    from datasets import load_dataset
    ds = load_with_retry(lambda: load_dataset('mshojaei77/persian-gk', split='train'))
    out = []
    for row in ds:
        msgs = []
        for m in row['messages']:
            if m['role'] == 'system':
                continue  # English / persona-loaded: dropped on purpose
            content = clean_text(m['content'])
            if content:
                msgs.append({'role': m['role'], 'content': content})
        if (len(msgs) >= 2 and msgs[0]['role'] == 'user'
                and msgs[-1]['role'] == 'assistant'
                and all(m['role'] in ('user', 'assistant') for m in msgs)):
            out.append({'conversations': msgs})
    return out


# --- source 2: CohereLabs/aya_dataset, Persian rows ---

def source_aya(cap, rng):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    # Download the single train parquet once and filter locally: streaming
    # the whole split through the hub API is slower and hits rate limits.
    path = load_with_retry(lambda: hf_hub_download(
        'CohereLabs/aya_dataset', 'data/train-00000-of-00001.parquet',
        repo_type='dataset'))
    ds = load_dataset('parquet', data_files=path, split='train')
    human, other = [], []
    for row in ds:
        if row['language_code'] != 'pes':
            continue
        user, assistant = clean_text(row['inputs']), clean_text(row['targets'])
        if not valid_pair(user, assistant):
            continue
        if row.get('annotation_type') in ('original-annotations', 're-annotations'):
            human.append(conv(user, assistant))
        else:
            other.append(conv(user, assistant))
    print(f'  aya pes rows: human={len(human)} other={len(other)}', flush=True)
    rng.shuffle(human)
    rng.shuffle(other)
    return (human + other)[:cap]


# --- source 3: PNLPhub/FarsInstruct (inputs/outputs in every config) ---

FARSINSTRUCT_PLAN = [
    # (config, cap) — QA / summarization / reading comprehension
    ('persian_qa', 3500),
    ('pn_sum', 2000),
    ('wiki_sum', 1500),
    ('p3_qa_translated', 500),
    ('parsinlu_multiple_choice', 500),
    # translation, capped at 2,000 across both directions (see below)
    ('parsinlu_en_fa', 1200),
    ('parsinlu_fa_en', 800),
]


def source_farsinstruct(rng):
    from datasets import load_dataset
    out = []
    for cfg, cap in FARSINSTRUCT_PLAN:
        stream = load_with_retry(lambda c=cfg: load_dataset(
            'PNLPhub/FarsInstruct', c, split='train', streaming=True))
        rows, seen = stream_sample(stream, cap, max(cap * 8, 20000), rng)
        kept = 0
        for row in rows:
            user, assistant = clean_text(row['inputs']), clean_text(row['outputs'])
            if valid_pair(user, assistant):
                out.append(conv(user, assistant))
                kept += 1
        print(f'  farsinstruct/{cfg}: scanned={seen} sampled={len(rows)} kept={kept}',
              flush=True)
    return out


# --- source 4: sinarashidi/alpaca-persian (single `text` field) ---

ALPACA_RE = re.compile(r'### Human:\s*(.*?)\s*### Assistant:\s*(.*)', re.S)


def source_alpaca(cap, rng):
    from huggingface_hub import hf_hub_download
    path = load_with_retry(lambda: hf_hub_download(
        'sinarashidi/alpaca-persian', 'data.jsonl', repo_type='dataset'))
    pool = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            text = json.loads(line).get('text', '')
            m = ALPACA_RE.search(text)
            if not m:
                continue
            user, assistant = clean_text(m.group(1)), clean_text(m.group(2))
            if not valid_pair(user, assistant):
                continue
            # drop untranslated leftovers: answer must be mostly Persian
            if fa_letter_ratio(assistant) < 0.5:
                continue
            pool.append(conv(user, assistant))
    print(f'  alpaca-persian: parsed+filtered pool={len(pool)}', flush=True)
    rng.shuffle(pool)
    return pool[:cap]


# --- source 5: synthetic QA from Persian Wikipedia leads ---

# clean() copied from extract_fa.py (same repo): strips wiki markup.
def wiki_clean(text):
    if not text:
        return ''
    text = re.sub(r'<ref[^>]*>.*?</ref>', ' ', text, flags=re.S)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\{\{[^{}]*(?:\{\{[^{}]*\}\}[^{}]*)*\}\}', ' ', text)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[https?://\S+(?:\s+([^\]]*))?\]', r'\1', text)
    text = re.sub(r"'{2,3}", '', text)
    text = re.sub(r'^=+\s*(.*?)\s*=+$', r'\1', text, flags=re.M)
    text = re.sub(r'^\*+\s*', '', text, flags=re.M)
    text = re.sub(r'\[\[(?:رده|پرونده|تصویر):[^\]]*\]\]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text


def norm_fa(s):
    """Normalize for containment checks: unify ي/ك, drop ZWNJ and spaces."""
    s = s.replace('\u200c', '').replace('ي', 'ی').replace('ك', 'ک')
    return re.sub(r'\s+', '', s)


SENT_SPLIT = re.compile(r'(?<=[.!؟])\s+')
PERSON_RE = re.compile(r'(زادهٔ|\(زاده|متولد|درگذشت|درگذشتهٔ|شاعر|نویسنده|بازیگر|'
                       r'خواننده|فیلسوف|دانشمند|ریاضی‌دان|سیاستمدار|سیاست‌مدار|'
                       r'ورزشکار|فوتبالیست|کارگردان|نقاش|معمار|پزشک|مخترع)')
LOC_RE = re.compile(r'(شهری در|شهری است|روستایی در|بخشی از|شهرستان|پایتخت|'
                    r'جزیره‌ای در|رودخانه‌ای|کوهی در|در استان|واقع در|دهستانی)')


def wiki_qa_from_page(title, raw_text):
    """Return one synthetic Q/A example for a page, or None if it fails QC."""
    if not title or ':' in title or len(title) > 60:
        return None
    if 'ابهام‌زدایی' in title or title.startswith('فهرست'):
        return None
    if not raw_text or raw_text.lstrip().startswith(('#تغییرمسیر', '#REDIRECT')):
        return None
    body = wiki_clean(raw_text)
    lead_lines = []
    total = 0
    for line in body.split('\n'):
        line = line.strip()
        if len(line) < 60 or line.startswith('|') or ' = ' in line[:40]:
            continue  # infobox junk / fragments
        lead_lines.append(line)
        total += len(line)
        if total >= 500 or len(lead_lines) >= 3:
            break
    if not lead_lines:
        return None
    lead = ' '.join(lead_lines)
    sentences = [s.strip() for s in SENT_SPLIT.split(lead) if len(s.strip()) >= 30]
    if not sentences:
        return None
    first = sentences[0]
    # strict: the article title must appear in the first sentence
    if norm_fa(title) not in norm_fa(first):
        return None
    answer = ' '.join(sentences[:3])
    if not (100 <= len(answer) <= 700) or fa_letter_ratio(answer) < 0.6:
        return None
    if PERSON_RE.search(first):
        question = f'{title} کیست؟'
    elif LOC_RE.search(first):
        question = f'{title} کجاست؟'
    elif ' است' in first or 'است.' in first:
        question = f'{title} چیست؟'
    else:
        question = f'دربارهٔ {title} توضیح بده'
    return conv(question, answer)


def source_wiki_qa(dump_path, cap, max_pages=600_000):
    NS = '{http://www.mediawiki.org/xml/export-0.11/}'
    out, seen_titles = [], set()
    pages = 0
    with bz2.open(dump_path, 'rt', encoding='utf-8', errors='ignore') as f:
        context = ET.iterparse(f, events=('end',))
        title = ns = None
        for _event, elem in context:
            tag = elem.tag.replace(NS, '')
            if tag == 'title':
                title = elem.text or ''
            elif tag == 'ns':
                ns = elem.text
            elif tag == 'text':
                if ns == '0' and title and title not in seen_titles:
                    ex = wiki_qa_from_page(title, elem.text)
                    if ex:
                        seen_titles.add(title)
                        out.append(ex)
                pages += 1
                if pages % 50000 == 0:
                    print(f'  wiki scan: pages={pages} kept={len(out)}', flush=True)
                if len(out) >= cap or pages >= max_pages:
                    break
            if tag in ('page', 'revision', 'text', 'title', 'ns'):
                elem.clear()
    print(f'  wiki QA: pages scanned={pages} kept={len(out)}', flush=True)
    return out


# --- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/sft_v1.jsonl')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tokenizer', default='tokenizer-fa')
    ap.add_argument('--dump', default='data/fawiki.xml.bz2')
    ap.add_argument('--gk-cap', type=int, default=100000, help='persian-gk: take all')
    ap.add_argument('--aya-cap', type=int, default=9000)
    ap.add_argument('--alpaca-cap', type=int, default=5000)
    ap.add_argument('--wiki-cap', type=int, default=5000)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    sources = []  # (name, [examples])
    t0 = time.time()

    print('== persian-gk ==', flush=True)
    gk = source_persian_gk()
    sources.append(('persian-gk', gk[:args.gk_cap]))
    print(f'persian-gk: {len(sources[-1][1])}', flush=True)

    print('== aya_dataset (pes) ==', flush=True)
    sources.append(('aya', source_aya(args.aya_cap, rng)))
    print(f'aya: {len(sources[-1][1])}', flush=True)

    print('== FarsInstruct ==', flush=True)
    sources.append(('farsinstruct', source_farsinstruct(rng)))
    print(f'farsinstruct: {len(sources[-1][1])}', flush=True)

    print('== alpaca-persian ==', flush=True)
    sources.append(('alpaca-persian', source_alpaca(args.alpaca_cap, rng)))
    print(f'alpaca-persian: {len(sources[-1][1])}', flush=True)

    print('== synthetic wiki QA ==', flush=True)
    sources.append(('wiki-qa', source_wiki_qa(resolve_path(args.dump), args.wiki_cap)))
    print(f'wiki-qa: {len(sources[-1][1])}', flush=True)

    # global exact-dup removal on (first user msg, last assistant msg)
    seen, all_examples, per_source = set(), [], {}
    for name, examples in sources:
        kept = 0
        for ex in examples:
            convs = ex['conversations']
            users = [m['content'] for m in convs if m['role'] == 'user']
            lasts = [m['content'] for m in convs if m['role'] == 'assistant']
            if not users or not lasts:
                continue
            key = hashlib.sha1((users[0] + '\x00' + lasts[-1]).encode('utf-8')).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            all_examples.append(ex)
            kept += 1
        per_source[name] = kept
    rng.shuffle(all_examples)

    out_path = args.out
    # If the CWD has no such parent dir but the lab root does, write there.
    if not os.path.isdir(os.path.dirname(out_path) or '.') and \
            os.path.isdir(os.path.join(_HERE, '..', 'data')):
        out_path = os.path.join(_HERE, '..', args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')
    sidecar = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                           'sft_system_prompts.json')
    with open(sidecar, 'w', encoding='utf-8') as f:
        json.dump(PERSIAN_SYSTEM_PROMPTS, f, ensure_ascii=False, indent=1)
    print(f'wrote {len(all_examples):,} examples -> {out_path} '
          f'({time.time() - t0:.0f}s)', flush=True)
    print('per-source (after dedup):', per_source, flush=True)

    # token-length stats with the real tokenizer + chat template
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_path(args.tokenizer))
    texts = [tok.apply_chat_template(ex['conversations'], tokenize=False,
                                     add_generation_prompt=False)
             for ex in all_examples]
    lengths = []
    for i in range(0, len(texts), 1000):
        enc = tok(texts[i:i + 1000], add_special_tokens=False)['input_ids']
        lengths.extend(len(e) for e in enc)
    import numpy as np
    arr = np.array(lengths)
    stats = {
        'total': int(len(arr)),
        'mean': float(arr.mean()),
        'p50': float(np.percentile(arr, 50)),
        'p95': float(np.percentile(arr, 95)),
        'max': int(arr.max()),
        'over_768': float((arr > 768).mean()),
        'over_1024': float((arr > 1024).mean()),
        'per_source': per_source,
    }
    print('token stats:', json.dumps(stats, ensure_ascii=False), flush=True)
    stats_path = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                              'sft_v1.stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
