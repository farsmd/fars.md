# Run results — minimind-3 on CPU

- Date: 2026-11-30
- Hardware: shared cloud VM, 4 vCPU (1.5 cores effective), no GPU
- Stack: PyTorch 2.15.0+cpu, transformers 5.24.1
- Model: jingyaogong/minimind-3 — 63.9M parameters, weights 128 MB (safetensors)
- Load + generation: ~8–10 s per answer (120 new tokens, sampling 0.85 / 0.95)

## Sample outputs (unedited)

**ZH — 你有什么特长？** Coherent, structured self-introduction in Chinese
(the model's home turf — its training data is Chinese-first).

**ZH — 解释什么是机器学习** A mostly-correct structured explanation of ML
with headings and a supervised-learning section; some sentences drift.

**EN — What is machine learning?** Understandable English, correct opening,
then repetition ("subset of AI that involves training algorithms" twice)
and a nonsense heading ("Modeling and Bag of Learning").

**EN — Fibonacci function** Starts a correct iterative Python implementation
with a proper docstring — code structure is right at this scale.

**FA — هوش مصنوعی چیست؟** Gibberish: broken Arabic-script token salad.

**FA — سلام، تو کی هستی؟** Gibberish again.

## Conclusion

The 6,400-token vocabulary is Chinese/English only, so Persian input falls
apart at the tokenizer level — before the model even gets a chance. A Persian
experiment therefore starts with training a Persian tokenizer and a mini
pretrain, which is exactly what the upstream pipeline teaches. That is the
next step on the roadmap.
