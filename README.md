# JWTD Edit Proposal MVP (span+replace) — end-to-end

This package turns JWTD (pre_text/post_text) into **edit-ops** and trains a **1-stage MVP** model that predicts:
- `start` (char index in pre_text)
- `end`   (char index in pre_text, exclusive)
- `replace_with` (string to insert/replace; empty string means deletion; start==end means insertion)

It also provides an inference CLI that outputs a JSON edit and the corrected text.

## Why MVP 1-stage first?
It's the shortest path to a testable system:
1) build dataset (pre/post -> edit op)
2) train a small seq2seq model (mT5-small etc.)
3) run `infer_cli.py` to get an edit suggestion
4) apply the edit to the original text

Later you can split into 2-stage (span detector + generator) using the same extracted edit ops.

---

## Quick start (your environment)

Assume you have:
- `jwtd_v2.0/train.jsonl`
- `jwtd_v2.0/test.jsonl`

### 1) Create edit-op dataset
```bash
python3 scripts/convert_jwtd_to_edits.py --in_jsonl jwtd_v2.0/train.jsonl --out_jsonl data/train_edits.jsonl --max_edits 1 --skip_multi_edit

python3 scripts/convert_jwtd_to_edits.py --in_jsonl jwtd_v2.0/test.jsonl  --out_jsonl data/valid_edits.jsonl --max_edits 1 --skip_multi_edit
```

Optional filtering (e.g. only kanji-conversion categories):
```bash
python3 scripts/convert_jwtd_to_edits.py --in_jsonl jwtd_v2.0/train.jsonl --out_jsonl data/train_edits.jsonl --max_edits 1 --skip_multi_edit --category_prefix kanji-conversion
```

### 2) Build MVP text2text dataset (prompt -> JSON edit)
```bash
python3 scripts/build_mvp_text2text_dataset.py --in_jsonl data/train_edits.jsonl --out_jsonl data/train_mvp.jsonl

python3 scripts/build_mvp_text2text_dataset.py --in_jsonl data/valid_edits.jsonl --out_jsonl data/valid_mvp.jsonl
```

### 3) Train
```bash
python3 train_mvp_t5_edits.py --train_jsonl data/train_mvp.jsonl --valid_jsonl data/valid_mvp.jsonl --model google/mt5-small --out_dir out_mvp --epochs 1 --batch 8 --lr 2e-4 --max_src_len 256 --max_tgt_len 64
```

### 4) Inference (IME-integration friendly)
```bash
python3 infer_cli.py --model_dir out_mvp --text "自然言語は、母語とする人々の存在を失うと使用されなり死語と呼ばれる。"
```

Output is JSON like:
```json
{
  "edit": {"start": 21, "end": 24, "replace_with": "されなく"},
  "corrected_text": "自然言語は、母語とする人々の存在を失うと使用されなくなり死語と呼ばれる。",
  "ok": true
}
```

---

## Notes / limitations
- This MVP keeps only samples whose pre/post difference can be represented as **a single merged edit op** (`--max_edits 1 --skip_multi_edit`).
  This covers many `kanji-conversion`, `substitution`, `insertion`, `deletion` cases.
- `transposition` often becomes multiple edits; you can include it later by allowing multiple edits or a dedicated transposition op.

---

## Requirements
See `requirements.txt`. This code avoids `Trainer` APIs that changed across versions and uses a small custom training loop.
