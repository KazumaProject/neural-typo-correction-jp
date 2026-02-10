#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test to validate the whole pipeline.

It will:
- build a tiny dataset (limit 200/50)
- train for 1 epoch (small)
- run inference on one example

Usage:
  python3 smoke_test.py
"""
import os, json, pathlib, subprocess

def sh(cmd: str):
    print("[cmd]", cmd)
    subprocess.check_call(cmd, shell=True)

def main():
    root = pathlib.Path(__file__).resolve().parent
    data = root / "data"
    data.mkdir(exist_ok=True)

    train_src = "jwtd_v2.0/train.jsonl"
    valid_src = "jwtd_v2.0/test.jsonl"
    if not os.path.exists(train_src):
        if os.path.exists("/mnt/data/test.jsonl"):
            train_src = "/mnt/data/test.jsonl"
            valid_src = "/mnt/data/test.jsonl"

    sh(f"python3 {root/'scripts/convert_jwtd_to_edits.py'} --in_jsonl {train_src} --out_jsonl {data/'train_edits.jsonl'} --max_edits 1 --skip_multi_edit --limit 200")
    sh(f"python3 {root/'scripts/convert_jwtd_to_edits.py'} --in_jsonl {valid_src} --out_jsonl {data/'valid_edits.jsonl'} --max_edits 1 --skip_multi_edit --limit 50")

    sh(f"python3 {root/'scripts/build_mvp_text2text_dataset.py'} --in_jsonl {data/'train_edits.jsonl'} --out_jsonl {data/'train_mvp.jsonl'}")
    sh(f"python3 {root/'scripts/build_mvp_text2text_dataset.py'} --in_jsonl {data/'valid_edits.jsonl'} --out_jsonl {data/'valid_mvp.jsonl'}")

    sh(f"python3 {root/'train_mvp_t5_edits.py'} --train_jsonl {data/'train_mvp.jsonl'} --valid_jsonl {data/'valid_mvp.jsonl'} --model google/mt5-small --out_dir {root/'out_smoke'} --epochs 1 --batch 4 --lr 2e-4 --eval_every_steps 0 --max_src_len 256 --max_tgt_len 64")

    ex = None
    with open(data/'valid_edits.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            ex = obj["pre_text"]
            break

    if ex:
        sh(f"python3 {root/'infer_cli.py'} --model_dir {root/'out_smoke'} --text "{ex}"")

if __name__ == "__main__":
    main()
