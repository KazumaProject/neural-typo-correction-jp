#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoConfig

from apply_edit import apply_edit, edit_from_dict

@dataclass
class Row:
    src: str
    tgt: str
    post_text: str

class JsonlDataset(Dataset):
    def __init__(self, path: str):
        self.rows: List[Row] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                meta = obj.get("meta", {}) or {}
                self.rows.append(
                    Row(
                        src=obj["src"],
                        tgt=obj["tgt"],
                        post_text=meta.get("post_text", ""),
                    )
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

def collate(batch: List[Row], tok, max_src_len: int, max_tgt_len: int):
    srcs = [b.src for b in batch]
    tgts = [b.tgt for b in batch]

    # transformers 5.x 対応: as_target_tokenizer() は廃止
    enc = tok(
        srcs,
        text_target=tgts,
        padding=True,
        truncation=True,
        max_length=max_src_len,
        max_target_length=max_tgt_len,
        return_tensors="pt",
    )

    labels = enc["labels"]
    labels[labels == tok.pad_token_id] = -100
    enc["labels"] = labels

    # 評価用の生テキスト
    enc["tgt_texts"] = tgts
    enc["src_texts"] = srcs
    enc["post_texts"] = [b.post_text for b in batch]
    return enc

@torch.no_grad()
def evaluate(model, tok, dl, device, gen_len=96) -> Dict[str, float]:
    model.eval()
    total = 0
    json_ok = 0
    exact = 0
    apply_match = 0

    for batch in tqdm(dl, desc="eval", leave=False):
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=gen_len,
            num_beams=1,
            do_sample=False,
        )
        pred_texts = tok.batch_decode(gen, skip_special_tokens=True)

        for pred, tgt, src, post in zip(
            pred_texts,
            batch["tgt_texts"],
            batch["src_texts"],
            batch["post_texts"],
        ):
            total += 1
            ok = False
            pred_obj = None

            try:
                pred_obj = json.loads(pred.strip())
                ok = all(k in pred_obj for k in ["start", "end", "replace_with"])
            except Exception:
                if "{" in pred and "}" in pred:
                    cand = pred[pred.find("{") : pred.rfind("}") + 1]
                    try:
                        pred_obj = json.loads(cand)
                        ok = all(k in pred_obj for k in ["start", "end", "replace_with"])
                    except Exception:
                        ok = False

            if ok:
                json_ok += 1
                if pred.strip() == tgt.strip():
                    exact += 1

                # extract pre_text from src prompt
                pre_text = ""
                if "PRE: " in src and "\nEDIT_JSON:" in src:
                    pre_text = src.split("PRE: ", 1)[1].rsplit("\nEDIT_JSON:", 1)[0]

                try:
                    corrected = apply_edit(pre_text, edit_from_dict(pred_obj))
                    if post and corrected == post:
                        apply_match += 1
                except Exception:
                    pass

    return {
        "n": float(total),
        "json_ok": json_ok / max(total, 1),
        "exact_edit_json": exact / max(total, 1),
        "apply_match_post": apply_match / max(total, 1),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--model", default="google/mt5-small")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_src_len", type=int, default=256)
    ap.add_argument("--max_tgt_len", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--eval_every_steps", type=int, default=1000, help="0 disables mid-epoch eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    print(f"[device] {device}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    # warning を消したい場合の設定（学習の成否には無関係）
    cfg = AutoConfig.from_pretrained(args.model)
    cfg.tie_word_embeddings = False
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, config=cfg).to(device)

    train_ds = JsonlDataset(args.train_jsonl)
    valid_ds = JsonlDataset(args.valid_jsonl)
    print(f"[dataset] train={len(train_ds)} valid={len(valid_ds)}")

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda b: collate(b, tok, args.max_src_len, args.max_tgt_len),
    )
    valid_dl = DataLoader(
        valid_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate(b, tok, args.max_src_len, args.max_tgt_len),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    total_steps = args.epochs * math.ceil(len(train_dl) / max(args.grad_accum, 1))
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"[steps] total={total_steps} warmup={warmup_steps}")

    def lr_factor(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    global_step = 0
    model.train()
    opt.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        pbar = tqdm(train_dl, desc=f"train epoch {epoch+1}/{args.epochs}")
        for it, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / max(args.grad_accum, 1)
            loss.backward()

            if (it + 1) % args.grad_accum == 0:
                lr = args.lr * lr_factor(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

            pbar.set_postfix(loss=float(loss.detach().cpu()))

            if args.eval_every_steps and global_step and (global_step % args.eval_every_steps == 0):
                metrics = evaluate(model, tok, valid_dl, device)
                print("\n[eval]", json.dumps(metrics, ensure_ascii=False))
                ckpt_dir = os.path.join(args.out_dir, f"checkpoint_step{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                model.save_pretrained(ckpt_dir)
                tok.save_pretrained(ckpt_dir)
                model.train()

        metrics = evaluate(model, tok, valid_dl, device)
        print("\n[eval_epoch]", json.dumps(metrics, ensure_ascii=False))
        model.save_pretrained(args.out_dir)
        tok.save_pretrained(args.out_dir)

if __name__ == "__main__":
    main()
