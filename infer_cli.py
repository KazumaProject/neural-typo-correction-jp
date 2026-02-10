#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, re, sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from apply_edit import apply_edit, edit_from_dict

def build_src(text: str, category: str | None) -> str:
    cat = category if category else "unknown"
    return f"<CAT={cat}>\nPRE: {text}\nEDIT_JSON:"

def parse_edit(pred: str):
    pred = pred.strip()
    if not pred:
        return None
    cand = pred
    if "{" in pred and "}" in pred:
        cand = pred[pred.find("{"): pred.rfind("}")+1]
    try:
        obj = json.loads(cand)
        if all(k in obj for k in ["start","end","replace_with"]):
            return {"start": int(obj["start"]), "end": int(obj["end"]), "replace_with": str(obj["replace_with"])}
    except Exception:
        pass
    m = re.search(r"(\d+)\s+(\d+)\s+(.*)", pred)
    if m:
        return {"start": int(m.group(1)), "end": int(m.group(2)), "replace_with": m.group(3)}
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--category", default="")
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--beam", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(device)
    model.eval()

    src = build_src(args.text, args.category or None)
    enc = tok(src, return_tensors="pt", truncation=True, max_length=512).to(device)

    gen = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        num_beams=max(1, args.beam),
        do_sample=False,
    )
    pred = tok.decode(gen[0], skip_special_tokens=True)

    edit = parse_edit(pred)
    if edit is None:
        sys.stdout.write(json.dumps({"ok": False, "error": "failed_to_parse_edit", "raw": pred}, ensure_ascii=False) + "\n")
        return

    try:
        corrected = apply_edit(args.text, edit_from_dict(edit))
    except Exception as e:
        sys.stdout.write(json.dumps({"ok": False, "error": f"apply_failed: {e}", "edit": edit, "raw": pred}, ensure_ascii=False) + "\n")
        return

    sys.stdout.write(json.dumps({"ok": True, "edit": edit, "corrected_text": corrected, "raw": pred}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
