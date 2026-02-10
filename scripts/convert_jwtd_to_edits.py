#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract edit operations (start/end/replace_with) from JWTD-like jsonl.

Input row must have: pre_text, post_text
Optional: diffs[0].category

We compute character-level diff alignment using difflib.SequenceMatcher and then merge
consecutive non-equal blocks into a single logical edit op.

Output jsonl rows:
{
  "pre_text": "...",
  "post_text": "...",
  "category": "...",
  "edits": [{"start":..,"end":..,"replace_with":"...","op":"replace|insert|delete"}]
}
"""
from __future__ import annotations
import argparse, json
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional
from tqdm import tqdm

def merged_edits(pre: str, post: str) -> List[Dict[str, Any]]:
    sm = SequenceMatcher(a=pre, b=post, autojunk=False)
    ops = sm.get_opcodes()

    merged = []
    cur = None  # [i1,i2,j1,j2]
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            if cur is not None:
                merged.append(cur)
                cur = None
            continue
        if cur is None:
            cur = [i1, i2, j1, j2]
        else:
            # merge consecutive non-equal pieces
            cur[1] = i2
            cur[3] = j2
    if cur is not None:
        merged.append(cur)

    out = []
    for i1, i2, j1, j2 in merged:
        rep = post[j1:j2]
        if i1 == i2 and rep != "":
            op = "insert"
        elif i1 != i2 and rep == "":
            op = "delete"
        else:
            op = "replace"
        out.append({"start": i1, "end": i2, "replace_with": rep, "op": op})
    return out

def get_category(row: Dict[str, Any]) -> Optional[str]:
    diffs = row.get("diffs")
    if isinstance(diffs, list) and diffs:
        c = diffs[0].get("category")
        if isinstance(c, str) and c:
            return c
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_edits", type=int, default=1, help="keep rows with <= max_edits merged edits (0 = no limit)")
    ap.add_argument("--skip_multi_edit", action="store_true", help="skip rows with != 1 edit (after merge)")
    ap.add_argument("--category_prefix", default="", help="keep only rows whose category startswith this prefix")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kept = 0
    skipped = 0
    with open(args.in_jsonl, "r", encoding="utf-8") as f, open(args.out_jsonl, "w", encoding="utf-8") as w:
        for line in tqdm(f, desc="convert"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                skipped += 1
                continue
            pre = row.get("pre_text")
            post = row.get("post_text")
            if not isinstance(pre, str) or not isinstance(post, str):
                skipped += 1
                continue

            cat = get_category(row)
            if args.category_prefix:
                if not (isinstance(cat, str) and cat.startswith(args.category_prefix)):
                    skipped += 1
                    continue

            edits = merged_edits(pre, post)

            if args.skip_multi_edit and len(edits) != 1:
                skipped += 1
                continue
            if args.max_edits != 0 and len(edits) > args.max_edits:
                skipped += 1
                continue

            out = {"pre_text": pre, "post_text": post, "category": cat, "edits": edits}
            w.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1
            if args.limit and kept >= args.limit:
                break

    print(json.dumps({"kept": kept, "skipped": skipped}, ensure_ascii=False))

if __name__ == "__main__":
    main()
