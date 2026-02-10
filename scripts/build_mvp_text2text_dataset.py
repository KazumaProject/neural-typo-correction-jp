#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build MVP text2text dataset (prompt -> JSON edit).

Input: jsonl from convert_jwtd_to_edits.py
Output: jsonl rows:
{
  "src": "...",
  "tgt": "{\"start\":..,\"end\":..,\"replace_with\":\"...\"}",
  "meta": {"category": "...", "post_text": "..."}
}
"""
from __future__ import annotations
import argparse, json
from tqdm import tqdm

def make_src(pre_text: str, category: str | None) -> str:
    cat = category if category else "unknown"
    return f"<CAT={cat}>\nPRE: {pre_text}\nEDIT_JSON:"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kept = 0
    skipped = 0
    with open(args.in_jsonl, "r", encoding="utf-8") as f, open(args.out_jsonl, "w", encoding="utf-8") as w:
        for line in tqdm(f, desc="build_mvp"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pre = row["pre_text"]
            post = row["post_text"]
            cat = row.get("category")
            edits = row.get("edits", [])
            if not edits:
                skipped += 1
                continue
            for e in edits:
                tgt_obj = {"start": int(e["start"]), "end": int(e["end"]), "replace_with": str(e.get("replace_with",""))}
                out = {
                    "src": make_src(pre, cat),
                    "tgt": json.dumps(tgt_obj, ensure_ascii=False),
                    "meta": {"category": cat, "post_text": post},
                }
                w.write(json.dumps(out, ensure_ascii=False) + "\n")
                kept += 1
                if args.limit and kept >= args.limit:
                    break
            if args.limit and kept >= args.limit:
                break

    print(json.dumps({"kept": kept, "skipped": skipped}, ensure_ascii=False))

if __name__ == "__main__":
    main()
