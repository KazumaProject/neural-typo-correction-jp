#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class EditOp:
    start: int
    end: int
    replace_with: str

def apply_edit(text: str, edit: EditOp) -> str:
    if edit.start < 0 or edit.end < 0 or edit.start > edit.end or edit.end > len(text):
        raise ValueError(f"Invalid span: start={edit.start}, end={edit.end}, len={len(text)}")
    return text[:edit.start] + edit.replace_with + text[edit.end:]

def edit_from_dict(d: Dict[str, Any]) -> EditOp:
    return EditOp(start=int(d["start"]), end=int(d["end"]), replace_with=str(d.get("replace_with","")))

def main():
    import argparse, json, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--edit_json", required=True, help='JSON like {"start":1,"end":2,"replace_with":"X"}')
    args = ap.parse_args()
    try:
        d = json.loads(args.edit_json)
        out = apply_edit(args.text, edit_from_dict(d))
        sys.stdout.write(out + "\n")
    except Exception as e:
        sys.stderr.write(f"ERROR: {e}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
