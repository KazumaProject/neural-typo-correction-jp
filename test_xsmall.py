import json
import math
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL = "rinna/japanese-gpt2-xsmall"

def build_prompt(yomi: str) -> str:
    # 学習や推論のときもこの形式で固定するのがコツ
    return f"かな: {yomi}\n変換: "

@torch.no_grad()
def mean_logprob_of_completion(model, tokenizer, prompt: str, completion: str, device: str) -> float:
    """
    score = mean log P(completion_tokens | prompt)
    - 長さ正規化(平均)することで、短い候補が過剰に有利/不利になりにくくする
    """
    # prompt と prompt+completion をそれぞれ tokenize して境界を取る
    enc_p = tokenizer(prompt, return_tensors="pt")
    enc_pc = tokenizer(prompt + completion, return_tensors="pt")

    input_ids = enc_pc["input_ids"].to(device)

    # forward
    out = model(input_ids=input_ids)
    logits = out.logits  # [1, T, V]

    # 1つ先予測の logprob を計算
    # logits[:, t, :] は token[t] の次 token[t+1] を予測する
    logits = logits[:, :-1, :]          # [1, T-1, V]
    targets = input_ids[:, 1:]          # [1, T-1]
    logp = torch.log_softmax(logits, dim=-1)
    token_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, T-1]

    # completion 部分だけ切り出す
    # token_logp の index は「予測される token」の位置に対応するので、
    # promptの長さが p_len なら completion開始 token の logprob は (p_len-1) から始まる
    p_len = enc_p["input_ids"].shape[1]
    start = max(p_len - 1, 0)
    comp_logp = token_logp[0, start:]  # ここが completion 全tokenの logprob

    if comp_logp.numel() == 0:
        # completion が空 or tokenize で増えなかったケース
        return float("-inf")

    return float(comp_logp.mean().cpu())

def rerank_one(yomi: str, candidates: list[str], model, tokenizer, device: str):
    prompt = build_prompt(yomi)
    uniq = []
    seen = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq.append(c)

    scored = []
    for c in uniq:
        s = mean_logprob_of_completion(model, tokenizer, prompt, c, device)
        scored.append((c, s))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored, prompt

def main():
    # 入力（あなたが貼ってくれた形式）
    data = {"yomi":"かんじ","candidates":["精度が高い","制度が高い"]}

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    tokenizer.do_lower_case = True

    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.to(device).eval()

    scored, prompt = rerank_one(data["yomi"], data["candidates"], model, tokenizer, device)

    print("prompt:", repr(prompt))
    for cand, score in scored:
        print(f"{cand}\t{score:.6f}")

    # 並び替え結果だけ欲しい場合
    reordered = [c for c, _ in scored]
    print("reordered:", json.dumps(reordered, ensure_ascii=False))

if __name__ == "__main__":
    main()
