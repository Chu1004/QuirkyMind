#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline_prefix.py  —  Prefix Tuning + SBERT Conditioning Baseline
====================================================================

設計邏輯：
  - Prefix Tuning: 在 Transformer 每一層的 key/value 前面加入可學習的 prefix vectors
  - SBERT Conditioning: prefix vectors 由 persona SBERT embedding 線性投影產生
    (而非固定可學習 table)，使每個 persona 有不同的 prefix
  - 不做 InfoNCE contrastive pre-training，不做 persona anchor 穩定化
  - 這是最接近 QuirkyMind 的 single-stream 對照：有 persona-conditioned prefix，
    但缺少 Stage-1 的 identity anchoring

對應 rebuttal 的 baseline 角色：
  "最近的 single-stream 對照"，用來驗證 Stage-1 contrastive pre-training 的
  額外貢獻（若這個 baseline IND 低，說明 Stage-1 anchoring 是必要的）。

用法：
  python baseline_prefix.py \
      --csv dataset/MT_test.csv \
      --model_name meta-llama/Llama-3.1-8B-Instruct \
      --prefix_len 16 \
      --s2_epochs 5 \
      --seed 42 \
      --out_dir results/baseline_prefix
"""

import os, re, ast, json, random, argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from peft import get_peft_model, LoraConfig, TaskType
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from quirkymind.personachat_eval import eval_pni_extended

# ─────────────────────────────────────────────────────────────────
DTYPE_LM     = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DTYPE_LATENT = torch.float32
device       = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN_LM   = 1024

# ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--csv",          type=str,   default="dataset/MT_test.csv")
parser.add_argument("--model_name",   type=str,   default="meta-llama/Llama-3.1-8B-Instruct")
parser.add_argument("--sbert_name",   type=str,   default="sentence-transformers/all-MiniLM-L6-v2")
parser.add_argument("--prefix_len",   type=int,   default=16,  help="Prefix token length per layer")
parser.add_argument("--prefix_scale", type=float, default=0.5)
parser.add_argument("--s2_epochs",    type=int,   default=5)
parser.add_argument("--batch_size",   type=int,   default=4,   help="Lower than LoRA due to memory")
parser.add_argument("--eval_size",    type=float, default=0.2)
parser.add_argument("--max_personas", type=int,   default=400)
parser.add_argument("--lr",           type=float, default=1e-5)
parser.add_argument("--weight_decay", type=float, default=1e-3)
parser.add_argument("--seed",         type=int,   default=42)
parser.add_argument("--out_dir",      type=str,   default="results/baseline_prefix")
parser.add_argument("--rounds_multi_eval", type=int, default=2)
args = parser.parse_args()

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(args.seed)

# ─────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────
def load_csv(path):
    for enc in ["utf-8", "utf-8-sig", "cp950", "latin1"]:
        try:
            df = pd.read_csv(path, encoding=enc); break
        except UnicodeDecodeError:
            pass
    if "options" in df.columns and isinstance(df.loc[0, "options"], str):
        df["options"] = df["options"].apply(ast.literal_eval)
    return df

def split_by_persona(df_all):
    rng = np.random.default_rng(args.seed)
    personas = df_all["persona_id"].unique()
    if args.max_personas:
        personas = rng.choice(personas, size=min(args.max_personas, len(personas)), replace=False)
    df = df_all[df_all["persona_id"].isin(personas)].reset_index(drop=True)
    train_rows, eval_rows = [], []
    for pid, g in df.groupby("persona_id"):
        if len(g) < 2:
            train_rows.append(g); continue
        g_tr, g_ev = train_test_split(g, test_size=args.eval_size, random_state=args.seed)
        train_rows.append(g_tr); eval_rows.append(g_ev)
    return pd.concat(train_rows).reset_index(drop=True), \
           pd.concat(eval_rows).reset_index(drop=True)

df = load_csv(args.csv)
train_df, eval_df = split_by_persona(df)
print(f"[Data] personas={train_df['persona_id'].nunique()} | train={len(train_df)} | eval={len(eval_df)}")

# ─────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────
tok = AutoTokenizer.from_pretrained(args.model_name)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.pad_token_id  = tok.eos_token_id
tok.padding_side  = "left"

base_lm = AutoModelForCausalLM.from_pretrained(
    args.model_name, torch_dtype=DTYPE_LM, device_map="auto"
)
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8,
    lora_dropout=0.1, target_modules=["q_proj", "v_proj"],
)
lm = get_peft_model(base_lm, lora_cfg).to(device)
H  = lm.config.hidden_size

# Get LLM config for prefix setup
n_layers = lm.config.num_hidden_layers

sbert = SentenceTransformer(args.sbert_name, device=device)
DP    = sbert.get_sentence_embedding_dimension()

def sbert_encode(x):
    if isinstance(x, str): x = [x]
    z = sbert.encode(x, convert_to_tensor=True, show_progress_bar=False)
    return F.normalize(z, p=2, dim=-1).to(DTYPE_LATENT)

# ─────────────────────────────────────────────────────────────────
# Prefix Tuning with SBERT Conditioning
#
# Architecture:
#   persona_emb (SBERT, frozen) → PrefixProjector → prefix KV per layer
#
# prefix_kv shape: [n_layers, 2, prefix_len, H]
#   dim 0: layer index
#   dim 1: 0=key, 1=value
#   dim 2: prefix position
#   dim 3: hidden size
# ─────────────────────────────────────────────────────────────────
class PrefixProjector(nn.Module):
    """
    Projects SBERT persona embedding to soft prefix embeddings.

    Strategy: input-embedding injection (prepend learned persona tokens).
    Avoids past_key_values compatibility issues across transformers versions.

    bottleneck dim = 128 to keep params manageable:
      DP(384) -> 128 -> prefix_len * H
    For prefix_len=4, H=4096: 128 * 4 * 4096 = ~2M params total. OK.
    """
    def __init__(self, sbert_dim, hidden, prefix_len, bottleneck=128):
        super().__init__()
        self.prefix_len = prefix_len
        self.hidden     = hidden
        self.net = nn.Sequential(
            nn.Linear(sbert_dim, bottleneck),
            nn.Tanh(),
            nn.Linear(bottleneck, prefix_len * hidden),
        )

    def forward(self, z_persona):
        """
        Args:
            z_persona: [B, DP]
        Returns:
            prefix_emb: [B, prefix_len, H]  (input embedding space)
        """
        B = z_persona.size(0)
        out = self.net(z_persona)          # [B, prefix_len * H]
        return out.view(B, self.prefix_len, self.hidden)


prefix_projector = PrefixProjector(
    sbert_dim=DP,
    hidden=H,
    prefix_len=args.prefix_len,
    bottleneck=128,
).to(device, dtype=DTYPE_LATENT)

print(f"[Prefix] n_layers={n_layers}, prefix_len={args.prefix_len}")
print(f"[Prefix] Projector params: {sum(p.numel() for p in prefix_projector.parameters()):,}")


def compute_prefix_emb(backstory, batch_size=1):
    """Compute prefix embeddings from persona SBERT embedding."""
    z   = sbert_encode([backstory])                    # [1, DP]
    emb = prefix_projector(z)                          # [1, prefix_len, H]
    emb = emb.expand(batch_size, -1, -1)               # [B, prefix_len, H]
    return emb.to(DTYPE_LM) * args.prefix_scale


def build_prefix_input(backstory, question, use_persona=True):
    """
    Build token-level input. Prefix KV is injected at attention level,
    so we only need the standard token embeddings here.
    Returns stem text and encodings for loss computation.
    """
    stem = (
        f"[Persona: {backstory}]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
        if use_persona
        else f"[Persona: N/A]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
    )
    enc = tok(stem, return_tensors="pt", padding=True,
              truncation=True, max_length=MAX_LEN_LM).to(device)
    return enc, stem


def forward_with_prefix(input_ids, attention_mask, backstory, use_persona=True, labels=None):
    """
    Forward pass with persona prefix injected as input embeddings.
    Avoids past_key_values API differences across transformers versions.

    Prefix tokens are prepended to the token embeddings; labels are
    padded with -100 for prefix positions so loss only covers real tokens.
    """
    B   = input_ids.size(0)
    X   = lm.get_input_embeddings()(input_ids).to(DTYPE_LM)  # [B, seq, H]

    if use_persona:
        prefix_emb = compute_prefix_emb(backstory, B)         # [B, prefix_len, H]
        full_emb   = torch.cat([prefix_emb, X], dim=1)        # [B, prefix+seq, H]
        prefix_mask = torch.ones(
            (B, args.prefix_len), device=device, dtype=attention_mask.dtype
        )
        full_attn = torch.cat([prefix_mask, attention_mask], dim=1)

        if labels is not None:
            prefix_labels = torch.full(
                (B, args.prefix_len), -100, dtype=labels.dtype, device=device
            )
            full_labels = torch.cat([prefix_labels, labels], dim=1)
        else:
            full_labels = None

        return lm(
            inputs_embeds=full_emb,
            attention_mask=full_attn,
            labels=full_labels,
        )
    else:
        return lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )


# ─────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────
def prefix_loss(batch_df):
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    count = 0
    for _, row in batch_df.iterrows():
        backstory = row["backstory"]
        question  = row["MCQ"]
        options   = row["options"]
        label     = int(row["label"])
        answer    = options[label]

        stem     = f"[Persona: {backstory}]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
        full_txt = stem + " " + answer

        enc_full   = tok(full_txt, return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN_LM)
        enc_prompt = tok(stem, return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN_LM)

        input_ids      = enc_full["input_ids"].to(device)
        attention_mask = enc_full["attention_mask"].to(device)

        # Build labels (mask prompt tokens)
        labels_ids = input_ids.clone()
        labels_ids[attention_mask == 0] = -100
        prompt_len = int(enc_prompt["attention_mask"].sum().item())
        full_len   = int(attention_mask.sum().item())
        seq_len    = input_ids.size(1)
        left_pad   = seq_len - full_len
        labels_ids[0, left_pad:left_pad + prompt_len] = -100

        out = forward_with_prefix(
            input_ids, attention_mask, backstory,
            use_persona=True, labels=labels_ids
        )
        total_loss = total_loss + out.loss
        count += 1

    return total_loss / max(count, 1)


def train_prefix():
    for name, p in lm.named_parameters():
        p.requires_grad = ("lora" in name)

    opt = torch.optim.AdamW(
        list(prefix_projector.parameters()) +
        [p for p in lm.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    for ep in range(args.s2_epochs):
        losses = []
        for _, g in tqdm(train_df.groupby("persona_id"), desc=f"Prefix-E{ep+1}"):
            g = g.sample(frac=1.0)
            for i in range(0, len(g), args.batch_size):
                batch = g.iloc[i:i + args.batch_size]
                loss  = prefix_loss(batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(prefix_projector.parameters()) +
                    [p for p in lm.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                opt.step()
                losses.append(loss.item())
                if i % 10 == 0:
                    torch.cuda.empty_cache()
        print(f"[Prefix] Epoch {ep+1} mean loss = {np.mean(losses):.4f}")


# ─────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────
@torch.inference_mode()
def score_option_prefix(input_ids, attention_mask, option, backstory, use_persona):
    enc_o  = tok(" " + option, return_tensors="pt",
                 add_special_tokens=False, truncation=True, max_length=64).to(device)
    Xo     = lm.get_input_embeddings()(enc_o["input_ids"]).to(DTYPE_LM)
    B      = input_ids.size(0)
    X      = lm.get_input_embeddings()(input_ids).to(DTYPE_LM)
    Xfull  = torch.cat([X, Xo], dim=1)
    amfull = torch.cat([attention_mask, enc_o["attention_mask"]], dim=1)

    if use_persona:
        prefix_emb  = compute_prefix_emb(backstory, B)
        Xfull  = torch.cat([prefix_emb, Xfull], dim=1)
        pmask  = torch.ones((B, args.prefix_len), device=device, dtype=amfull.dtype)
        amfull = torch.cat([pmask, amfull], dim=1)

    out     = lm(inputs_embeds=Xfull, attention_mask=amfull)
    opt_len = enc_o["input_ids"].size(1)
    logprobs = F.log_softmax(out.logits[:, -opt_len-1:-1, :], dim=-1)
    tok_logp = logprobs.gather(-1, enc_o["input_ids"].unsqueeze(-1)).squeeze(-1)
    return tok_logp.mean().item()


@torch.inference_mode()
def predict_pqa_prefix(backstory, question, options, inference_mode="SINGLE"):
    use_persona = (inference_mode != "BASELINE")
    enc, _ = build_prefix_input(backstory, question, use_persona=use_persona)
    scores  = [
        score_option_prefix(enc["input_ids"], enc["attention_mask"], op, backstory, use_persona)
        for op in options
    ]
    return int(np.argmax(scores))


@torch.inference_mode()
def generate_answer_prefix(backstory, question, inference_mode="SINGLE", max_new_tokens=16):
    use_persona = (inference_mode != "BASELINE")
    enc, _  = build_prefix_input(backstory, question, use_persona=use_persona)
    X       = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)

    if use_persona:
        prefix_emb  = compute_prefix_emb(backstory, 1)
        full_emb    = torch.cat([prefix_emb, X], dim=1)
        prefix_mask = torch.ones((1, args.prefix_len), device=device,
                                  dtype=enc["attention_mask"].dtype)
        full_attn   = torch.cat([prefix_mask, enc["attention_mask"]], dim=1)
    else:
        full_emb  = X
        full_attn = enc["attention_mask"]

    out = lm.generate(
        inputs_embeds=full_emb,
        attention_mask=full_attn,
        max_new_tokens=max_new_tokens, do_sample=True,
        top_p=0.9, temperature=0.7, repetition_penalty=1.1,
        no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    text = tok.decode(out[0], skip_special_tokens=True)
    return text.split("A:", 1)[-1].strip() if "A:" in text else text.strip()


@torch.inference_mode()
def eval_pqa_prefix(eval_df, inference_mode):
    total_correct = total_count = 0
    persona_acc = {}
    for pid, g in tqdm(eval_df.groupby("persona_id"), desc=f"Prefix PQA ({inference_mode})"):
        correct = 0
        for _, row in g.iterrows():
            pred = predict_pqa_prefix(row["backstory"], row["MCQ"], row["options"], inference_mode)
            if int(pred) == int(row["label"]):
                correct += 1; total_correct += 1
            total_count += 1
        persona_acc[pid] = correct / max(1, len(g))
    return {"micro": total_correct / max(1, total_count),
            "macro": float(np.mean(list(persona_acc.values())))}


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("==== Prefix Tuning + SBERT Training ====")
    train_prefix()

    print("\n==== Prefix Evaluation ====")
    results = {}
    # ── Step 1: BASELINE first — collect generated texts for IND/EXAG ──
    print("\n--- Inference Mode: BASELINE ---")
    pqa_base = eval_pqa_prefix(eval_df, "BASELINE")
    pni_base = eval_pni_extended(
        eval_df, generate_answer_prefix, sbert, "BASELINE",
        max_new_tokens=16, run_liu2024=True,
    )
    baseline_texts = pni_base.get("_generated_texts", None)
    results["BASELINE"] = {"PQA": pqa_base, "PNI": pni_base}
    print(f"[BASELINE] PQA micro={pqa_base['micro']:.4f} | "
          f"D2={pni_base['D2_corpus']:.4f} | SDIV={pni_base['SDIV']:.4f}")

    # ── Step 2: SINGLE / MULTI — pass baseline_texts for IND/EXAG ──
    for mode in ["SINGLE", "MULTI"]:
        print(f"\n--- Inference Mode: {mode} ---")
        pqa = eval_pqa_prefix(eval_df, mode)
        pni = eval_pni_extended(
            eval_df, generate_answer_prefix, sbert, mode,
            max_new_tokens=16,
            baseline_texts=baseline_texts,   # ← key fix
            run_liu2024=True,
        )
        results[mode] = {"PQA": pqa, "PNI": pni}
        print(f"[{mode}] PQA micro={pqa['micro']:.4f} | "
              f"D2={pni['D2_corpus']:.4f} | SDIV={pni['SDIV']:.4f}")
        if pni.get("Liu_IND") is not None:
            print(f"[{mode}] IND={pni['Liu_IND']:.4f} | EXAG={pni['Liu_EXAG']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"prefix_seed{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[Done] Results saved to {out_path}")