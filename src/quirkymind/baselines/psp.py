#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline_psp.py  —  Personalized Soft Prompt (PSP) Baseline
============================================================

設計邏輯：
  - 每個 persona cluster 有一組獨立的 soft prompt tokens (可學習)
  - Persona cluster 由 SBERT embedding k-means 分群決定
  - 推理時：查表找最近 cluster → 取對應 soft prompt → 接在 input 前
  - 不做 contrastive pre-training，不做 persona anchor，純粹學可學習 prompt

對應 rebuttal 的 baseline 角色：
  代表 "prompt-embedding hybrid family"，
  測試 persona-cluster-specific continuous prompts 是否足夠。

用法：
  python baseline_psp.py \
      --csv dataset/MT_test.csv \
      --model_name meta-llama/Llama-3.1-8B-Instruct \
      --n_clusters 50 \
      --sp_tokens 16 \
      --s2_epochs 5 \
      --seed 42 \
      --out_dir results/baseline_psp
"""

import os, re, ast, json, random, argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from peft import get_peft_model, LoraConfig, TaskType
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ── Import evaluation helpers from main pipeline ──────────────────
from quirkymind.personachat_eval import eval_pni_extended

# ─────────────────────────────────────────────────────────────────
DTYPE_LM     = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DTYPE_LATENT = torch.float32
device       = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN_LM   = 1024

# ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--csv",         type=str,   default="dataset/MT_test.csv")
parser.add_argument("--model_name",  type=str,   default="meta-llama/Llama-3.1-8B-Instruct")
parser.add_argument("--sbert_name",  type=str,   default="sentence-transformers/all-MiniLM-L6-v2")
parser.add_argument("--n_clusters",  type=int,   default=50,   help="Number of persona clusters for PSP")
parser.add_argument("--sp_tokens",   type=int,   default=16,   help="Soft prompt length per cluster")
parser.add_argument("--sp_scale",    type=float, default=0.5)
parser.add_argument("--s2_epochs",   type=int,   default=5)
parser.add_argument("--batch_size",  type=int,   default=8)
parser.add_argument("--eval_size",   type=float, default=0.2)
parser.add_argument("--max_personas",type=int,   default=400)
parser.add_argument("--lr",          type=float, default=1e-5)
parser.add_argument("--weight_decay",type=float, default=1e-3)
parser.add_argument("--seed",        type=int,   default=42)
parser.add_argument("--out_dir",     type=str,   default="results/baseline_psp")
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

df       = load_csv(args.csv)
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

sbert = SentenceTransformer(args.sbert_name, device=device)
DP    = sbert.get_sentence_embedding_dimension()

def sbert_encode(x):
    if isinstance(x, str): x = [x]
    z = sbert.encode(x, convert_to_tensor=True, show_progress_bar=False)
    return F.normalize(z, p=2, dim=-1).to(DTYPE_LATENT)

# ─────────────────────────────────────────────────────────────────
# PSP: Cluster-specific soft prompt table
# ─────────────────────────────────────────────────────────────────
print("[PSP] Building persona clusters with KMeans...")
persona_texts = (
    train_df.groupby("persona_id")["backstory"]
    .first().reset_index()
)
persona_ids_list   = persona_texts["persona_id"].tolist()
persona_backstories = persona_texts["backstory"].tolist()

with torch.no_grad():
    embs = sbert_encode(persona_backstories).cpu().numpy()

n_clusters = min(args.n_clusters, len(persona_ids_list))
kmeans     = KMeans(n_clusters=n_clusters, random_state=args.seed, n_init=10)
cluster_labels = kmeans.fit_predict(embs)

# Map persona_id → cluster index
persona_to_cluster = {
    pid: int(clbl)
    for pid, clbl in zip(persona_ids_list, cluster_labels)
}
print(f"[PSP] {n_clusters} clusters for {len(persona_ids_list)} personas")

# Learnable soft prompt table: [n_clusters, sp_tokens, H]
soft_prompt_table = nn.Parameter(
    torch.zeros(n_clusters, args.sp_tokens, H, dtype=DTYPE_LATENT, device=device)
)
nn.init.normal_(soft_prompt_table, std=0.02)


def get_cluster(backstory):
    """Get cluster index for a backstory (nearest centroid at test time)."""
    z = sbert_encode([backstory]).cpu().numpy()
    return int(kmeans.predict(z)[0])


def build_psp_prefix(backstory, question, use_persona=True):
    """Build input with cluster-specific soft prompt prepended."""
    stem = (
        f"[Persona: {backstory}]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
        if use_persona
        else f"[Persona: N/A]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
    )
    enc = tok(stem, return_tensors="pt", padding=True,
              truncation=True, max_length=MAX_LEN_LM).to(device)
    X   = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)

    if not use_persona:
        return X, enc["attention_mask"], stem

    c_idx = get_cluster(backstory)
    soft  = soft_prompt_table[c_idx].unsqueeze(0).to(DTYPE_LM) * args.sp_scale
    S     = soft.size(1)
    soft_mask = torch.ones((1, S), device=device, dtype=enc["attention_mask"].dtype)
    full  = torch.cat([soft, X], dim=1)
    attn  = torch.cat([soft_mask, enc["attention_mask"]], dim=1)
    return full, attn, stem


# ─────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────
@torch.inference_mode()
def score_option(full, attn, option):
    enc_o = tok(" " + option, return_tensors="pt",
                add_special_tokens=False, truncation=True, max_length=64).to(device)
    Xo    = lm.get_input_embeddings()(enc_o["input_ids"]).to(DTYPE_LM)
    inp   = torch.cat([full, Xo], dim=1)
    atm   = torch.cat([attn, enc_o["attention_mask"]], dim=1)
    logits = lm(inputs_embeds=inp, attention_mask=atm).logits
    opt_len = enc_o["input_ids"].size(1)
    logprobs = F.log_softmax(logits[:, -opt_len-1:-1, :], dim=-1)
    tok_logp = logprobs.gather(-1, enc_o["input_ids"].unsqueeze(-1)).squeeze(-1)
    return tok_logp.mean().item()


def psp_loss(batch_df):
    """Token-level CE loss for PSP (same as standard LoRA but with cluster soft prompt)."""
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    count = 0
    for _, row in batch_df.iterrows():
        backstory = row["backstory"]
        question  = row["MCQ"]
        options   = row["options"]
        label     = int(row["label"])
        answer    = options[label]

        # Build full text: prompt + answer
        stem     = f"[Persona: {backstory}]\nAnswer the following question in ONE short phrase.\nQ: {question}\nA:"
        full_txt = stem + " " + answer

        enc_full   = tok(full_txt, return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN_LM)
        enc_prompt = tok(stem,     return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN_LM)

        input_ids      = enc_full["input_ids"].to(device)
        attention_mask = enc_full["attention_mask"].to(device)

        # Prepend cluster soft prompt
        c_idx  = persona_to_cluster.get(row["persona_id"], get_cluster(backstory))
        soft   = soft_prompt_table[c_idx].unsqueeze(0).to(DTYPE_LM) * args.sp_scale
        S      = soft.size(1)
        X      = lm.get_input_embeddings()(input_ids).to(DTYPE_LM)
        full   = torch.cat([soft, X], dim=1)
        soft_m = torch.ones((1, S), device=device, dtype=attention_mask.dtype)
        attn   = torch.cat([soft_m, attention_mask], dim=1)

        # Labels: mask prompt tokens
        labels_ids = input_ids.clone()
        labels_ids[attention_mask == 0] = -100
        prompt_len = int(enc_prompt["attention_mask"].sum().item())
        full_len   = int(attention_mask.sum().item())
        seq_len    = input_ids.size(1)
        left_pad   = seq_len - full_len
        labels_ids[0, left_pad:left_pad + prompt_len] = -100

        # Pad labels for soft prompt positions
        soft_labels = torch.full((1, S), -100, dtype=labels_ids.dtype, device=device)
        labels_full = torch.cat([soft_labels, labels_ids], dim=1)

        out  = lm(inputs_embeds=full, attention_mask=attn, labels=labels_full)
        total_loss = total_loss + out.loss
        count += 1

    return total_loss / max(count, 1)


def train_psp():
    for name, p in lm.named_parameters():
        p.requires_grad = ("lora" in name)

    opt = torch.optim.AdamW(
        [soft_prompt_table] + [p for p in lm.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    for ep in range(args.s2_epochs):
        losses = []
        for _, g in tqdm(train_df.groupby("persona_id"), desc=f"PSP-E{ep+1}"):
            g = g.sample(frac=1.0)
            for i in range(0, len(g), args.batch_size):
                batch = g.iloc[i:i + args.batch_size]
                loss  = psp_loss(batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [soft_prompt_table] + [p for p in lm.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                opt.step()
                losses.append(loss.item())
        print(f"[PSP] Epoch {ep+1} mean loss = {np.mean(losses):.4f}")


# ─────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────
@torch.inference_mode()
def predict_pqa_psp(backstory, question, options, inference_mode="SINGLE"):
    use_persona = (inference_mode != "BASELINE")
    full, attn, _ = build_psp_prefix(backstory, question, use_persona=use_persona)
    scores = [score_option(full, attn, op) for op in options]
    return int(np.argmax(scores))


@torch.inference_mode()
def generate_answer_psp(backstory, question, inference_mode="SINGLE", max_new_tokens=16):
    use_persona = (inference_mode != "BASELINE")
    full, attn, _ = build_psp_prefix(backstory, question, use_persona=use_persona)
    out = lm.generate(
        inputs_embeds=full.to(DTYPE_LM), attention_mask=attn,
        max_new_tokens=max_new_tokens, do_sample=True,
        top_p=0.9, temperature=0.7, repetition_penalty=1.1,
        no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id, return_dict_in_generate=True,
    )
    text = tok.decode(out.sequences[0], skip_special_tokens=True)
    return text.split("A:", 1)[-1].strip() if "A:" in text else text.strip()


@torch.inference_mode()
def eval_pqa_psp(eval_df, inference_mode):
    total_correct = total_count = 0
    persona_acc = {}
    for pid, g in tqdm(eval_df.groupby("persona_id"), desc=f"PSP PQA ({inference_mode})"):
        correct = 0
        for _, row in g.iterrows():
            pred = predict_pqa_psp(row["backstory"], row["MCQ"], row["options"], inference_mode)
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
    print("==== PSP Training ====")
    train_psp()

    print("\n==== PSP Evaluation ====")
    results = {}
    for mode in ["BASELINE", "SINGLE", "MULTI"]:
        pqa = eval_pqa_psp(eval_df, mode)
        pni = eval_pni_extended(eval_df, generate_answer_psp, sbert, mode, max_new_tokens=16)
        results[mode] = {"PQA": pqa, "PNI": pni}
        print(f"[{mode}] PQA micro={pqa['micro']:.4f} | "
              f"D2={pni['D2_corpus']:.4f} | SDIV={pni['SDIV']:.4f}")
        if pni.get("Liu_IND") is not None:
            print(f"[{mode}] IND={pni['Liu_IND']:.4f} | EXAG={pni['Liu_EXAG']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"psp_seed{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[Done] Results saved to {out_path}")