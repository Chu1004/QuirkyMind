#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
QuirkyMind Pipeline - FIXED VERSION
====================================

主要修正：
1. Multi-Turn 邏輯：分離固定的 persona latent 和動態的 question context
2. 統一評估函數：移除重複的 pqa_score_option_latent 和 _predict_label
3. 模式命名：training_mode (full/lora_only) vs inference_mode (BASELINE/SINGLE/MULTI)
4. unified_latent：改為明確的兩階段 fusion (persona + question)

Architecture:
  Stage1: InfoNCE contrastive learning (PersonaAnchor + SoftPrompt + Fusion)
  Stage2: Multi-objective fine-tuning (CE + KL + PersonaContrastive + Anchor + SoftPromptReg)
  
Inference Modes:
  BASELINE: No persona (text-only)
  SINGLE:   Single-pass persona integration
  MULTI:    Multi-round iterative refinement with decision-in-the-loop
"""

import os
import re
import ast
import json
import random
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from peft import get_peft_model, LoraConfig, TaskType
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ---- PersonaChat extended metrics (回應 Reviewer iocn W2/W3, Ka6t W2/W3) ----
from quirkymind.personachat_eval import (
    # 原有輕量指標
    eval_pni_extended,
    download_and_convert_personachat,
    compute_ediv, compute_sdiv,
    compute_persona_coverage,
    compute_persona_consistency_sbert,
    compute_generation_length_stats,
    compute_distinct_n,
    make_stem_personachat,
    # Liu et al. (2024) 指標（建立與 ACL Findings 2024 的直接可比性）
    compute_ediv_nli,
    compute_sdiv_semantic,
    compute_ind,
    compute_exag,
    compute_liu2024_metrics,
)

print("PIPELINE FILE =", __file__)

# -----------------------
# Global config
# -----------------------
DTYPE_LM = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DTYPE_LATENT = torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN_LM = 1024
MAX_LEN_SBERT = 512


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------
# Args
# -----------------------
parser = argparse.ArgumentParser()

# Data / model
parser.add_argument("--csv", type=str, default="dataset/MT_test.csv")
parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
parser.add_argument("--sbert_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")

# Training
parser.add_argument("--s1_epochs", type=int, default=10)
parser.add_argument("--s2_epochs", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--eval_size", type=float, default=0.2)
parser.add_argument("--max_personas", type=int, default=400)
parser.add_argument("--q_per_persona", type=int, default=None)

# Persona latent config
parser.add_argument("--sp_tokens", type=int, default=32)
parser.add_argument("--sp_scale", type=float, default=0.5)
parser.add_argument("--ce_tau", type=float, default=0.5)
parser.add_argument("--label_smooth", type=float, default=0.1)
parser.add_argument("--sp_reg", type=float, default=5e-4)
parser.add_argument("--kl_weight", type=float, default=0.05)
parser.add_argument("--persona_contrastive_weight", type=float, default=0.1)
parser.add_argument("--anchor_weight", type=float, default=0.1)

# Multi-turn (Decision-in-the-loop)
parser.add_argument("--rounds_multi_train", type=int, default=2)
parser.add_argument("--rounds_multi_eval", type=int, default=2)
parser.add_argument("--multi_aux_ce", type=float, default=0.3)
parser.add_argument("--latent_answer_weight", type=float, default=0.3)

# Optim
parser.add_argument("--lr_s1", type=float, default=3e-5)
parser.add_argument("--lr_s2", type=float, default=1e-5)
parser.add_argument("--weight_decay", type=float, default=1e-3)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_dir", type=str, default="results")

# PersonaChat / extended evaluation (回應 Reviewer iocn W3, Ka6t W2)
parser.add_argument(
    "--dataset_type",
    type=str,
    default="atp",
    choices=["atp", "personachat"],
    help="Dataset type: atp (original) or personachat (open-domain dialogue)"
)
parser.add_argument("--pni_max_tokens", type=int, default=None,
                    help="Max new tokens for PNI generation (default: 16 for ATP, 64 for PersonaChat)")
parser.add_argument("--download_personachat", action="store_true",
                    help="Download and convert PersonaChat dataset, then exit")
parser.add_argument("--max_personas_pc", type=int, default=None,
                    help="Max personas to convert from PersonaChat (default: all)")
parser.add_argument("--pc_splits", type=str, default="train,validation,test",
                    help="Comma-separated PersonaChat splits to convert")

# FIXED: Rename to training_mode to avoid confusion with inference_mode
parser.add_argument(
    "--training_mode",
    type=str,
    default="full",
    choices=["full", "lora_only"],
    help="Training mode: full QuirkyMind pipeline or LoRA-only baseline"
)

args = parser.parse_args()
set_seed(args.seed)

print(f"[TRAINING MODE] {args.training_mode}")


# -----------------------
# Data utilities
# -----------------------
def load_csv(path):
    last_err = None
    for enc in ["utf-8", "utf-8-sig", "cp950", "latin1"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[Data] Loaded {path} with encoding={enc}")
            break
        except UnicodeDecodeError as e:
            last_err = e
    else:
        raise last_err

    if "options" in df.columns and isinstance(df.loc[0, "options"], str):
        df["options"] = df["options"].apply(ast.literal_eval)

    return df


def split_by_persona(df_all):
    rng = np.random.default_rng(args.seed)
    personas = df_all["persona_id"].unique()

    if args.max_personas:
        personas = rng.choice(personas, size=min(args.max_personas, len(personas)), replace=False)

    df = df_all[df_all["persona_id"].isin(personas)].reset_index(drop=True)

    if args.q_per_persona:
        parts = []
        for pid, g in df.groupby("persona_id"):
            if len(g) > args.q_per_persona:
                g = g.sample(args.q_per_persona, random_state=args.seed)
            parts.append(g)
        df = pd.concat(parts, ignore_index=True)

    train_rows, eval_rows = [], []
    for pid, g in df.groupby("persona_id"):
        if len(g) < 2:
            train_rows.append(g)
            continue
        g_tr, g_ev = train_test_split(g, test_size=args.eval_size, random_state=args.seed)
        train_rows.append(g_tr)
        eval_rows.append(g_ev)

    train_df = pd.concat(train_rows).reset_index(drop=True)
    eval_df = pd.concat(eval_rows).reset_index(drop=True) if len(eval_rows) > 0 else train_df.iloc[0:0].copy()

    return train_df, eval_df


# -----------------------
# Model loading
# -----------------------
tok = AutoTokenizer.from_pretrained(args.model_name)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.pad_token_id = tok.eos_token_id
tok.padding_side = "left"

base_lm = AutoModelForCausalLM.from_pretrained(
    args.model_name,
    torch_dtype=DTYPE_LM,
    device_map="auto",
)

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4,
    lora_alpha=8,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],
)
lm = get_peft_model(base_lm, lora_cfg).to(device)

H = lm.config.hidden_size

sbert = SentenceTransformer(args.sbert_name, device=device)
DP = sbert.get_sentence_embedding_dimension()


def sbert_encode(x):
    if isinstance(x, str):
        x = [x]
    z = sbert.encode(
        x,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    return F.normalize(z, p=2, dim=-1).to(DTYPE_LATENT)


# -----------------------
# Core Modules
# -----------------------
class PersonaAnchorMLP(nn.Module):
    """Maps persona SBERT embedding to anchor space"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SoftPromptMLP(nn.Module):
    """Generates soft prompt tokens from unified latent"""
    def __init__(self, in_dim, hidden, tokens):
        super().__init__()
        self.tokens = tokens
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * tokens),
        )
        self.ln = nn.LayerNorm(hidden)

    def forward(self, z):
        B = z.size(0)
        h = self.proj(z).view(B, self.tokens, -1)
        return self.ln(h)


class FusionMLP(nn.Module):
    """Fuses LLM hidden state to latent space"""
    def __init__(self, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, h):
        h = h.float()
        return self.ln(self.net(h))


class LatentRefineMLP(nn.Module):
    """Refines latent in multi-turn without extra LLM forward"""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.ln = nn.LayerNorm(dim)

    def forward(self, z):
        z = z.float()
        return self.ln(self.net(z))


# FIXED: Add explicit PersonaQuestionFusion for two-stream architecture
class PersonaQuestionFusion(nn.Module):
    """
    Fuses persona anchor and question embedding into unified latent.
    This replaces the simple averaging in the original unified_latent.
    """
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.ln = nn.LayerNorm(dim)
    
    def forward(self, z_persona, z_question):
        """
        Args:
            z_persona: [B, DP] - anchored persona embedding
            z_question: [B, DP] - question embedding
        Returns:
            z_unified: [B, DP] - fused representation
        """
        combined = torch.cat([z_persona, z_question], dim=-1)
        return self.ln(self.net(combined.float()))


# Initialize modules
persona_anchor = PersonaAnchorMLP(DP, DP).to(device, dtype=DTYPE_LATENT)
softprompt = SoftPromptMLP(DP, H, args.sp_tokens).to(device, dtype=DTYPE_LATENT)
fusion = FusionMLP(H, DP).to(device, dtype=DTYPE_LATENT)
latent_refine = LatentRefineMLP(DP).to(device, dtype=DTYPE_LATENT)
pq_fusion = PersonaQuestionFusion(DP).to(device, dtype=DTYPE_LATENT)  # NEW


def safe_normalize(z):
    return z / (z.norm(dim=-1, keepdim=True) + 1e-12)


def forward_hidden(full_emb, attn):
    """LLM forward pass, returns last token hidden state (FP32)"""
    out = lm(
        inputs_embeds=full_emb.to(DTYPE_LM),
        attention_mask=attn,
        output_hidden_states=True,
        return_dict=True,
    )
    h_last = out.hidden_states[-1][:, -1, :]
    return h_last.float()


# FIXED: Separate persona and question encoding
def compute_unified_latent(backstories, questions):
    """
    FIXED: Two-stream fusion architecture
    
    Args:
        backstories: list of persona backstories (fixed across turns)
        questions: list of questions (may change in multi-turn)
    
    Returns:
        z_unified: [B, DP] unified latent for soft prompt generation
    """
    # Stream 1: Persona anchor (stable)
    z_persona = sbert_encode(backstories)  # [B, DP]
    z_anchor = persona_anchor(z_persona)    # [B, DP]
    z_anchor = safe_normalize(z_anchor)
    
    # Stream 2: Question context (dynamic)
    z_question = sbert_encode(questions)    # [B, DP]
    
    # Fusion
    z_unified = pq_fusion(z_anchor, z_question)  # [B, DP]
    return safe_normalize(z_unified)


# -----------------------
# Prompt builders
# -----------------------
def make_stem(backstory, question, use_persona=True):
    """Build prompt stem with unified format"""
    # PersonaChat 需要對話式 prompt，不是 "ONE short phrase"
    if args.dataset_type == "personachat":
        return make_stem_personachat(backstory, question, use_persona=use_persona)
    
    instruction = "Answer the following question in ONE short phrase."
    if use_persona:
        persona_block = f"[Persona: {backstory}]\n"
    else:
        persona_block = "[Persona: N/A]\n"
    return f"{persona_block}{instruction}\nQ: {question}\nA:"


def build_prefix(backstory, question, use_persona=True):
    """
    Single-turn prefix builder.
    
    Returns:
        full: [1, seq_len, H] input embeddings (with soft prompt if full mode)
        attn: [1, seq_len] attention mask
        stem: str prompt text
    """
    stem = make_stem(backstory, question, use_persona=use_persona)
    enc = tok(
        stem,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN_LM,
    ).to(device)
    X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)

    # FIXED: Check training_mode instead of mode
    if args.training_mode == "lora_only" or not use_persona:
        return X, enc["attention_mask"], stem

    # Full mode: add soft prompt
    with torch.no_grad():
        z_uni = compute_unified_latent([backstory], [stem])
    soft = softprompt(z_uni).to(DTYPE_LM)
    S = soft.size(1)
    soft_mask = torch.ones((1, S), device=device, dtype=enc["attention_mask"].dtype)
    full = torch.cat([soft * args.sp_scale, X], dim=1)
    attn = torch.cat([soft_mask, enc["attention_mask"]], dim=1)
    return full, attn, stem


@torch.inference_mode()
def pick_option_by_latent(z_pred, options_list):
    """Deterministically pick option via latent retrieval"""
    z_op = sbert_encode(options_list)
    z_op = safe_normalize(z_op)
    sim = torch.matmul(z_pred, z_op.T).squeeze(0)
    idx = int(torch.argmax(sim).item())
    return options_list[idx]


# FIXED: Corrected multi-turn with separated persona/question latents
def build_prefix_multi_latent_train(backstory, question, options, rounds=2, use_persona=True):
    """
    Fast multi-turn for Stage2 training with latent-space refinement.
    
    FIXED: Persona latent stays constant; only question context updates.
    
    Returns:
        z_final: [1, DP] refined latent after multi-turn
        z0: [1, DP] initial latent (for auxiliary loss)
    """
    assert options is not None and len(options) > 0, "options required"
    rounds = max(1, int(rounds))

    # Initial stem
    stem = make_stem(backstory, question, use_persona=use_persona)
    
    # FIXED: Compute persona anchor ONCE (stays constant)
    z_persona = sbert_encode([backstory])
    z_anchor = persona_anchor(z_persona)
    z_anchor = safe_normalize(z_anchor)
    
    # Initial question context
    z_question = sbert_encode([stem])
    z_uni = pq_fusion(z_anchor, z_question)
    z_uni = safe_normalize(z_uni)
    
    # Build prefix with soft prompt
    enc = tok(stem, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM).to(device)
    X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)
    soft = softprompt(z_uni).to(DTYPE_LM)
    S = soft.size(1)
    soft_mask = torch.ones((1, S), device=device, dtype=enc["attention_mask"].dtype)
    full = torch.cat([soft * args.sp_scale, X], dim=1)
    attn = torch.cat([soft_mask, enc["attention_mask"]], dim=1)

    # Get initial latent prediction
    h = forward_hidden(full, attn)
    z0 = safe_normalize(fusion(h))
    z = z0

    # Multi-turn refinement in latent space
    for _ in range(1, rounds):
        y_hat = pick_option_by_latent(z, options)
        z_hat = safe_normalize(sbert_encode([y_hat]))
        z = safe_normalize(z + args.latent_answer_weight * z_hat)
        z = safe_normalize(latent_refine(z))

    return z, z0


# FIXED: Corrected full multi-turn with decision-in-the-loop
def build_prefix_multi(backstory, question, options, rounds=2, use_persona=True):
    """
    Strengthened Multi-Turn with Decision-in-the-loop.
    
    FIXED: Persona anchor is computed ONCE and reused.
    Only question context (stem) changes across turns.
    
    Returns:
        full: final input embeddings
        attn: final attention mask
        z_pred: final latent prediction
        z_pred0: initial latent (turn 0)
    """
    assert options is not None and len(options) > 0, "options required"
    rounds = max(1, int(rounds))

    # FIXED: Check training_mode
    if args.training_mode == "lora_only":
        stem = make_stem(backstory, question, use_persona=use_persona)
        enc = tok(stem, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM).to(device)
        X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)
        return X, enc["attention_mask"], None, None

    # FIXED: Compute persona anchor ONCE (constant across all rounds)
    z_persona = sbert_encode([backstory])
    z_anchor = persona_anchor(z_persona)
    z_anchor = safe_normalize(z_anchor)
    
    stem = make_stem(backstory, question, use_persona=use_persona)
    z_pred0 = None

    for t in range(rounds):
        # FIXED: Only question context changes
        z_question = sbert_encode([stem])
        z_uni = pq_fusion(z_anchor, z_question)
        z_uni = safe_normalize(z_uni)
        
        # Build prefix
        enc = tok(stem, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM).to(device)
        X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)
        soft = softprompt(z_uni).to(DTYPE_LM)
        S = soft.size(1)
        soft_mask = torch.ones((1, S), device=device, dtype=enc["attention_mask"].dtype)
        full = torch.cat([soft * args.sp_scale, X], dim=1)
        attn = torch.cat([soft_mask, enc["attention_mask"]], dim=1)

        # Get latent prediction
        h = forward_hidden(full, attn)
        z_pred = safe_normalize(fusion(h))

        if t == 0:
            z_pred0 = z_pred

        # Last round: return
        if t == rounds - 1:
            return full, attn, z_pred, z_pred0

        # Decision-in-the-loop: update stem with predicted answer
        y_hat = pick_option_by_latent(z_pred, options)
        stem = stem + f" {y_hat}\n(Previous) A: {y_hat}\nA:"


# -----------------------
# Stage1: InfoNCE
# -----------------------
def stage1_loss(batch_df):
    backs = batch_df["backstory"].tolist()
    ques = batch_df["MCQ"].tolist()
    opts = batch_df["options"].tolist()
    labels = batch_df["label"].tolist()

    B = len(backs)
    prompts = [f"[Persona: {b}]\nQ: {q}" for b, q in zip(backs, ques)]

    enc = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN_LM,
    ).to(device)
    X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)

    # FIXED: Use compute_unified_latent
    z_uni = compute_unified_latent(backs, prompts)
    soft = softprompt(z_uni).to(DTYPE_LM)
    S = soft.size(1)
    soft_mask = torch.ones((B, S), device=device, dtype=enc["attention_mask"].dtype)

    full = torch.cat([soft * args.sp_scale, X], dim=1)
    attn = torch.cat([soft_mask, enc["attention_mask"]], dim=1)

    h = forward_hidden(full, attn)
    z_pred = safe_normalize(fusion(h))

    # InfoNCE loss
    maxK = max(len(o) for o in opts)
    logits = []
    for i, op in enumerate(opts):
        z_op = sbert_encode(op)
        sim = torch.matmul(z_pred[i:i+1], z_op.T).squeeze(0) / 0.3
        if len(op) < maxK:
            sim = torch.cat([sim, sim.new_full((maxK - len(op),), -1e9)])
        logits.append(sim.unsqueeze(0))
    logits = torch.cat(logits, dim=0)

    labels = torch.tensor(labels, device=device)
    return F.cross_entropy(logits, labels)


def run_stage1(train_df):
    """Stage1: InfoNCE training (full mode only)"""
    if args.training_mode == "lora_only":
        print("[Stage1] Skipped (lora_only mode)")
        return
        
    fusion.train()
    pq_fusion.train()  # NEW
    softprompt.eval()
    persona_anchor.eval()
    for p in lm.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(
        list(fusion.parameters()) + list(pq_fusion.parameters()),  # FIXED
        lr=args.lr_s1,
        weight_decay=args.weight_decay,
    )

    for ep in range(args.s1_epochs):
        losses = []
        for _, g in tqdm(train_df.groupby("persona_id"), desc=f"Stage1-E{ep+1}"):
            g = g.sample(frac=1.0)
            for i in range(0, len(g), args.batch_size):
                batch = g.iloc[i:i+args.batch_size]
                loss = stage1_loss(batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(fusion.parameters()) + list(pq_fusion.parameters()), 
                    max_norm=1.0
                )
                opt.step()
                losses.append(loss.item())
        print(f"[Stage1] Epoch {ep+1} mean loss = {np.mean(losses):.4f}")


# -----------------------
# Stage2: Multi-objective fine-tuning
# -----------------------
def stage2_loss(batch_df):
    # LoRA-only baseline: token-level CE
    if args.training_mode == "lora_only":
        backs = batch_df["backstory"].tolist()
        ques = batch_df["MCQ"].tolist()
        opts = batch_df["options"].tolist()
        labels = batch_df["label"].tolist()
        answers = [opts[i][l] for i, l in enumerate(labels)]

        prompts = [f"[Persona: {b}]\nQ: {q}\nA:" for b, q in zip(backs, ques)]
        full_texts = [p + " " + a for p, a in zip(prompts, answers)]

        enc_full = tok(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM)
        enc_prompt = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM)

        input_ids = enc_full["input_ids"].to(device)
        attention_mask = enc_full["attention_mask"].to(device)

        labels_ids = input_ids.clone()
        labels_ids[attention_mask == 0] = -100

        prompt_lens_list = enc_prompt["attention_mask"].sum(dim=1).tolist()
        for i in range(input_ids.size(0)):
            full_len = int(attention_mask[i].sum().item())
            seq_len = input_ids.size(1)
            left_pad = seq_len - full_len
            pl = min(prompt_lens_list[i], full_len)
            labels_ids[i, left_pad:left_pad + pl] = -100

        outputs = lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels_ids)
        return outputs.loss

    # Full pipeline: Multi-objective with multi-turn
    backs = batch_df["backstory"].tolist()
    ques = batch_df["MCQ"].tolist()
    opts = batch_df["options"].tolist()
    labels = batch_df["label"].tolist()
    answers = [opts[i][l] for i, l in enumerate(labels)]
    persona_ids = torch.tensor(batch_df["persona_id"].values, device=device)

    B = len(backs)

    # Build multi-turn z_pred per-sample
    z_preds, z_preds0 = [], []
    for i in range(B):
        z_pred_i, z_pred0_i = build_prefix_multi_latent_train(
            backs[i],
            ques[i],
            opts[i],
            rounds=args.rounds_multi_train,
            use_persona=True,
        )
        z_preds.append(z_pred_i)
        z_preds0.append(z_pred0_i)

    z_pred = torch.cat(z_preds, dim=0)  # [B, DP]
    z_pred0 = torch.cat(z_preds0, dim=0) if z_preds0[0] is not None else None

    # CE loss
    z_ans = safe_normalize(sbert_encode(answers))
    logits = torch.matmul(z_pred, z_ans.T) / args.ce_tau
    targets = torch.arange(B, device=device)
    ce = F.cross_entropy(logits, targets, label_smoothing=args.label_smooth)

    # Auxiliary CE for initial turn
    aux_ce = 0.0
    if z_pred0 is not None and args.multi_aux_ce > 0:
        logits0 = torch.matmul(z_pred0, z_ans.T) / args.ce_tau
        aux_ce = F.cross_entropy(logits0, targets, label_smoothing=args.label_smooth)

    # Reference latent (no-grad)
    with torch.no_grad():
        prompts_ref = [f"[Persona: {b}]\nQ:{q}" for b, q in zip(backs, ques)]
        z_s1 = compute_unified_latent(backs, prompts_ref)

    # KL divergence
    kl = F.kl_div(
        F.log_softmax(z_pred, dim=-1),
        F.softmax(z_s1, dim=-1),
        reduction="batchmean",
    )

    # Persona contrastive
    sim = torch.matmul(z_pred, z_pred.T) / 0.1
    label_mat = (persona_ids[:, None] == persona_ids[None, :]).float()
    loss_p = F.binary_cross_entropy_with_logits(sim, label_mat)

    # Persona anchor regularization
    z_back = safe_normalize(persona_anchor(sbert_encode(backs)))
    # FIXED: Compare with persona component of z_s1
    z_persona_ref = sbert_encode(backs)
    z_anchor_ref = safe_normalize(persona_anchor(z_persona_ref))
    loss_a = (1.0 - F.cosine_similarity(z_back, z_anchor_ref, dim=-1)).mean()

    # Softprompt regularization
    soft_reg = softprompt(z_s1).pow(2).mean()

    total = (
        ce
        + args.multi_aux_ce * aux_ce
        + args.kl_weight * kl
        + args.persona_contrastive_weight * loss_p
        + args.anchor_weight * loss_a
        + args.sp_reg * soft_reg
    )
    return total


def run_stage2(train_df):
    """Stage2: Multi-objective fine-tuning"""
    if args.training_mode == "lora_only":
        # FIXED: Freeze all persona modules
        fusion.eval()
        softprompt.eval()
        persona_anchor.eval()
        latent_refine.eval()
        pq_fusion.eval()  # NEW
        
        for p in fusion.parameters(): p.requires_grad = False
        for p in softprompt.parameters(): p.requires_grad = False
        for p in persona_anchor.parameters(): p.requires_grad = False
        for p in latent_refine.parameters(): p.requires_grad = False
        for p in pq_fusion.parameters(): p.requires_grad = False
        
        for name, p in lm.named_parameters():
            p.requires_grad = ("lora" in name)
        
        opt = torch.optim.AdamW(
            [p for p in lm.parameters() if p.requires_grad], 
            lr=args.lr_s2, 
            weight_decay=args.weight_decay
        )
    else:
        # Full mode: train all modules
        fusion.train()
        softprompt.train()
        persona_anchor.train()
        latent_refine.train()
        pq_fusion.train()  # NEW
        
        for name, p in lm.named_parameters():
            p.requires_grad = ("lora" in name)
        
        opt = torch.optim.AdamW(
            list(fusion.parameters())
            + list(softprompt.parameters())
            + list(persona_anchor.parameters())
            + list(latent_refine.parameters())
            + list(pq_fusion.parameters())  # NEW
            + [p for p in lm.parameters() if p.requires_grad],
            lr=args.lr_s2,
            weight_decay=args.weight_decay,
        )

    for ep in range(args.s2_epochs):
        losses = []
        for _, g in tqdm(train_df.groupby("persona_id"), desc=f"Stage2-E{ep+1}"):
            g = g.sample(frac=1.0)
            for i in range(0, len(g), args.batch_size):
                batch = g.iloc[i:i+args.batch_size]
                loss = stage2_loss(batch)
                opt.zero_grad()
                loss.backward()
                
                # Gradient clipping
                if args.training_mode == "lora_only":
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in lm.parameters() if p.requires_grad], 
                        max_norm=1.0
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(
                        list(fusion.parameters()) + list(softprompt.parameters()) + 
                        list(persona_anchor.parameters()) + list(latent_refine.parameters()) +
                        list(pq_fusion.parameters()) +
                        [p for p in lm.parameters() if p.requires_grad],
                        max_norm=1.0
                    )
                
                opt.step()
                losses.append(loss.item())
                
                if i % 10 == 0:
                    torch.cuda.empty_cache()
                    
        print(f"[Stage2] Epoch {ep+1} mean loss = {np.mean(losses):.4f}")


# -----------------------
# FIXED: Unified Evaluation Functions
# -----------------------
@torch.inference_mode()
def score_option_token_level(full, attn, option):
    """Score an option using token-level log probability"""
    enc_o = tok(
        " " + option,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=64,
    ).to(device)
    Xo = lm.get_input_embeddings()(enc_o["input_ids"]).to(DTYPE_LM)

    inp = torch.cat([full, Xo], dim=1)
    atm = torch.cat([attn, enc_o["attention_mask"]], dim=1)

    logits = lm(inputs_embeds=inp, attention_mask=atm).logits
    opt_len = enc_o["input_ids"].size(1)
    logprobs = F.log_softmax(logits[:, -opt_len-1:-1, :], dim=-1)
    gold_ids = enc_o["input_ids"]
    tok_logp = logprobs.gather(-1, gold_ids.unsqueeze(-1)).squeeze(-1)
    return tok_logp.mean().item()


@torch.inference_mode()
def predict_pqa(backstory, question, options, inference_mode="SINGLE"):
    """
    FIXED: Unified PQA prediction function for all three inference modes.
    
    Args:
        backstory: str
        question: str
        options: list of str
        inference_mode: "BASELINE" | "SINGLE" | "MULTI"
    
    Returns:
        pred_idx: int (predicted option index)
    """
    # Determine parameters based on inference mode
    if inference_mode == "BASELINE":
        use_persona = False
        rounds = 1
    elif inference_mode == "SINGLE":
        use_persona = True
        rounds = 1
    elif inference_mode == "MULTI":
        use_persona = True
        rounds = args.rounds_multi_eval
    else:
        raise ValueError(f"Unknown inference_mode: {inference_mode}")

    # LoRA-only mode: use token-level scoring
    if args.training_mode == "lora_only":
        full, attn, _ = build_prefix(backstory, question, use_persona=use_persona)
        scores = [score_option_token_level(full, attn, op) for op in options]
        return int(np.argmax(scores))

    # Full mode: use latent-based scoring
    if inference_mode in ["BASELINE", "SINGLE"]:
        full, attn, _ = build_prefix(backstory, question, use_persona=use_persona)
        scores = [score_option_token_level(full, attn, op) for op in options]
        return int(np.argmax(scores))
    else:  # MULTI
        _, _, z_pred, _ = build_prefix_multi(
            backstory=backstory,
            question=question,
            options=options,
            rounds=rounds,
            use_persona=use_persona,
        )
        
        z_opts = sbert_encode(options)
        z_opts = safe_normalize(z_opts)
        sim = torch.matmul(z_pred, z_opts.T)
        return int(sim.argmax(dim=-1).item())


@torch.inference_mode()
def eval_pqa(eval_df, inference_mode):
    """
    FIXED: Simplified PQA evaluation using unified predict_pqa.
    """
    persona_acc = {}
    total_correct = 0
    total_count = 0

    for pid, g in tqdm(
        eval_df.groupby("persona_id"),
        total=eval_df["persona_id"].nunique(),
        desc=f"Eval PQA ({inference_mode})",
    ):
        correct = 0
        for _, row in g.iterrows():
            pred = predict_pqa(
                backstory=row["backstory"],
                question=row["MCQ"],
                options=row["options"],
                inference_mode=inference_mode,
            )

            if int(pred) == int(row["label"]):
                correct += 1
                total_correct += 1
            total_count += 1
        persona_acc[pid] = correct / max(1, len(g))

    micro = total_correct / max(1, total_count)
    macro = float(np.mean(list(persona_acc.values()))) if persona_acc else 0.0
    return {"micro": micro, "macro": macro}


# -----------------------
# PNI Evaluation
# -----------------------
def _normalize_txt(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _canon_map(s: str) -> str:
    s = s.replace("president trump", "donald trump")
    s = s.replace("trump", "donald trump")
    s = s.replace("biden", "joe biden")
    if "biden" in s:
        s = s.replace("joe", "joe biden")
    return s


def _prep(s: str) -> str:
    return _canon_map(_normalize_txt(s))


@torch.inference_mode()
def generate_answer(backstory, question, inference_mode="SINGLE", max_new_tokens=16):
    """
    FIXED: Unified generation function for all inference modes.
    
    Args:
        backstory: str
        question: str
        inference_mode: "BASELINE" | "SINGLE" | "MULTI"
        max_new_tokens: int
    
    Returns:
        generated_text: str
    """
    if inference_mode == "BASELINE":
        use_persona = False
        full, attn, _ = build_prefix(backstory, question, use_persona=use_persona)
    elif inference_mode == "SINGLE":
        use_persona = True
        full, attn, _ = build_prefix(backstory, question, use_persona=use_persona)
    elif inference_mode == "MULTI":
        # FIXED: Multi-turn generation with decision-in-the-loop
        use_persona = True
        
        # Compute persona anchor once
        z_persona = sbert_encode([backstory])
        z_anchor = persona_anchor(z_persona)
        z_anchor = safe_normalize(z_anchor)
        
        stem = make_stem(backstory, question, use_persona=use_persona)
        
        for r in range(args.rounds_multi_eval):
            # Update question context only
            z_question = sbert_encode([stem])
            z_uni = pq_fusion(z_anchor, z_question)
            z_uni = safe_normalize(z_uni)
            
            enc = tok(stem, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN_LM).to(device)
            X = lm.get_input_embeddings()(enc["input_ids"]).to(DTYPE_LM)
            
            if args.training_mode == "full":
                soft = softprompt(z_uni).to(DTYPE_LM)
                S = soft.size(1)
                soft_mask = torch.ones((1, S), device=device, dtype=enc["attention_mask"].dtype)
                full = torch.cat([soft * args.sp_scale, X], dim=1)
                attn = torch.cat([soft_mask, enc["attention_mask"]], dim=1)
            else:
                full = X
                attn = enc["attention_mask"]
            
            # Generate
            out = lm.generate(
                inputs_embeds=full.to(DTYPE_LM),
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                return_dict_in_generate=True,
            )
            seq = out.sequences[0]
            text = tok.decode(seq, skip_special_tokens=True)
            if "A:" in text:
                text = text.split("A:", 1)[-1]
            prev = text.strip()
            
            # Update stem for next round
            if r < args.rounds_multi_eval - 1:
                stem = stem + f" {prev}\n(Previous) A: {prev}\nA:"
        
        return prev
    else:
        raise ValueError(f"Unknown inference_mode: {inference_mode}")

    # BASELINE and SINGLE: direct generation
    out = lm.generate(
        inputs_embeds=full.to(DTYPE_LM),
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
    )
    seq = out.sequences[0]
    text = tok.decode(seq, skip_special_tokens=True)
    if "A:" in text:
        text = text.split("A:", 1)[-1]
    return text.strip()


def _print_pni_summary(inference_mode, pqa, pni):
    """統一的 PNI 結果輸出函數，包含全部指標群組。"""
    def _fmt(v):
        return f"{v:.4f}" if v is not None else "N/A"

    print(f"PQA: micro={pqa['micro']:.4f}, macro={pqa['macro']:.4f}")
    print(
        f"PNI [Original]: BLEU_raw={pni['BLEU_raw']:.4f}, "
        f"BLEU_norm={pni['BLEU_norm']:.4f}, "
        f"ROUGE_L={pni['ROUGE_L']:.4f}, "
        f"D1_sent={pni['D1_sent']:.4f}, D2_sent={pni['D2_sent']:.4f}"
    )
    print(
        f"PNI [Diversity]: D1_corpus={pni['D1_corpus']:.4f}, "
        f"D2_corpus={pni['D2_corpus']:.4f}, "
        f"EDIV1={pni['EDIV1']:.4f}, EDIV2={pni['EDIV2']:.4f}, "
        f"SDIV={pni['SDIV']:.4f}"
    )
    print(
        f"PNI [Persona]: P_Cover={pni['P_Cover']:.4f} "
        f"(random={pni['P_Cover_random']:.4f}, delta={pni['P_Cover_delta']:.4f}), "
        f"P_Consist={pni['P_Consist']:.4f} "
        f"(random={pni['P_Consist_random']:.4f}, delta={pni['P_Consist_delta']:.4f})"
    )
    print(
        f"PNI [Length]: gen_avg={pni['GenLen_avg_tokens']:.1f} ± "
        f"{pni['GenLen_std_tokens']:.1f}, "
        f"ref_avg={pni['RefLen_avg_tokens']:.1f} ± "
        f"{pni['RefLen_std_tokens']:.1f}"
    )
    # Liu et al. (2024) 指標
    ediv_nli = pni.get("Liu_EDIV_nli")
    ediv_str = _fmt(ediv_nli) if ediv_nli is not None else "N/A (disabled)"
    print(
        f"PNI [Liu2024]: "
        f"SDIV_sem={_fmt(pni.get('Liu_SDIV_sem'))}, "
        f"IND={_fmt(pni.get('Liu_IND'))}, "
        f"EXAG={_fmt(pni.get('Liu_EXAG'))}, "
        f"EDIV_nli={ediv_str}"
    )


@torch.inference_mode()
def eval_pni(eval_df, inference_mode, max_new_tokens=16):
    """PNI evaluation with BLEU and diversity metrics"""
    smoothie = SmoothingFunction().method1
    bleu_raw_list, bleu_norm_list = [], []
    d1_list, d2_list = [], []

    for _, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc=f"Eval PNI ({inference_mode})"):
        gen = generate_answer(row["backstory"], row["MCQ"], inference_mode=inference_mode, max_new_tokens=max_new_tokens)
        ref = str(row["options"][row["label"]]).strip()

        ref_norm = _prep(ref)
        gen_norm = _prep(gen)

        bleu_raw = sentence_bleu([ref.split()], gen.split(), smoothing_function=smoothie, weights=(1, 0, 0, 0))
        bleu_norm = sentence_bleu([ref_norm.split()], gen_norm.split(), smoothing_function=smoothie, weights=(1, 0, 0, 0))
        bleu_raw_list.append(bleu_raw)
        bleu_norm_list.append(bleu_norm)

        tokens = gen_norm.split()
        if tokens:
            d1 = len(set(tokens)) / len(tokens)
            bigrams = list(zip(tokens[:-1], tokens[1:]))
            d2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
        else:
            d1, d2 = 0.0, 0.0
        d1_list.append(d1)
        d2_list.append(d2)

    return {
        "BLEU_raw": float(np.mean(bleu_raw_list)),
        "BLEU_norm": float(np.mean(bleu_norm_list)),
        "D1": float(np.mean(d1_list)),
        "D2": float(np.mean(d2_list)),
    }


# -----------------------
# Main
# -----------------------
if __name__ == "__main__":

    # ---- 如果只需要下載 PersonaChat 資料 ----
    if args.download_personachat:
        splits = tuple(s.strip() for s in args.pc_splits.split(","))
        paths = download_and_convert_personachat(
            "dataset",
            max_personas=args.max_personas_pc,
            splits=splits,
            force_redownload=False,
        )
        for split, path in paths.items():
            print(f"[Done] {split} → {path}")
        exit(0)

    # ---- 決定 PNI 生成 token 數 ----
    if args.pni_max_tokens is not None:
        pni_max_tokens = args.pni_max_tokens
    elif args.dataset_type == "personachat":
        pni_max_tokens = 64  # PersonaChat 需要更長的生成
    else:
        pni_max_tokens = 16  # ATP 原始設定

    print(f"[Config] dataset_type={args.dataset_type}, pni_max_tokens={pni_max_tokens}")

    df = load_csv(args.csv)
    train_df, eval_df = split_by_persona(df)
    print(f"[Data] personas={train_df['persona_id'].nunique()} | train={len(train_df)} | eval={len(eval_df)}")

    print("==== Stage1 (InfoNCE) ====")
    if args.s1_epochs > 0:
        run_stage1(train_df)
    else:
        print("Skip Stage1")

    print("==== Stage2 (Multi-objective fine-tuning) ====")
    if args.s2_epochs > 0:
        run_stage2(train_df)
    else:
        print("Skip Stage2")

    print("\n==== Evaluating BASELINE / SINGLE / MULTI ====")
    results = {}

    # ================================================================
    # Phase 1: BASELINE — 先跑，收集生成文本作為 Liu et al. 指標的對照組
    # ================================================================
    print("\n--- Inference Mode: BASELINE ---")
    pqa_baseline = eval_pqa(eval_df, "BASELINE")
    pni_baseline = eval_pni_extended(
        eval_df, generate_answer, sbert, "BASELINE",
        max_new_tokens=pni_max_tokens,
        baseline_texts=None,   # BASELINE 無對照組，只算 SDIV_sem
        run_liu2024=True,
        run_ediv_nli=False,
    )
    # 提取 BASELINE 生成文本，供 SINGLE/MULTI 的 IND/EXAG 使用
    baseline_texts = pni_baseline.pop("_generated_texts", [])
    results["BASELINE"] = {"PQA": pqa_baseline, "PNI": pni_baseline}

    _print_pni_summary("BASELINE", pqa_baseline, pni_baseline)

    # ================================================================
    # Phase 2: SINGLE / MULTI — 傳入 baseline_texts 計算完整 Liu et al. 指標
    # ================================================================
    for inference_mode in ["SINGLE", "MULTI"]:
        print(f"\n--- Inference Mode: {inference_mode} ---")

        pqa = eval_pqa(eval_df, inference_mode)
        pni = eval_pni_extended(
            eval_df, generate_answer, sbert, inference_mode,
            max_new_tokens=pni_max_tokens,
            baseline_texts=baseline_texts,           # ← BASELINE 生成當對照組
            demographic_keywords=None,               # 可根據資料集設定關鍵詞
            run_liu2024=True,
            run_ediv_nli=False,                      # True 若有足夠 GPU 記憶體
        )
        pni.pop("_generated_texts", None)            # 不存入 JSON 節省空間
        results[inference_mode] = {"PQA": pqa, "PNI": pni}

        _print_pni_summary(inference_mode, pqa, pni)

    csv_base = os.path.basename(args.csv)
    save_dir = os.path.join(args.out_dir, args.model_name.replace("/", "_"), csv_base)
    os.makedirs(save_dir, exist_ok=True)

    report_path = os.path.join(save_dir, "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n[Done] Eval results saved to {report_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))