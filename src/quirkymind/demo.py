#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re, json, gradio as gr, torch, torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# =========================
# Model & helpers
# =========================
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
SBERT_NAME = "sentence-transformers/all-MiniLM-L6-v2"
device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
MAX_LEN = 1024

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.pad_token_id = tok.eos_token_id
tok.padding_side = "left"

base_lm = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, device_map="auto", torch_dtype=DTYPE
)
sbert = SentenceTransformer(SBERT_NAME, device=device)

def align_dtype(x, model=base_lm):
    if x is None: return x
    tgt = next(model.parameters()).dtype
    return x.to(tgt) if x.dtype != tgt else x

def _cosine(a, b):
    return F.cosine_similarity(a, b, dim=-1).mean().item()

# =========================
# Simple “soft persona prefix”
# =========================
def init_persona(backstory: str):
    # 這裡用一段固定 token 充當 persona prefix（簡易版，與你現有邏輯兼容）
    emb = base_lm.get_input_embeddings()(
        tok(" [Persona] ", return_tensors="pt").input_ids.to(device)
    )
    attn = torch.ones(emb.size()[:-1], dtype=torch.long, device=device)
    return emb, attn

# =========================
# Conversation Memory
# =========================
class HistoryManager:
    def __init__(self, max_turns: int = 8, max_chars: int = 2000):
        self.max_turns = max_turns
        self.max_chars = max_chars
        self.history: List[Tuple[str, str]] = []  # [(user, bot), ...]

    def add(self, user: str, bot: str):
        self.history.append((user.strip(), bot.strip()))
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]
        # 簡單以字數裁切
        while self.to_text_len() > self.max_chars and self.history:
            self.history.pop(0)

    def clear(self):
        self.history = []

    def to_text(self) -> str:
        # 拼成穩定結構，保證模型容易對齊
        lines = []
        for u, b in self.history:
            if u:
                lines.append(f"User: {u}")
            if b:
                lines.append(f"Assistant: {b}")
        return "\n".join(lines)

    def to_text_len(self) -> int:
        return len(self.to_text())

# =========================
# Build context prompt with history
# =========================
def build_context(backstory: str, history: HistoryManager, question: str) -> str:
    persona_hdr = f"Persona: {backstory}\nYou are answering as this person.\n"
    memory = history.to_text()
    if memory:
        return f"{persona_hdr}{memory}\nUser: {question}\nAssistant:"
    else:
        return f"{persona_hdr}User: {question}\nAssistant:"

# =========================
# Generation with persona prefix + memory
# =========================
@torch.inference_mode()
def persona_generate_once(persona_emb, attn_mask, prompt_text, max_new=64):
    enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    X = base_lm.get_input_embeddings()(enc.input_ids)
    full = torch.cat([persona_emb, X], dim=1)
    attn = torch.cat([attn_mask, enc.attention_mask], dim=1)

    full = align_dtype(full)
    attn = attn.to(device)

    out = base_lm.generate(
        inputs_embeds=full,
        attention_mask=attn,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        max_new_tokens=max_new,
        no_repeat_ngram_size=3,
        repetition_penalty=1.1,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_hidden_states=True
    )
    seq = out.sequences
    # 取新生成尾段（避免把prompt一起解碼）
    gen_ids = seq[:, -max_new:] if seq.size(1) >= max_new else seq
    text = tok.decode(gen_ids[0], skip_special_tokens=True).strip()

    # 取最後步/最後層平均作為“新 latent 候選”
    if hasattr(out, "hidden_states") and len(out.hidden_states) > 0:
        hs = out.hidden_states[-1]
        if isinstance(hs, (tuple, list)):
            last_hidden = hs[-1].mean(dim=1)  # [B, H]
        else:
            last_hidden = hs.mean(dim=1)
    else:
        last_hidden = full.mean(dim=1)
    return text, last_hidden

# =========================
# PQA（套用當前 persona_emb + 記憶）
# =========================
@torch.inference_mode()
def pqa_score(backstory, history: HistoryManager, persona_emb, attn, question, option) -> float:
    prompt = build_context(backstory, history, f"{question}\nChoose one option that best answers.\nOption: {option}")
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    inp = base_lm.get_input_embeddings()(enc.input_ids)
    inp = align_dtype(inp)
    logits = base_lm(inputs_embeds=inp, attention_mask=enc.attention_mask).logits
    logprobs = F.log_softmax(logits, dim=-1)
    gold = enc.input_ids
    tok_logp = logprobs.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    return float(tok_logp[:, -min(32, tok_logp.size(1)):].mean().item())  # 尾段作為打分

@torch.inference_mode()
def run_pqa(backstory, history_json, question, options_csv, persona_emb, attn):
    if not backstory.strip():
        return "⚠️ 請先設定 Persona。", history_json
    if not question.strip():
        return "⚠️ 請輸入問題。", history_json

    options = [o.strip() for o in options_csv.split(",") if o.strip()]
    if len(options) < 2:
        return "⚠️ 選項請以逗號分隔，至少 2 個。", history_json

    history = HistoryManager()
    if history_json:
        history.history = json.loads(history_json)

    scores = [pqa_score(backstory, history, persona_emb, attn, question, o) for o in options]
    pred = int(np.argmax(scores))
    md = f"**Q:** {question}\n\n" \
         f"**Pred:** {pred} → {options[pred]}\n\n" \
         f"Scores: {['{:.3f}'.format(s) for s in scores]}"

    # 把 PQA 的「選項文字」也當作一輪的 bot 回答寫進記憶
    history.add(question, options[pred])
    return md, json.dumps(history.history, ensure_ascii=False)

# =========================
# PNI（多輪生成+latent微調+記憶）
# =========================
@torch.inference_mode()
def run_pni(backstory, history_json, question, rounds, alpha, max_new, persona_emb, attn):
    if not backstory.strip():
        return "⚠️ 請先輸入 Persona（左側填完 Backstory）。", history_json, ""

    # ✅ 沒有 persona_emb/attn 時自動初始化
    if persona_emb is None or attn is None:
        persona_emb, attn = init_persona(backstory)

    if not question.strip():
        return "⚠️ 請輸入問題。", history_json, ""

    history = HistoryManager()
    if history_json:
        history.history = json.loads(history_json)

    curr_emb = persona_emb.clone()
    curr_attn = attn.clone()
    final_text = ""
    drift = 0.0

    for _ in range(int(max(1, rounds))):
        ctx = build_context(backstory, history, question)
        text_r, new_latent = persona_generate_once(curr_emb, curr_attn, ctx, max_new=int(max_new))
        clean = re.sub(r"[^a-zA-Z0-9\s\.,!?'\-]", "", text_r).strip()
        final_text = clean if clean else text_r.strip()

        old_last = curr_emb[:, -1, :].detach()
        drift = 1.0 - _cosine(old_last, new_latent)
        curr_emb[:, -1, :] = (1 - float(alpha)) * curr_emb[:, -1, :] + float(alpha) * new_latent.to(curr_emb.dtype)

        history.add(question, final_text)

    md = f"**Q:** {question}\n\n**A:** {final_text}\n\nRounds={rounds} | α={alpha} | 🧭 drift={drift:.4f}"
    return md, json.dumps(history.history, ensure_ascii=False), final_text


# =========================
# UI
# =========================
with gr.Blocks(title="Persona Chatbot (Memory)") as demo:
    gr.Markdown("# 🧠 Persona-Aware Chatbot — Multi-turn Memory (dtype-safe)")
    with gr.Row():
        backstory = gr.Textbox(label="🧬 Persona Backstory", lines=5, value="The respondent is middle-income and values tradition.")
        set_btn = gr.Button("設定 Persona")

    with gr.Row():
        question = gr.Textbox(label="❓ Question", lines=2)
    with gr.Row():
        options = gr.Textbox(label="📝 Options（逗號分隔）", value="Good thing,Bad thing,No difference")

    with gr.Row():
        rounds = gr.Slider(1, 6, 3, step=1, label="PNI rounds")
        alpha = gr.Slider(0.0, 1.0, 0.3, step=0.05, label="PNI α (latent blend)")
        max_new = gr.Slider(8, 128, 48, step=8, label="Max new tokens")

    with gr.Row():
        pqa_btn = gr.Button("🔹 PQA（選項打分）")
        pni_btn = gr.Button("🔸 PNI（多輪生成）")
        clear_btn = gr.Button("🧽 清除記憶")

    out_md = gr.Markdown()
    chat_echo = gr.Chatbot(label="對話記憶（摘要）", height=250)

    # states
    state_emb = gr.State()
    state_attn = gr.State()
    state_hist = gr.State(value="")  # JSON: [(user, bot), ...]

    # events
    def do_set(backstory):
        emb, attn = init_persona(backstory)
        return "✅ Persona 已設定。", emb, attn, json.dumps([], ensure_ascii=False), []

    def show_hist(hist_json):
        history = HistoryManager()
        if hist_json:
            history.history = json.loads(hist_json)
        return [(u, b) for u, b in history.history]

    set_btn.click(do_set, inputs=[backstory], outputs=[out_md, state_emb, state_attn, state_hist, chat_echo])

    def do_pqa(backstory, q, opts, emb, attn, hist_json):
        md, hist_json = run_pqa(backstory, hist_json, q, opts, emb, attn)
        return md, hist_json, show_hist(hist_json)

    def do_pni(backstory, q, rounds, alpha, max_new, emb, attn, hist_json):
        if emb is None or attn is None:
            emb, attn = init_persona(backstory)
        md, hist_json, _ = run_pni(backstory, hist_json, q, rounds, alpha, max_new, emb, attn)
        return md, hist_json, show_hist(hist_json)


    def do_clear(hist_json):
        return json.dumps([], ensure_ascii=False), []

    pqa_btn.click(do_pqa, inputs=[backstory, question, options, state_emb, state_attn, state_hist],
                  outputs=[out_md, state_hist, chat_echo])
    pni_btn.click(do_pni, inputs=[backstory, question, rounds, alpha, max_new, state_emb, state_attn, state_hist],
                  outputs=[out_md, state_hist, chat_echo])
    clear_btn.click(do_clear, inputs=[state_hist], outputs=[state_hist, chat_echo])

demo.launch(server_name="0.0.0.0", server_port=7860)
