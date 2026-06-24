"""
QuirkyMind: Faithful Persona Steering under Incongruity via Dual-Stream Refinement

Yu-An Chu, Jen-Ren Pong, Chia-Yao Yeh, Meng-Fen Chiang
National Yang Ming Chiao Tung University

Findings of the Association for Computational Linguistics: ACL 2026

Three-stage framework:
    1. Traits Anchoring         — dual-stream latent state z^(0) via SBERT + soft-prompt MLP
    2. In-Context Narrative Refinement — alternating InfoNCE (discriminative) + CE (generative)
    3. Persona-Steered Generalization  — downstream PQA / PNI via frozen-backbone LoRA

Supported by NSTC Taiwan grants 114-2222-E-A49-004 and 114-2639-E-A49-001-ASP.
"""
__version__ = "1.0.0"
__authors__ = [
    "Yu-An Chu",
    "Jen-Ren Pong",
    "Chia-Yao Yeh",
    "Meng-Fen Chiang",
]
