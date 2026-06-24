# Datasets

This directory is gitignored (except this README and `.gitkeep`) — large or
licensed corpora are **not** committed to version control.

---

## American Trends Panel (ATP)  — primary benchmark

Naturally incongruous personas derived from real-world Pew Research surveys.
Seven topical domains, normalised into a unified benchmark (Table 1 in the paper):

| Domain | ATP Wave | Personas (N) | Questions (Q) |
|---|---|---|---|
| SOCIAL (SO)      | Wave 131 | 400 | 12 |
| SCIENCE (SC)     | Wave 123 | 200 | 12 |
| RELIGION (RL)    | Wave 143 | 200 | 12 |
| POLITICS (PL)    | Wave 92  | 200 | 12 |
| METHODOLOGY (MT) | Wave 98  | 400 | 12 |
| JOURNALISM (JN)  | Wave 141 | 400 | 12 |
| GLOBAL (GL)      | Wave 105 | 400 | 12 |

**Total:** 9,106 instances across 2,200 personas.
Congruous / Incongruous split: ~39 % / ~61 % (Figure 9 in paper).

Expected CSV columns: `persona_id`, `backstory`, `MCQ`, `options`, `label`, `summary`

Convert to QuirkyMind training format:
```bash
python -m quirkymind.convert --input dataset/raw_atp.csv --output_dir dataset/
```

---

## PersonaChat  — cross-domain generalization benchmark

Attribute-list personas (predominantly congruous), used to validate that
QuirkyMind generalises beyond ATP's heterodox stances (Section 4.4, Table 5).

Download and convert automatically:
```bash
python -m quirkymind.personachat_eval --download_data
```

Sampling: 400 personas × 2 items = 800 evaluation instances,
matching ATP's experimental protocol.

---

## Split policy

All splits are **persona-disjoint** (70 / 10 / 20 train / val / test) with
**zero persona overlap** across partitions (Section 4.1). Row-level splits
within a persona create data leakage and were explicitly avoided.

---

## Expected files after preparation

```
dataset/
├── MT_test.csv                           # ATP multi-turn evaluation set
├── personachat_converted.csv             # PersonaChat (all splits)
├── personachat_converted_validation.csv  # PersonaChat validation split (baselines)
├── train_stage1.json                     # ATP training split, Stage 1
├── val_stage1.json
├── train_stage2.json                     # ATP training split, Stage 2
└── val_stage2.json
```
