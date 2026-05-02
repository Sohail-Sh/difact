# DiFact — Decision-Critical Factuality Evaluation

> **A decision-impact layer for factuality evaluation in policy-grounded RAG systems.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/LLM-Groq-orange)](https://groq.com/)

---

## The Problem

You deploy a customer support chatbot grounded in your company's refund policy.
FActScore reports **67%** factual accuracy. Acceptable. You ship it.

A user asks: *"I bought this item 35 days ago, have my receipt, and haven't installed it. Can I get a refund?"*

The model answers: *"Yes, you are eligible. Our return window is **60 days** from the purchase date."*

The correct answer is **no** — the window is 30 days, not 60. The user is outside it.

FActScore said 67% because two out of three facts were correct. It did not ask whether
the one wrong fact **changed the answer**. DiFact does.

---

## What DiFact Does

DiFact extends FActScore-style per-fact verification with one additional question:

> *For every unsupported fact: if we correct it using the source document,
> does the answer to the user's specific question change?*

If yes → **DiFact: FAIL**, regardless of overall FActScore.

This is not a replacement for FActScore. It is a complement, designed specifically
for the setting where user questions lead to decisions and wrong facts lead to wrong outcomes.

---

## Pipeline

```
Model Answer
    │
    ▼
Extract policy-level atomic facts          (Groq)
    │
    ▼  for each fact
Per-fact retrieval from document index     (TF-IDF / your retriever)
    │
    ▼
Verify fact against retrieved chunks       (Groq)  ← FActScore layer
    │
    ▼  only for unsupported facts
Did this error change the decision?        (Groq)  ← DiFact layer
    │
    ▼
Report: FActScore + DiFact verdict
```

![DiFact Pipeline](assets/pipeline.png)

---

## Key Distinction: DiFact vs VITAL

[VITAL (Wanner et al., Microsoft Research 2025)](https://arxiv.org/abs/2510.07083)
weights facts by their importance to the query. That is a genuine improvement over
equal-weight FActScore. But importance and decision impact are not the same thing:

| | Core question | Example verdict |
|---|---|---|
| **VITAL** | Is this fact important to the query? | "Refunds processed in 3 days" → high importance weight |
| **DiFact** | Does correcting this fact change the decision? | "Refunds processed in 3 days" → **no decision impact** |

A fact can be query-relevant but decision-irrelevant (processing time vs eligibility).
A single number change can be query-peripheral but decision-critical (30 days → 60 days).

---

## Results

Three domains, two answers each — both answers designed to have similar FActScore:

| Domain | FActScore A | FActScore B | DiFact A | DiFact B |
|---|---|---|---|---|
| Refund Policy | 67% | 67% | **FAIL** | PASS |
| Insurance Eligibility | 33% | 50% | **FAIL** | PASS |
| Loan Approval | 67% | 67% | **FAIL** | PASS |

Answer A contains one critical error that flips the user-facing decision.
Answer B contains one peripheral error that does not affect the decision.
FActScore cannot distinguish them. DiFact can.

> **Note:** This is a controlled demonstration of the failure mode, not a benchmark.
> Three domains, six answers total. Broader validation requires a larger test suite
> and judge reliability analysis.

See [`examples/outputs/example_output.txt`](examples/outputs/example_output.txt)
for the full terminal output.

---

## When to Use DiFact

**Good fit:**
- Refund / return eligibility
- Insurance claim approval
- Loan or credit decisions
- Medical dosage or triage guidance
- Compliance and regulatory Q&A
- Subscription or warranty coverage

**Not a good fit:**
- Open-ended summarisation
- Brainstorming or creative writing
- Biography or narrative generation
- General knowledge Q&A with no clear downstream decision

---

## Installation

```bash
pip install groq scikit-learn
```

Set your Groq API key:

```bash
export GROQ_API_KEY=your_key_here
```

---

## Usage

```bash
python difact_eval.py
```

The script evaluates six model answers (two per domain) and prints:
- Per-fact support status
- Verify reason for each unsupported fact
- Decision impact assessment
- FActScore and DiFact verdict side by side
- Summary table across all domains

---

## Configuration

Edit the top of `difact_eval.py` to change:

```python
MODEL  = "llama-3.3-70b-versatile"   # any Groq-supported model
TOP_K  = 2                            # chunks retrieved per fact
```

### Swapping the retriever

The current implementation uses TF-IDF for zero-dependency reproducibility.
In production, replace the `build_index` / `retrieve` functions with any
embedding-based retriever:

```python
# Example: swap in a FAISS index
import faiss
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(CHUNKS)
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

def retrieve(fact, k=TOP_K):
    query_vec = embedder.encode([fact])
    _, indices = index.search(query_vec, k)
    return "\n\n".join(CHUNKS[i] for i in indices[0])
```

### Using your own documents

Replace `CHUNKS` in `difact_eval.py` with your own document chunks,
and update `CASES` with your own test questions and model answers.

Example policy documents are in [`examples/policies/`](examples/policies/).

---

## Limitations

- **Owned documents required.** DiFact evaluates against a document index you control.
  It does not apply to open-domain systems where the knowledge source is the web.
- **LLM reliability.** Both the verification and impact steps use an LLM judge.
  The judge can be wrong for ambiguous policies. Use `temperature=0` and validate
  with human spot-checks in high-stakes deployments.
- **Retrieval quality.** TF-IDF retrieval occasionally pulls the wrong chunk
  for semantically distant queries. Replace with an embedding-based retriever
  in production.
- **Scale not validated.** This demonstration uses three domains and six total answers.
  A proper benchmark requires a larger test suite and inter-rater reliability analysis.

---

## Project Structure

```
difact/
├── difact_eval.py              # Main evaluation script
├── requirements.txt
├── LICENSE                     # MIT
├── .gitignore
├── assets/
│   ├── pipeline.png            # Architecture diagram
│   ├── results.png             # Results chart
│   └── blindspot.png           # FActScore blind spot illustration
└── examples/
    ├── policies/
    │   ├── refund_policy.txt
    │   ├── insurance_policy.txt
    │   └── loan_policy.txt
    └── outputs/
        └── example_output.txt  # Full terminal output from a real run
```

---

## Related Work

- [FActScore](https://arxiv.org/abs/2305.14251) — Min et al., EMNLP 2023.
  Fine-grained atomic evaluation of factual precision. The foundation DiFact builds on.
- [VITAL](https://arxiv.org/abs/2510.07083) — Wanner et al., Microsoft Research 2025.
  Importance-sensitive factuality evaluation. The closest prior work.
- [SAFE](https://arxiv.org/abs/2403.18802) — Wei et al., Google DeepMind 2024.
  Search-augmented factuality evaluation for long-form generation.
- [VeriScore](https://arxiv.org/abs/2406.19276) — Song et al., 2024.
  Factuality evaluation focused on verifiable claims.
- [FRAMES](https://arxiv.org/abs/2409.12941) — Krishna et al., Harvard / Google DeepMind 2024.
  Unified evaluation of factuality, retrieval, and reasoning in RAG.

---

## Citation

If you use DiFact in your work, please cite:

```bibtex
@misc{shaikh2025difact,
  title   = {DiFact: Decision-Critical Factuality Evaluation for Source-Grounded RAG},
  author  = {Shaikh, Sohail},
  year    = {2025},
  url     = {https://github.com/YOUR_USERNAME/difact}
}
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
