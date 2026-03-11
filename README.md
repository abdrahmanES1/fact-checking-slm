# Multi-Agent News Verification System Using Fine-Tuned SLMs

A privacy-preserving, cost-efficient fact-checking pipeline powered by a locally-hosted fine-tuned Small Language Model (SLM) for atomic claim extraction, combined with a multi-agent RAG verification system.

[![Dataset on Zenodo](https://img.shields.io/badge/Dataset-Zenodo-blue)](https://doi.org/10.5281/zenodo.18642248)
[![Model](https://img.shields.io/badge/Model-Mistral--Nemo--12B-orange)](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407)
[![Framework](https://img.shields.io/badge/Framework-LangChain-green)](https://github.com/langchain-ai/langchain)
[![Pipeline](https://img.shields.io/badge/Workflow-n8n-red)](https://n8n.io)

---

## Architecture

![System Architecture](assets/FactChecking_Architecture.png)

The system operates in three stages:

**1. Knowledge Base Ingestion** — RSS feeds (NPR, BBC, Al Jazeera, Politico, Yahoo, DW) are ingested hourly, deduplicated, embedded via Gemini Embedding, and stored in a Supabase vector database.

**2. Evidence Retrieval** — For each claim, a vector search queries the knowledge base. If confidence is high, results are returned directly. If not, Tavily web search is triggered as a fallback. Both paths return contextual evidence as JSON.

**3. Fact-Checking** — A user message is processed by the fine-tuned Mistral-Nemo SLM, which extracts atomic claims. Each claim is fed into the RAG system alongside the retrieved evidence. Gemini Pro acts as the verifier and produces the final fact-checking report.

---

## Key Results

### LLM-as-Judge Evaluation (50 CNN/DailyMail articles)

| Metric | Gemini 2.5 Pro | Fine-Tuned SLM |
|---|---|---|
| Faithfulness | 99.6% | 86.4% |
| Atomicity | 93.6% | 86.4% |
| Self-contained | 100% | **98.8%** |
| Verifiability | 100% | **97.6%** |
| Overall Mean | 97.4% ± 3.4% | **91% ± 6.4%** |

### NLI-Based Metrics

| Metric | Gemini 2.5 Pro | Fine-Tuned SLM |
|---|---|---|
| NLI Faithfulness (F-Fact) ↑ | 0.778 | **0.789** |
| NLI Redundancy ↓ | **0.048** | 0.072 |
| Mean Claims / Document | 14.56 | 11.40 |

### Ablation: Base vs Fine-Tuned Model

| Metric | Base Mistral | Fine-Tuned SLM |
|---|---|---|
| Atomicity | 73.2% | **92.8%** (+19.6%) |
| Coverage | 70.8% | **98.4%** (+27.6%) |
| Overall Mean | 87.6% | **95.8%** |
| Win Rate | 12% | **88%** |

### Cost & Latency (1,000 documents)

| | Gemini 2.5 Pro API | Self-Hosted SLM (CPU VPS) |
|---|---|---|
| Cost / 1k docs | $3.49 | **$0.47** (7x cheaper) |
| Latency / doc | 42.88s | 158.12s |
| Success Rate | 96% | 88% |
| Monthly VPS cost | — | $7.70 |

> Benchmark script: `notebooks/fair-benchmark-slm-vs-llm.ipynb`

---

## Repo Structure

```
├── assets/
│   └── FactChecking_Architecture.png     # System architecture diagram
├── notebooks/
│   ├── RAG_FACT_CHECK_SYS.ipynb          # Training, evaluation & full pipeline
│   └── fair-benchmark-slm-vs-llm.ipynb   # Cost & latency benchmark (SLM vs Gemini API)
├── pipelines/
│   ├── Fact_Check_with_RAG.json          # n8n: chat-driven fact-checking workflow
│   ├── Index_Documents.json              # n8n: scheduled RSS ingestion + embedding
│   └── Search_Documents.json            # n8n: hybrid retrieval webhook API
├── data/
│   └── README.md                         # Dataset info + Zenodo link
├── requirements.txt
└── README.md
```

---

## Dataset

**Atomic-Claim CNN/DailyMail** — 1,096 synthetic atomic claim-article pairs generated via teacher-student distillation from Gemini 2.5 Pro.

- DOI: [10.5281/zenodo.18642248](https://doi.org/10.5281/zenodo.18642248)
- Split: 996 train / 100 test
- Format: JSONL — `input` (article text) + `output` (JSON list of atomic claims)

---

## Fine-Tuning Details

| Parameter | Value |
|---|---|
| Base Model | Mistral-Nemo 12B Instruct |
| Method | QLoRA (4-bit quantization) |
| LoRA Rank | r=16, α=16 |
| Training Epochs | 3 |
| Effective Batch Size | 8 |
| Learning Rate | 2e-4 |
| Hardware | NVIDIA Tesla T4 (Google Colab) |
| Training Loss | 0.92 |

---

## Setup

```bash
git clone https://github.com/abdrahmanES1/fact-checking-slm
cd fact-checking-slm
pip install -r requirements.txt
```

Set your API keys as environment variables:
```bash
export HF_TOKEN="your_huggingface_token"
export GEMINI_API_KEY="your_gemini_key"
export SUPABASE_URL="your_supabase_project_url"
export SUPABASE_KEY="your_supabase_anon_key"
```

To run the n8n workflows: import any JSON file from `pipelines/` into your n8n instance and configure the Ollama, Gemini, Supabase, and Tavily credentials.

---

## Tech Stack

`Python` `PyTorch` `HuggingFace Transformers` `Unsloth` `QLoRA` `LangChain` `ChromaDB` `Supabase` `Gemini API` `Ollama` `n8n` `Tavily` `BERTScore`

---

## Authors

- **Abderrahman ES-SEBYITY** — [github.com/abdrahmanES1](https://github.com/abdrahmanES1)
- Hamza OUARIR
- Hassan AABIDI

Polydisciplinary Faculty of Safi & Higher School of Technology, Safi — Cadi Ayyad University, Morocco

---

## Citation

```bibtex
@dataset{essebyity2026atomicclaim,
  author    = {ES-SEBYITY, Abderrahman and OUARIR, Hamza and AABIDI, Hassan},
  title     = {Atomic-Claim CNN/DailyMail: Synthetic Atomic Claims for Fact-Checking},
  year      = {2026},
  doi       = {10.5281/zenodo.18642248},
  url       = {https://doi.org/10.5281/zenodo.18642248}
}
```
