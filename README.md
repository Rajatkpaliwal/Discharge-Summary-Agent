# 🏥 Discharge Summary Agent

> An agentic AI system that reads messy patient source-note PDFs and produces structured discharge-summary drafts for clinician review — with zero fabrication and full auditability.

**⚠️ AI-generated drafts only. Never finalized clinical documents. Always requires clinician review.**

---

## Table of Contents

- [Overview](#overview)
- [Agent Loop Design](#agent-loop-design)
- [No-Fabrication Guardrail](#no-fabrication-guardrail)
- [Failure & Conflict Handling](#failure--conflict-handling)
- [Part 2: Learning From Doctor Edits](#part-2-learning-from-doctor-edits)
- [Limitations](#limitations)
- [What I'd Do With More Time](#what-id-do-with-more-time)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Project Structure](#project-structure)

---

## Overview

This project implements a LangGraph-based agentic loop that:

- Ingests one or more patient source-note PDFs (text-based or scanned)
- Extracts structured clinical facts using Groq LLM
- Performs deterministic medication reconciliation
- Flags missing, pending, contradictory, or unreconciled data
- Produces a structured discharge-summary **draft** for clinician review

**Tech stack:**

| Component | Technology |
|-----------|------------|
| Agent loop | LangGraph |
| LLM extraction | Groq API |
| PDF text extraction | PyMuPDF, pdfplumber, pypdf |
| OCR fallback | pdf2image + pytesseract |
| Medication reconciliation | Deterministic Python tools |
| Safety checks | Rule-based review flags |

---

## Agent Loop Design

The agent runs as a LangGraph `plan → act → assess → re-plan` loop. At each iteration it inspects the current state and selects the next action from:

```
ingest_pdfs
extract_clinical_facts
reconcile_medications
check_conflicts
safety_review
escalate_review_flags
draft_summary
finish
```

This is **not** a fixed pipeline. The agent re-plans based on tool results:

- If a PDF has no selectable text → OCR fallback is triggered automatically
- If medication lists are incomplete → the agent escalates instead of silently resolving
- If two notes disagree → a conflict flag is raised and surfaced in the draft
- A hard step cap prevents infinite loops

**PDF & OCR hybrid strategy:**

1. PyMuPDF — fast selectable text extraction
2. pdfplumber — fallback / table-aware extraction
3. pypdf — lightweight fallback
4. pytesseract — OCR only for pages with weak or empty text

Long PDFs are chunked before LLM calls so no content is silently truncated.

---

## No-Fabrication Guardrail

> **No source evidence → no clinical fact.**

Every extracted fact must include a source (document + page). If a required field cannot be supported by the source text, it is marked:

```
MISSING - clinician review required
```

- Pending results remain pending
- Conflicting facts are flagged, not resolved arbitrarily
- The final output is always labeled: **AI-generated draft for clinician review**

---

## Failure & Conflict Handling

The agent handles failures explicitly rather than silently degrading:

| Failure Type | Behavior |
|---|---|
| PDF read failure | Document flagged in trace |
| OCR unavailable | Failure recorded in trace |
| Groq API unavailable | Falls back to conservative heuristics |
| Required facts missing | Review flags generated |
| Conflicting notes | Conflict flag raised |
| Incomplete medication list | Medication reconciliation marked incomplete |

Each step emits a trace entry with: `rationale`, `action chosen`, `inputs`, `result`, and `next decision` — making the agent fully auditable.

**Medication reconciliation** compares admission vs. discharge medications and flags:
- Added / stopped / changed medications
- Undocumented change reasons
- Incomplete medication lists

A mocked drug-interaction checker is included (demonstrates the tool interface; replace with Lexicomp, Micromedex, or an RxNorm/RxNav-based service in production).

---

## Part 2: Learning From Doctor Edits

### Reward Signal

Edit burden is used as the reward signal:

```
reward = 1 - normalized_edit_distance(agent_draft, doctor_edited_draft)
```

Section-level metrics are also tracked: `section_match_rate`, `missing_field_correction_rate`, `medication_correction_rate`, `unsupported_fact_penalty`.

**Safety penalty:** Reducing edits by becoming vague or omitting hard information receives a strong negative reward. The no-fabrication guardrail is preserved regardless of edit distance.

### Simulated Reviewer

Because real doctor edits are unavailable, a simulated reviewer applies a hidden editing policy (e.g., normalise medication formatting, move labs into investigations, flag unclear medication tables). This produces synthetic `(agent_draft, edited_draft)` pairs.

### Learning Mechanism

**Correction-memory learning** — when the reviewer edits a draft, structured correction rules are stored:

```json
{
  "pattern": "labs listed under procedures",
  "correction": "separate procedures from investigations"
}
```

Future prompts receive this correction memory so the agent avoids repeating mistakes — without fine-tuning on small synthetic data and without compromising the safety guarantees.

### Improvement Curve (Held-out Synthetic Set)

| Iteration | Expected Behaviour |
|---|---|
| 0 | Baseline draft |
| 1 | Corrections added to memory |
| 2 | Fewer repeated formatting errors |
| 3 | Lower edit distance on held-out cases |

Metrics tracked: average normalised edit distance, section match rate, unsupported facts, unresolved medication issues, correctly preserved review flags.

---

## Limitations

- OCR quality depends on scan quality — handwriting, rotated pages, or noisy drug charts may produce incomplete text
- The heuristic fallback is intentionally limited; full extraction requires the Groq LLM path
- The mocked drug-interaction checker is not clinically complete
- The simulated reviewer is not a substitute for real clinician feedback
- Optimising for fewer edits can be dangerous; safety penalties mitigate but do not eliminate this risk

---

## What I'd Do With More Time

- Integrate a real medication safety API (Lexicomp / Micromedex / RxNorm)
- Build a larger synthetic evaluation set
- Add doctor-edit memory with section-specific correction rules
- Improve OCR preprocessing and table extraction for drug charts
- Add source-quote validation (each extracted claim linked to verbatim source text)
- Use best-of-N draft selection with a learned reward model
- Build a clinician review UI
- Add a persistent OCR cache and page classifier to skip irrelevant administrative pages
- Track performance over time by patient type and document quality

---

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager
- A [Groq API key](https://console.groq.com/)
- Tesseract OCR (see platform-specific instructions below)
- Poppler (Windows only — see below)

---

### 🪟 Windows Setup

#### Step 1 — Install Tesseract

1. Open this link: [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
2. Download the 64-bit installer, for example:
   ```
   tesseract-ocr-w64-setup-5.5.0.20241111.exe
   ```
3. Run the `.exe` and use the default install folder:
   ```
   C:\Program Files\Tesseract-OCR
   ```
4. When prompted for languages, select at least **English**. Select additional languages if your PDFs may contain them.

#### Step 2 — Add Tesseract to PATH

1. Open **Windows Search → Environment Variables → Edit the system environment variables**
2. Click **Environment Variables → System variables → Path → Edit → New**
3. Add:
   ```
   C:\Program Files\Tesseract-OCR
   ```
4. Click **OK** on all windows.

#### Step 3 — Install Poppler

`pdf2image` requires Poppler to convert PDF pages to images.

1. Download Poppler for Windows from: [https://github.com/oschwartz10612/poppler-windows/releases](https://github.com/oschwartz10612/poppler-windows/releases)
2. Download the latest `.zip` and extract it somewhere like:
   ```
   C:\poppler
   ```
3. Locate the `bin` folder inside. It will look like one of these:
   ```
   C:\poppler\Library\bin
   C:\poppler-24.xx.x\Library\bin
   ```
4. Add that `bin` folder to PATH using the same steps as above.

---

### 🐧 Linux / macOS Setup

```bash
# Ubuntu / Debian
sudo apt install tesseract-ocr poppler-utils

# macOS (Homebrew)
brew install tesseract poppler
```

---

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/discharge-summary-agent.git
cd discharge-summary-agent

# 2. Create and activate a virtual environment
uv venv
source .venv/bin/activate       # Linux / macOS
# .venv\Scripts\activate        # Windows

# 3. Install dependencies
uv pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Open .env and fill in your GROQ_API_KEY
```

#### `.env` file

Copy `.env.example` to `.env` and set your values:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

OCR_LANG=eng
OCR_DPI=300
```

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key — get one at [console.groq.com](https://console.groq.com/) |
| `GROQ_MODEL` | Groq model to use (default: `llama-3.3-70b-versatile`) |
| `OCR_LANG` | Tesseract language code (default: `eng`) |
| `OCR_DPI` | DPI for PDF-to-image conversion (default: `300`) |

---

## Usage

### Run on a patient PDF

```bash
python -u main.py "data/patients/patient 2 (1).pdf" \
  --out "outputs/patient_2_discharge_summary.md" \
  --trace "outputs/patient_2_trace.json" \
  --verbose
```

**Windows (Command Prompt):**

```cmd
python -u main.py "data\patients\patient 2 (1).pdf" --out "outputs\patient_2_discharge_summary.md" --trace "outputs\patient_2_trace.json" --verbose
```

### Arguments

| Argument | Description |
|---|---|
| `<pdf_path>` | Path to the patient source-note PDF (required) |
| `--out` | Output path for the discharge summary markdown (default: `outputs/summary.md`) |
| `--trace` | Output path for the step trace JSON (default: `outputs/trace.json`) |
| `--verbose` | Print agent reasoning and step decisions to stdout |

### Output files

After running, the `outputs/` folder will contain:

```
outputs/
├── patient_2_discharge_summary.md   # Structured discharge summary draft
└── patient_2_trace.json             # Step-by-step agent trace (auditable)
```

The discharge summary is always prefixed with:

```
⚠️  AI-GENERATED DRAFT — FOR CLINICIAN REVIEW ONLY. NOT A FINALIZED CLINICAL DOCUMENT.
```

---

## Project Structure

```
discharge-summary-agent/
├── main.py                      # Entry point — parses args, runs agent
├── discharge_agent/
│   ├── __init__.py
│   ├── cli.py                   # CLI argument parsing
│   ├── graph.py                 # LangGraph agent loop (plan → act → assess → re-plan)
│   ├── llm.py                   # Groq LLM client setup
│   ├── models.py                # Pydantic state and data models
│   ├── prompts.py               # LLM prompt templates
│   └── tools.py                 # All agent tools (ingest, extract, reconcile, flag)
├── data/
│   └── patients/                # Input PDFs (not committed to repo)
│       └── patient 2 (1).pdf
├── outputs/                     # Generated summaries and traces
│   ├── discharge_summary_draft.md
│   └── agent_trace.json
├── tests/                       # Test suite
├── .env.example                 # Environment variable template
├── .gitignore
├── .python-version
├── main.py
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## License

MIT