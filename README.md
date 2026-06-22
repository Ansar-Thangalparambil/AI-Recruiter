# AI Brain for Modern Hiring (India.Runs Hackathon)

This repository contains the source code, user interface, and implementation of the **Intelligent Candidate Discovery & Ranking Challenge** for the **Redrob / India.Runs Data & AI Hackathon**.

---

## 🎯 Project Requirements & Agenda

The core objective of this project is to build a localized ranking engine that parses, matches, and ranks candidate profiles against a target job description (JD) to produce a curated shortlist of the **top 100 best-fit candidates**.

The challenge is designed to simulate a production-grade recruiting database matching system, focusing heavily on **latency-quality tradeoffs**, **reproducibility under tight hardware constraints**, and **behavioral signal analysis** rather than simple keyword matching.

### 📝 Submission Specifications
The final submission must be a CSV file with the following characteristics:
*   **Filename**: Your registered participant ID with `.csv` extension (e.g., `team_xxx.csv`).
*   **Encoding**: UTF-8.
*   **Format**: Exactly 100 candidate data rows plus 1 header row.
*   **Required Columns (in this order)**:
    1.  `candidate_id`: String in `CAND_XXXXXXX` format.
    2.  `rank`: Integer from 1 to 100 (each rank must appear exactly once).
    3.  `score`: Float indicating the match score. Must be non-increasing with rank (i.e. Rank 1 score $\ge$ Rank 2 score $\ge$ ... $\ge$ Rank 100 score).
    4.  `reasoning`: A 1-2 sentence honest, fact-based justification for the rank.
*   **Tie-breaking**: Ties in score are allowed, but ranks must still be unique. Ties should be resolved deterministically using a secondary model signal or by sorting `candidate_id` in ascending lexicographical order.

---

## ⚙️ Compute & Operational Constraints

In production, recruiting engines match candidates across huge databases (e.g., 200,000+ profiles). Therefore, the ranking process must run locally without external cloud-hosted LLM APIs.

Submissions are verified inside a sandboxed Docker container with the following limits:

| Constraint | Limit | Details / Enforcement |
| :--- | :--- | :--- |
| **Total Runtime** | $\le$ 5 minutes | Wall-clock time to index and rank the candidate pool. |
| **Memory** | $\le$ 16 GB RAM | Engine will be killed if memory usage exceeds this. |
| **Compute** | CPU-only | No GPU usage allowed during the ranking pipeline. |
| **Network** | Offline (Disabled) | No external calls during ranking (no OpenAI, Anthropic, Gemini, etc.). |
| **Disk Space** | $\le$ 5 GB | Intermediate state size. |

> [!IMPORTANT]
> A single reproduction command must generate the submission CSV directly from the candidates JSONL file. E.g.:
> `python rank.py --candidates ./candidates.jsonl --out ./submission.csv`
> (Pre-computation of embeddings or local models is allowed, but the final ranking run must fit the 5-minute limit on CPU).

---

## 🔍 Scoring & Evaluation Stages

### Evaluation Metrics
Submissions are evaluated against a hidden ground truth dataset using a weighted composite score:
$$\text{Final Composite} = 0.50 \times \text{NDCG@10} + 0.30 \times \text{NDCG@50} + 0.15 \times \text{MAP} + 0.05 \times \text{P@10}$$

*   **NDCG**: Normalized Discounted Cumulative Gain (evaluates ranking relevance).
*   **MAP**: Mean Average Precision.
*   **P@10**: Precision at Rank 10.
*   *Tie-breaker*: Ties in composite score are resolved by higher **P@5**, then **P@10**, then the earliest submission timestamp.

### 5-Stage Evaluation Pipeline
1.  **Format Validation**: Auto-validator runs immediately on upload to check rows, ranks, candidate IDs, and column names.
2.  **Scoring**: Composite score is calculated against the hidden ground truth after submissions close.
3.  **Code Reproduction & Honeypot Check**: Reproducibility is checked inside the sandbox container. Honeypot rate is calculated.
4.  **Manual Review**: Organizers check git commit history authenticity (showing iteration), code quality, and reasoning column quality (hallucinations, templated lines, or empty fields are penalized).
5.  **Defend-Your-Work Interview**: 30-minute video technical review explaining design choices, model logic, and code.

---

## 🚨 Honeypots & Trap Candidates Warning

To prevent participants from submitting keyword-stuffed matches or simple embedding-only queries, the candidate pool includes **~80 Honeypot Profiles**:
*   **Impossible Profiles**: E.g., a candidate claiming 8 years of experience at a company founded only 3 years ago, or declaring "expert" proficiency in 10 advanced skills with 0 years of experience.
*   **Ground Truth Penalty**: These honeypots have a relevance tier of `0` in the ground truth.
*   **Disqualification**: Any submission with a **honeypot rate > 10% in the top 100** is automatically disqualified.
*   **Mitigation**: The system's parsing and scoring engine must naturally detect and exclude profiles with inconsistent experience, invalid contact details, or anomalous skills-to-experience ratios.

---

## 📡 The 23 Redrob Behavioral Signals

Candidate quality and availability go beyond static resume details. The dataset contains 23 behavioral platform signals for each candidate profile. Ranking systems can use these as multipliers or modifiers for matching:

| # | Signal | Range / Type | What it Measures |
| :--- | :--- | :--- | :--- |
| **1** | `profile_completeness_score` | 0 - 100 | Percentage of profile filled in. |
| **2** | `signup_date` | Date String | Account creation date. |
| **3** | `last_active_date` | Date String | Last login timestamp. |
| **4** | `open_to_work_flag` | Boolean | Declared active availability status. |
| **5** | `profile_views_received_30d` | Integer $\ge$ 0 | Recruiter views in the last 30 days. |
| **6** | `applications_submitted_30d` | Integer $\ge$ 0 | Recent applications count. |
| **7** | `recruiter_response_rate` | 0.0 - 1.0 | Fraction of recruiter messages replied to. |
| **8** | `avg_response_time_hours` | Float $\ge$ 0 | Median response latency. |
| **9** | `skill_assessment_scores` | Dict[str, 0-100] | Per-skill verified assessment scores. |
| **10** | `connection_count` | Integer $\ge$ 0 | Platform connections count. |
| **11** | `endorsements_received` | Integer $\ge$ 0 | Skill endorsements count. |
| **12** | `notice_period_days` | 0 - 180 | Declared notice period. |
| **13** | `expected_salary_range_inr_lpa` | Dict[min, max] | Expected annual salary in LPA. |
| **14** | `preferred_work_mode` | Enum | onsite/hybrid/remote/flexible. |
| **15** | `willing_to_relocate` | Boolean | Willingness to move. |
| **16** | `github_activity_score` | -1 to 100 | GitHub contribution activity (-1 if unlinked). |
| **17** | `search_appearance_30d` | Integer $\ge$ 0 | Search presence in recruiter views. |
| **18** | `saved_by_recruiters_30d` | Integer $\ge$ 0 | Recruiter bookmark count. |
| **19** | `interview_completion_rate` | 0.0 - 1.0 | Attendance rate for scheduled interviews. |
| **20** | `offer_acceptance_rate` | -1.0 - 1.0 | Past offer acceptance rate (-1 if none). |
| **21** | `verified_email` | Boolean | Stated email is verified. |
| **22** | `verified_phone` | Boolean | Stated phone is verified. |
| **23** | `linkedin_connected` | Boolean | LinkedIn integration status. |

---

## 📁 Repository Structure

```
india-runs-hiring-ai/
├── data/                                     # Core challenge data and verification rules
│   ├── candidates.jsonl                      # Full candidate dataset (100k records, ~487 MB) [Git Ignored]
│   ├── sample_candidates.json                # Light sample subset (50 records) for fast development
│   ├── job_description.docx                  # Target JD file to rank candidates against
│   ├── redrob_signals_doc.docx               # Documentation of behavioral signals
│   ├── candidate_schema.json                 # Candidate profile JSON validation schema
│   ├── submission_spec.docx                  # Rules, criteria, and format constraints specification
│   ├── submission_metadata_template.yaml     # Metadata configuration for repository upload
│   ├── sample_submission.csv                 # Target format verification sample
│   └── validate_submission.py                # Official evaluation validation checking script
├── src/                                      # Application modules
│   ├── __init__.py                           # Module root initializer
│   ├── app.py                                # Streamlit visual dashboard (theme, tab navigation, CSV exports)
│   ├── engine.py                             # Backend indexer, persistent vector store (ChromaDB), ranking model
│   └── parser.py                             # Resume PDF text parser and extractor
├── chroma_db/                                # Persistent vector index files [Git Ignored]
├── requirements.txt                          # Pip requirements package list
├── .gitignore                                # Version control configuration excluding large datasets
└── README.md                                 # Project Spec & Documentation (this file)
```

---

## 🛠️ Setup & Installation

### Step 1: Clone the Repo
```bash
git clone <repository-url>
cd india-runs-hiring-ai
```

### Step 2: Configure Virtual Environment
**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Workflows

### 1. Launching the Interactive UI
Launch the visual recruiting platform designed for recruiters:
```bash
streamlit run src/app.py
```

### 2. Standalone Scoring & Re-ranking Run
Run the AI engine logic directly on candidate dataset samples:
```bash
python src/engine.py
```

### 3. Extracting Resume Text
Extract text and statistics from test resume PDFs:
```bash
python src/parser.py data/
```

### 4. Running Submission Validation
Check a candidate shortlist export for structural errors before uploading:
```bash
python data/validate_submission.py your_team_name.csv
```

---

## 🛡️ Git Best Practices & Rules

Due to GitHub's **100 MB** file constraints:
*   The raw full dataset `data/candidates.jsonl` (~487 MB) is **Git ignored** in `.gitignore` to avoid blocking repository updates.
*   The dynamically generated vector database caches `chroma_db/` and Python runtime objects are excluded to ensure clean git tracking.
# IndiaRunsAI
