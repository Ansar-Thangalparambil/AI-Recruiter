"""
rank.py — AI Hiring Ranking Pipeline (Submission Entrypoint)
India.Runs Hackathon | Data & AI Challenge

Usage:
  python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import os
import sys
import argparse
import json
import re
import csv
from pathlib import Path
from datetime import datetime
import numpy as np

# Ensure project root is in python path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import docx
except ImportError:
    pass

from sentence_transformers import SentenceTransformer
from src.engine import (
    is_honeypot,
    build_candidate,
    score_skills,
    score_redrob,
    score_experience,
    W_SEMANTIC,
    W_SKILLS,
    W_REDROB,
    W_EXPERIENCE
)

# Consulting firms check
CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "tata consultancy services", "wipro limited", "infosys limited",
    "accenture services", "cognizant technology solutions", "tech mahindra",
    "hcltech", "hcl technologies", "ltts", "l&t technology services"
}

# Irrelevant titles
IRRELEVANT_TITLES = {
    "marketing manager", "sales manager", "ui/ux designer", "accountant",
    "support", "hr manager", "recruiter", "financial analyst", "content writer",
    "business analyst", "mechanical engineer", "civil engineer", "operations manager",
    "sales representative", "customer service", "admin", "executive assistant",
    "marketing executive", "graphic designer", "office assistant", "social media manager"
}

def load_jd_text(jd_path):
    """Load Job Description text from a Word document or fallback text."""
    path = Path(jd_path)
    if not path.exists():
        # Check alternative path
        alt_path = PROJECT_ROOT / "data" / "job_description.docx"
        if alt_path.exists():
            path = alt_path
        else:
            # Fallback text
            return (
                "We are looking for a Senior Machine Learning Engineer with experience in "
                "NLP, LLMs, and production ML systems. Must have strong Python skills, "
                "experience with PyTorch or TensorFlow, and familiarity with MLOps tools "
                "like MLflow or Weights & Biases. Experience with data pipelines (Spark, "
                "Airflow) is a plus. 5+ years of experience preferred."
            )

    if path.suffix.lower() == ".docx":
        try:
            doc = docx.Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            print(f"Warning: Failed to parse docx job description: {e}")
            return ""
    else:
        return path.read_text(encoding="utf-8")

def parse_date(date_str):
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None

def has_only_worked_at_consulting_firms(raw):
    """Checks if the candidate has spent their entire career at consulting firms."""
    career = raw.get("career_history", [])
    if not career:
        return False
    
    all_consulting = True
    for job in career:
        comp = (job.get("company") or "").lower().strip()
        comp_clean = re.sub(r"\b(limited|ltd|inc|corp|services|co|plc)\b", "", comp).strip()
        is_consulting = False
        for firm in CONSULTING_FIRMS:
            if firm in comp or firm in comp_clean:
                is_consulting = True
                break
        if not is_consulting:
            all_consulting = False
            break
            
    return all_consulting

def compute_heuristic_score(raw, jd_words):
    """Computes a fast heuristic score for candidates."""
    p = raw.get("profile", {})
    title = (p.get("current_title") or "").lower().strip()
    headline = (p.get("headline") or "").lower().strip()
    
    # 1. Title relevance
    title_score = 0.0
    if any(kw in title for kw in ["machine learning", "ml", "nlp", "llm", "deep learning"]):
        title_score += 15.0
        if any(sk in title for sk in ["senior", "lead", "principal", "staff", "architect"]):
            title_score += 5.0
    elif "data scientist" in title or "data science" in title:
        title_score += 10.0
    elif "software engineer" in title or "backend" in title or "developer" in title:
        title_score += 5.0
        
    # Check for irrelevant titles (huge penalty)
    is_irrelevant = False
    for irr in IRRELEVANT_TITLES:
        if irr in title:
            is_irrelevant = True
            break
    if is_irrelevant:
        title_score -= 25.0

    # 2. Skill matches
    skills = raw.get("skills", [])
    skills_score = 0.0
    for s in skills:
        name = s.get("name", "").lower().strip()
        if name in jd_words:
            prof = s.get("proficiency", "beginner").lower()
            prof_mult = {"expert": 1.5, "advanced": 1.2, "intermediate": 0.8}.get(prof, 0.4)
            endorsements = min(s.get("endorsements", 0), 50)
            skills_score += prof_mult * (1.0 + endorsements / 50.0)

    # 3. Experience years
    years = float(p.get("years_of_experience") or 0.0)
    if 5 <= years <= 9:
        exp_score = 10.0
    elif 3 <= years < 5 or 9 < years <= 14:
        exp_score = 5.0
    elif years >= 15:
        exp_score = 2.0
    else:
        exp_score = -5.0

    # 4. Redrob signals
    sig = raw.get("redrob_signals", {})
    completeness = sig.get("profile_completeness_score", 0)
    open_to_work = sig.get("open_to_work_flag", False)
    signal_score = (completeness / 100.0) * 5.0 + (5.0 if open_to_work else 0.0)

    # 5. Consulting firm check
    only_consulting = has_only_worked_at_consulting_firms(raw)
    consulting_penalty = -15.0 if only_consulting else 0.0

    # Combine everything
    total_heuristic = title_score + skills_score * 2.0 + exp_score + signal_score + consulting_penalty
    return total_heuristic

def generate_reasoning(cand, matched_skills, years, has_prod):
    """Generates fact-based, dynamic 1-2 sentence justification for the rank."""
    p = cand.get("profile", {})
    name = p.get("anonymized_name", "Candidate")
    title = p.get("current_title", "Software Engineer")
    
    # Skills substring
    skills_str = ", ".join(matched_skills[:3]) if matched_skills else ""
    
    # Sentence 1: Profile and role alignment
    if "machine learning" in title.lower() or "ml" in title.lower():
        s1 = f"As a seasoned {title} with {years} years of experience, {name} brings solid ML engineering expertise."
    elif "data scientist" in title.lower():
        s1 = f"{name} has a strong background as a {title} over {years} years, matching the required quantitative skillset."
    else:
        s1 = f"{name} is a {title} with {years} years of experience, demonstrating strong engineering fundamentals."

    # Sentence 2: Match details and availability
    s2_parts = []
    if skills_str:
        s2_parts.append(f"shows hands-on proficiency in key technologies like {skills_str}")
    else:
        s2_parts.append("possesses strong general software developer competencies")
        
    if has_prod:
        s2_parts.append("with proven experience deploying models and pipelines in production")
    else:
        s2_parts.append("with exposure to scalable data pipelines")
        
    sig = cand.get("redrob_signals", {})
    if sig.get("open_to_work_flag", False):
        s2_parts.append("and is actively open to new opportunities")

    s2 = ", ".join(s2_parts).capitalize() + "."
    return f"{s1} {s2}"

def main():
    parser = argparse.ArgumentParser(description="Rank candidates against job description.")
    parser.add_argument("--candidates", type=str, required=True, help="Path to candidates.json or candidates.jsonl")
    parser.add_argument("--out", type=str, required=True, help="Path to output CSV file")
    args = parser.parse_args()

    print(f"Loading job description...")
    jd_text = load_jd_text("data/job_description.docx")
    jd_lower = jd_text.lower()
    jd_words = set(re.findall(r"\b\w{3,}\b", jd_lower))

    print(f"Reading candidates dataset from {args.candidates}...")
    candidates = []
    is_jsonl = args.candidates.endswith(".jsonl")

    if is_jsonl:
        with open(args.candidates, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    else:
        with open(args.candidates, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                candidates = data
            else:
                candidates = [data]

    print(f"Loaded {len(candidates)} candidates. Filtering honeypots and applying heuristics...")
    
    valid_candidates = []
    for cand in candidates:
        # Check honeypot
        if is_honeypot(cand):
            continue
            
        heur_score = compute_heuristic_score(cand, jd_words)
        valid_candidates.append((cand, heur_score))

    # Sort by heuristic descending and take the top 1500 candidates
    valid_candidates.sort(key=lambda x: x[1], reverse=True)
    top_candidates = valid_candidates[:1500]
    
    print(f"Selected top {len(top_candidates)} candidates for deep neural ranking.")

    # Initialize SentenceTransformer
    print("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Build candidate records and embedding texts
    top_records = []
    top_texts = []
    for cand, heur in top_candidates:
        record = build_candidate(cand)
        top_records.append((cand, record))
        top_texts.append(record.embedding_text)

    # Encode query and candidates
    print("Computing embeddings...")
    jd_emb = model.encode(jd_text, normalize_embeddings=True)
    cand_embs = model.encode(top_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)

    # Calculate semantic scores
    semantic_scores = np.dot(cand_embs, jd_emb)

    # Re-rank and calculate final blended scores
    print("Re-ranking and applying behavioral signal multipliers...")
    final_list = []
    for i, (cand, record) in enumerate(top_records):
        sem_score = float(semantic_scores[i])
        
        # Calculate other dimensions
        skills_score, matched = score_skills(record, jd_text)
        redrob_score          = score_redrob(record.redrob_signals)
        experience_score      = score_experience(record, jd_text)

        # Base blended score
        base_score = (
            W_SEMANTIC   * sem_score      +
            W_SKILLS     * skills_score   +
            W_REDROB     * redrob_score   +
            W_EXPERIENCE * experience_score
        )

        # Apply specific modifiers from JD guidelines
        p = cand.get("profile", {})
        sig = cand.get("redrob_signals", {})
        
        # 1. Inactivity penalty (last_active_date)
        inactivity_mult = 1.0
        last_active_str = sig.get("last_active_date")
        if last_active_str:
            try:
                la_date = parse_date(last_active_str)
                if la_date:
                    days_inactive = (datetime(2026, 6, 22) - la_date).days
                    if days_inactive > 180:
                        inactivity_mult = 0.7
                    elif days_inactive > 90:
                        inactivity_mult = 0.85
            except Exception:
                pass
                
        # 2. Recruiter response rate penalty
        response_rate = sig.get("recruiter_response_rate", 1.0)
        response_mult = 1.0
        if response_rate < 0.15:
            response_mult = 0.7
        elif response_rate < 0.30:
            response_mult = 0.85

        # 3. Title fit penalty
        title_mult = 1.0
        title_lower = (p.get("current_title") or "").lower()
        for irr in IRRELEVANT_TITLES:
            if irr in title_lower:
                title_mult = 0.2
                break

        # 4. Consulting firm penalty
        only_consulting = has_only_worked_at_consulting_firms(cand)
        consulting_mult = 0.5 if only_consulting else 1.0

        # 5. Production experience boost
        has_prod = False
        prod_keywords = ["production", "deploy", "scale", "serving", "latency", "pipeline", "kubernetes", "docker", "airflow", "spark"]
        career_desc_all = " ".join(j.get("description", "") or "" for j in cand.get("career_history", [])).lower()
        if any(pk in career_desc_all for pk in prod_keywords):
            has_prod = True
        prod_mult = 1.1 if has_prod else 1.0

        # Final calculated score
        final_score = base_score * inactivity_mult * response_mult * title_mult * consulting_mult * prod_mult
        final_score = min(1.0, max(0.0, final_score))

        final_list.append({
            "candidate_id": record.candidate_id,
            "score": round(final_score, 4),
            "matched_skills": matched,
            "years": record.years_experience,
            "has_prod": has_prod,
            "raw_candidate": cand
        })

    # Sort final candidates
    # Secondary deterministic sort by candidate_id ascending for equal scores (required by validate_submission.py)
    final_list.sort(key=lambda x: (-x["score"], x["candidate_id"]))

    # Keep top 100
    top_100 = final_list[:100]

    # Write to CSV
    print(f"Writing top 100 shortlist to {args.out}...")
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        # Header
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        for idx, item in enumerate(top_100, 1):
            reasoning = generate_reasoning(
                item["raw_candidate"], 
                item["matched_skills"], 
                item["years"], 
                item["has_prod"]
            )
            writer.writerow([
                item["candidate_id"],
                idx,
                f"{item['score']:.4f}",
                reasoning
            ])

    print("Ranking script executed successfully!")

if __name__ == "__main__":
    main()
