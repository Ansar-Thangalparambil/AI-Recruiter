"""
engine.py — AI Hiring Brain
India.Runs Hackathon | Data & AI Challenge

Responsibilities:
  1. Load candidates from SQLite database for a specific job
  2. Build rich text embeddings per candidate
  3. Store & query vectors in ChromaDB (scoped per job ID)
  4. Score candidates with weighted blend:
       - Semantic similarity  (40%)
       - Skills match         (25%)
       - Redrob signals       (20%)
       - Experience fit       (15%)
  5. Honeypot/Trap candidate filter
  6. PII anonymization
  7. Return ranked shortlist with justifications
"""

import os
import re
import json
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # fast, good quality, runs locally
CHROMA_COLLECTION = "candidates"
DEFAULT_TOP_K     = 20                    # candidates to retrieve from vector search
DEFAULT_FINAL_K   = 10                    # final shortlist size after re-ranking

# Score weights (must sum to 1.0)
W_SEMANTIC    = 0.40
W_SKILLS      = 0.25
W_REDROB      = 0.20
W_EXPERIENCE  = 0.15


# ── Data containers ───────────────────────────────────────────────────────────
@dataclass
class CandidateRecord:
    """Normalized candidate object built from raw JSONL record."""
    candidate_id:      str
    anonymized_name:   str
    headline:          str
    summary:           str
    location:          str
    country:           str
    years_experience:  float
    current_title:     str
    current_company:   str
    skills:            list[dict]        # [{name, proficiency, endorsements, duration_months}]
    career_history:    list[dict]        # [{company, title, description, ...}]
    education:         list[dict]        # [{institution, degree, field_of_study, ...}]
    certifications:    list[dict]
    redrob_signals:    dict
    embedding_text:    str               # pre-built text fed to the embedder
    resume_text:       str = ""
    raw:               dict = field(default_factory=dict, repr=False)


@dataclass
class ScoredCandidate:
    """A candidate with all scoring dimensions computed."""
    record:            CandidateRecord
    semantic_score:    float   # 0-1  cosine similarity to JD
    skills_score:      float   # 0-1  skill overlap quality
    redrob_score:      float   # 0-1  platform engagement/verification signals
    experience_score:  float   # 0-1  years + career relevance
    final_score:       float   # 0-1  weighted blend
    matched_skills:    list[str] = field(default_factory=list)
    justification:     str = ""
    is_honeypot:       bool = False


# ── PII Anonymization ─────────────────────────────────────────────────────────
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(r"(\+?\d[\d\s\-().]{7,}\d)")
_URL_RE   = re.compile(r"https?://\S+|www\.\S+")

def anonymize_text(text: str, name: str = "") -> str:
    """Strip PII from free text."""
    if not text:
        return text
    if name:
        text = text.replace(name, "[CANDIDATE]")
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _URL_RE.sub("[URL]", text)
    return text


# ── Honeypot Detection Logic ──────────────────────────────────────────────────
def is_honeypot(raw: dict) -> bool:
    """
    Scans a raw candidate profile for structural discrepancies indicating a honeypot:
    1. Expert/advanced skill proficiency but 0 duration of use.
    2. Zero total years of experience but claiming expert/advanced skills.
    3. Employment duration exceeding time span of dates, or impossible tenure.
    """
    if not raw:
        return False
        
    profile = raw.get("profile", {})
    years_exp = float(profile.get("years_of_experience") or 0.0)
    skills = raw.get("skills", [])
    career = raw.get("career_history", [])

    # 1. Expert/advanced skills with 0 months of use
    for s in skills:
        prof = s.get("proficiency", "").lower()
        dur = s.get("duration_months", 0)
        if prof in ["expert", "advanced"] and dur == 0:
            return True

    # 2. 0 years experience but has expert/advanced skills
    expert_skills = [s for s in skills if s.get("proficiency", "").lower() in ["expert", "advanced"]]
    if years_exp == 0 and expert_skills:
        return True

    # 3. Date inconsistencies
    for job in career:
        start = job.get("start_date")
        end = job.get("end_date")
        dur = job.get("duration_months", 0)
        
        # Impossible tenure (> 50 years = 600 months)
        if dur > 600:
            return True

        if start and end:
            try:
                d1 = datetime.strptime(start, "%Y-%m-%d")
                d2 = datetime.strptime(end, "%Y-%m-%d")
                if d1 > d2:
                    return True
                
                # Check if duration claims are far greater than calendar span
                calendar_months = (d2.year - d1.year) * 12 + (d2.month - d1.month)
                if dur > calendar_months + 12:  # allow 1 year cushion for overlapping
                    return True
            except Exception:
                pass
                
    return False


# ── Candidate builder ─────────────────────────────────────────────────────────
def build_candidate(raw: dict) -> CandidateRecord:
    """
    Parse a raw JSON candidate dict into a CandidateRecord.
    Handles missing/null fields gracefully.
    """
    p   = raw.get("profile", {})
    sig = raw.get("redrob_signals", {})

    # Build rich embedding text — this is what gets vectorized
    skill_names = [s["name"] for s in raw.get("skills", [])]
    skill_str   = ", ".join(skill_names)

    career_descs = " ".join(
        j.get("description", "") or ""
        for j in raw.get("career_history", [])
    )

    edu_str = " ".join(
        f"{e.get('degree','')} {e.get('field_of_study','')} {e.get('institution','')}"
        for e in raw.get("education", [])
    )

    cert_str = " ".join(
        c.get("name", "") for c in raw.get("certifications", [])
    )

    embedding_text = (
        f"Title: {p.get('current_title', '')}\n"
        f"Headline: {p.get('headline', '')}\n"
        f"Summary: {p.get('summary', '')}\n"
        f"Skills: {skill_str}\n"
        f"Experience: {career_descs}\n"
        f"Education: {edu_str}\n"
        f"Certifications: {cert_str}"
    )

    return CandidateRecord(
        candidate_id     = raw.get("candidate_id", ""),
        anonymized_name  = p.get("anonymized_name", "Unknown"),
        headline         = p.get("headline", ""),
        summary          = p.get("summary", ""),
        location         = p.get("location", ""),
        country          = p.get("country", ""),
        years_experience = float(p.get("years_of_experience") or 0.0),
        current_title    = p.get("current_title", ""),
        current_company  = p.get("current_company", ""),
        skills           = raw.get("skills", []),
        career_history   = raw.get("career_history", []),
        education        = raw.get("education", []),
        certifications   = raw.get("certifications", []),
        redrob_signals   = sig,
        embedding_text   = embedding_text,
        resume_text      = raw.get("resume_text", ""),
        raw              = raw,
    )


# ── Dataset loader ─────────────────────────────────────────────────────────────
def load_candidates_jsonl(path: str, max_records: int = 0) -> list[CandidateRecord]:
    """Load candidates from a .jsonl file."""
    records = []
    path = Path(path)
    if not path.exists():
        logger.error(f"JSONL file not found: {path}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                records.append(build_candidate(raw))
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping line {i+1}: {e}")
            if max_records and len(records) >= max_records:
                break

    logger.info(f"✅ Loaded {len(records)} candidates from {path.name}")
    return records


def load_candidates_json(path: str) -> list[CandidateRecord]:
    """Load candidates from a .json array file."""
    path = Path(path)
    if not path.exists():
        logger.error(f"JSON file not found: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    records = [build_candidate(r) for r in data]
    logger.info(f"✅ Loaded {len(records)} candidates from {path.name}")
    return records


# ── ChromaDB vector store ──────────────────────────────────────────────────────
class CandidateVectorStore:
    """Wraps ChromaDB for candidate embedding storage & similarity search."""

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.model       = SentenceTransformer(EMBEDDING_MODEL)
        self.client      = chromadb.PersistentClient(path=persist_dir)
        self.collection  = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"🗄️  ChromaDB ready at '{persist_dir}' | "
            f"{self.collection.count()} docs in default collection"
        )

    def set_collection(self, collection_name: str) -> None:
        """Dynamically switch to a specific collection (e.g. per-job)."""
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"🔄 Switched vector collection to '{collection_name}' | "
            f"{self.collection.count()} docs in collection"
        )

    def index_candidates(
        self,
        candidates: list[CandidateRecord],
        batch_size: int = 64,
        reset: bool = False,
    ) -> None:
        """Embed and store candidates in the active ChromaDB collection."""
        if reset:
            col_name = self.collection.name
            try:
                self.client.delete_collection(col_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=col_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"🔄 Collection '{col_name}' reset.")

        # Find which IDs are already indexed
        existing_ids = set()
        if self.collection.count() > 0:
            existing = self.collection.get(include=[])
            existing_ids = set(existing["ids"])

        new_candidates = [c for c in candidates if c.candidate_id not in existing_ids]
        if not new_candidates:
            logger.info("✅ All candidates already indexed in active collection — skipping.")
            return

        logger.info(f"📥 Indexing {len(new_candidates)} new candidates into '{self.collection.name}'...")

        for start in range(0, len(new_candidates), batch_size):
            batch = new_candidates[start : start + batch_size]
            texts     = [c.embedding_text for c in batch]
            ids       = [c.candidate_id   for c in batch]
            metadatas = [
                {
                    "name":             c.anonymized_name,
                    "headline":         c.headline[:200],
                    "years_experience": c.years_experience,
                    "current_title":    c.current_title,
                    "location":         c.location,
                    "country":          c.country,
                }
                for c in batch
            ]

            embeddings = self.model.encode(texts, show_progress_bar=False).tolist()
            self.collection.add(
                ids=ids, embeddings=embeddings, metadatas=metadatas, documents=texts
            )
            logger.info(
                f"  ↳ Indexed batch {start//batch_size + 1} "
                f"({min(start+batch_size, len(new_candidates))}/{len(new_candidates)})"
            )

        logger.info(f"✅ Indexing complete. Total in active collection: {self.collection.count()}")

    def search(self, jd_text: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
        """Semantic search: embed JD text, find top_k closest candidates."""
        if self.collection.count() == 0:
            return []
        jd_embedding = self.model.encode([jd_text])[0].tolist()
        results = self.collection.query(
            query_embeddings=[jd_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["distances"],
        )
        ids       = results["ids"][0]
        distances = results["distances"][0]
        # Cosine distance to similarity conversion
        similarities = [max(0.0, 1.0 - d) for d in distances]
        return list(zip(ids, similarities))


# ── Scoring functions ──────────────────────────────────────────────────────────
def score_skills(candidate: CandidateRecord, jd_text: str) -> tuple[float, list[str]]:
    """Score candidate skills against JD text."""
    jd_lower = jd_text.lower()
    proficiency_weight = {"expert": 1.0, "advanced": 1.0, "intermediate": 0.7, "beginner": 0.4}

    matched = []
    total_weight = 0.0
    matched_weight = 0.0

    for skill in candidate.skills:
        name  = skill.get("name", "")
        prof  = skill.get("proficiency", "beginner").lower()
        endr  = min(skill.get("endorsements", 0), 50)  # cap at 50

        weight = proficiency_weight.get(prof, 0.4)
        # Small endorsement boost
        endorse_boost = (endr / 50) * 0.2
        effective_weight = weight + endorse_boost

        total_weight += effective_weight

        if name.lower() in jd_lower:
            matched.append(name)
            matched_weight += effective_weight

    if total_weight == 0:
        return 0.0, []

    raw_score = matched_weight / total_weight
    # Soft-cap matching
    score = min(raw_score * 2.5, 1.0)
    return round(score, 4), matched


def score_redrob(signals: dict) -> float:
    """Score candidate using Redrob platform engagement signals."""
    score = 0.0

    # Profile completeness: weight 0.25
    completeness = signals.get("profile_completeness_score", 0) / 100
    score += completeness * 0.25

    # Skill assessments: weight 0.30
    assessments = signals.get("skill_assessment_scores", {})
    if assessments:
        avg_assessment = sum(assessments.values()) / len(assessments) / 100
        score += avg_assessment * 0.30

    # Open to work: weight 0.10
    if signals.get("open_to_work_flag", False):
        score += 0.10

    # Interview completion rate: weight 0.15
    score += signals.get("interview_completion_rate", 0.0) * 0.15

    # GitHub activity: weight 0.10
    github = signals.get("github_activity_score", 0)
    if github > 0:
        score += (github / 100) * 0.10

    # Verified identity: weight 0.10
    if signals.get("verified_email", False):
        score += 0.05
    if signals.get("verified_phone", False):
        score += 0.05

    return round(min(score, 1.0), 4)


def score_experience(candidate: CandidateRecord, jd_text: str) -> float:
    """Score experience based on years of experience + career text relevance."""
    import math

    jd_lower = jd_text.lower()
    jd_words = set(re.findall(r"\b\w{4,}\b", jd_lower))  # 4+ char words

    # Years score log-scaled (15 yrs cap)
    yrs = candidate.years_experience
    yrs_score = min(math.log1p(yrs) / math.log1p(15), 1.0)

    # Career description keyword overlap
    career_text = " ".join(
        (j.get("description") or "") + " " + (j.get("title") or "")
        for j in candidate.career_history
    ).lower()
    career_words = set(re.findall(r"\b\w{4,}\b", career_text))

    overlap = len(jd_words & career_words)
    overlap_score = min(overlap / max(len(jd_words), 1) * 3, 1.0)

    return round(yrs_score * 0.4 + overlap_score * 0.6, 4)


def build_justification(candidate: CandidateRecord, scored: "ScoredCandidate", jd_text: str) -> str:
    """Generate a concise, human-readable justification for the candidate's ranking."""
    if scored.is_honeypot:
        return (
            f"⚠️ **FLAGGED PROFILE**: System detected anomalous and conflicting claims in profile. "
            f"Disqualified to prevent rating trap honeypots."
        )

    lines = []
    # Headline
    lines.append(f"**{candidate.anonymized_name}** — {candidate.headline}")
    lines.append(f"📍 {candidate.location}, {candidate.country} | "
                 f"🕐 {candidate.years_experience} yrs exp | "
                 f"🏢 {candidate.current_title} @ {candidate.current_company}")

    # Score breakdown
    lines.append(
        f"\n**Score Breakdown:** "
        f"Semantic {scored.semantic_score:.0%} | "
        f"Skills {scored.skills_score:.0%} | "
        f"RedrOb {scored.redrob_score:.0%} | "
        f"Experience {scored.experience_score:.0%} | "
        f"**Final {scored.final_score:.0%}**"
    )

    # Matched skills
    if scored.matched_skills:
        lines.append(f"✅ **Matched Skills:** {', '.join(scored.matched_skills[:8])}")

    # Profile summary (truncated)
    if candidate.summary:
        summary_short = candidate.summary[:150].rstrip()
        if len(candidate.summary) > 150:
            summary_short += "..."
        lines.append(f"\n💬 _{summary_short}_")

    return "\n".join(lines)


# ── Main engine ────────────────────────────────────────────────────────────────
class HiringEngine:
    """Orchestrates loading, indexing, searching, and ranking candidates."""

    def __init__(self, chroma_dir: str = "./chroma_db"):
        self.vector_store  = CandidateVectorStore(persist_dir=chroma_dir)
        self.candidates: dict[str, CandidateRecord] = {}  # id → record

    def load_dataset(
        self,
        path: str,
        max_records: int = 0,
        use_sample: bool = False,
    ) -> int:
        """Fallback: Load candidates from JSON/JSONL file."""
        p = Path(path)

        if use_sample:
            sample_path = p.parent / "sample_candidates.json"
            if sample_path.exists():
                records = load_candidates_json(str(sample_path))
            else:
                records = load_candidates_jsonl(path, max_records=100)
        elif p.suffix == ".jsonl":
            records = load_candidates_jsonl(path, max_records=max_records)
        else:
            records = load_candidates_json(path)

        self.candidates = {r.candidate_id: r for r in records}
        return len(self.candidates)

    def load_dataset_from_db(self, job_id: int) -> int:
        """Load candidates from SQLite database who applied to a specific job."""
        try:
            from src.database import get_applications_for_job
            rows = get_applications_for_job(job_id)
            
            records = []
            for row in rows:
                raw_str = row["raw_data"]
                if raw_str:
                    try:
                        raw = json.loads(raw_str)
                        raw["resume_text"] = row["resume_text"]
                        records.append(build_candidate(raw))
                    except Exception as parse_err:
                        logger.warning(f"Error parsing raw_data for candidate {row['candidate_id']}: {parse_err}")
            
            self.candidates = {r.candidate_id: r for r in records}
            
            # Scope the vector database collection to this job
            self.vector_store.set_collection(f"candidates_job_{job_id}")
            logger.info(f"Loaded {len(self.candidates)} candidates from database for job ID {job_id}.")
            return len(self.candidates)
        except Exception as e:
            logger.error(f"Error loading candidates from database: {e}")
            return 0

    def index(self, reset: bool = False) -> None:
        """Embed and store all loaded candidates in ChromaDB."""
        if not self.candidates:
            logger.warning("No candidates loaded — call load_dataset() or load_dataset_from_db() first.")
            return
        self.vector_store.index_candidates(
            list(self.candidates.values()), reset=reset
        )

    def rank(
        self,
        jd_text: str,
        top_k: int = DEFAULT_FINAL_K,
        retrieve_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> list[ScoredCandidate]:
        """Matches, re-ranks, and filters out honeypot trap profiles."""
        if not self.candidates:
            logger.error("No candidates loaded.")
            return []

        if self.vector_store.collection.count() == 0:
            logger.error("Vector store is empty — call index() first.")
            return []

        # Step 1: Semantic search
        semantic_results = self.vector_store.search(jd_text, top_k=retrieve_k)
        logger.info(f"🔍 Semantic search returned {len(semantic_results)} candidates")

        # Step 2: Re-rank & score
        scored = []
        for cand_id, sem_score in semantic_results:
            candidate = self.candidates.get(cand_id)
            if not candidate:
                continue

            # Run Honeypot Detection
            honeypot_detected = is_honeypot(candidate.raw)

            if honeypot_detected:
                # Disqualify candidate immediately (score = 0.0)
                sc = ScoredCandidate(
                    record           = candidate,
                    semantic_score   = 0.0,
                    skills_score     = 0.0,
                    redrob_score     = 0.0,
                    experience_score = 0.0,
                    final_score      = 0.0,
                    matched_skills   = [],
                    is_honeypot      = True
                )
                sc.justification = build_justification(candidate, sc, jd_text)
                scored.append(sc)
                logger.warning(f"⚠️ Flagged honeypot candidate: {candidate.candidate_id} ({candidate.anonymized_name})")
                continue

            skills_score, matched = score_skills(candidate, jd_text)
            redrob_score          = score_redrob(candidate.redrob_signals)
            experience_score      = score_experience(candidate, jd_text)

            final_score = (
                W_SEMANTIC   * sem_score      +
                W_SKILLS     * skills_score   +
                W_REDROB     * redrob_score   +
                W_EXPERIENCE * experience_score
            )

            sc = ScoredCandidate(
                record           = candidate,
                semantic_score   = round(sem_score, 4),
                skills_score     = skills_score,
                redrob_score     = redrob_score,
                experience_score = experience_score,
                final_score      = round(final_score, 4),
                matched_skills   = matched,
                is_honeypot      = False
            )
            sc.justification = build_justification(candidate, sc, jd_text)
            scored.append(sc)

        # Step 3: Sort and filter
        # Ensure flagged honeypots are pushed to the very bottom
        scored.sort(key=lambda x: (not x.is_honeypot, x.final_score), reverse=True)
        
        if min_score > 0:
            scored = [s for s in scored if s.final_score >= min_score]

        result = scored[:top_k]
        logger.info(
            f"🏆 Shortlist: {len(result)} candidates | "
            f"Top score: {result[0].final_score:.2%}" if result and not result[0].is_honeypot else "No results or honeypots only"
        )
        return result

    def get_stats(self) -> dict:
        """Return basic stats about the loaded dataset."""
        return {
            "candidates_loaded":  len(self.candidates),
            "candidates_indexed": self.vector_store.collection.count(),
            "embedding_model":    EMBEDDING_MODEL,
            "chroma_dir":         self.vector_store.persist_dir,
            "collection_name":    self.vector_store.collection.name
        }


# ── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SAMPLE_JD = """
    We are looking for a Senior Machine Learning Engineer with experience in
    NLP, LLMs, and production ML systems. Must have strong Python skills,
    experience with PyTorch or TensorFlow, and familiarity with MLOps tools
    like MLflow or Weights & Biases. Experience with data pipelines (Spark,
    Airflow) is a plus. 5+ years of experience preferred.
    """

    engine = HiringEngine()
    
    # Try database first
    db_file = Path("hiring_platform.db")
    if db_file.exists():
        n = engine.load_dataset_from_db(1)
        print(f"Loaded {n} candidates from SQLite DB.")
    else:
        n = engine.load_dataset("data/sample_candidates.json")
        print(f"Fallback: Loaded {n} candidates from file.")

    engine.index(reset=True)
    results = engine.rank(SAMPLE_JD, top_k=5)

    print("\n" + "="*60)
    print("TOP MATCHES")
    print("="*60)
    for i, sc in enumerate(results, 1):
        print(f"\n#{i} [{sc.final_score:.2%}] {sc.record.anonymized_name} ({sc.record.candidate_id})")
        print(f"    {sc.record.headline}")
        print(f"    Semantic:{sc.semantic_score:.2%} Skills:{sc.skills_score:.2%} "
              f"RedrOb:{sc.redrob_score:.2%} Exp:{sc.experience_score:.2%}")
        if sc.matched_skills:
            print(f"    Matched: {', '.join(sc.matched_skills[:5])}")
        print(f"    Honeypot: {sc.is_honeypot}")