"""
database.py — Database Management Module
AI-Powered ATS | India.Runs Hackathon

Responsibility: Handles SQLite database connection, table initialization, 
and auto-seeding default data (jobs and candidates).
"""

import os
import sqlite3
import json
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "hiring_platform.db"

def get_db_connection():
    """Returns a connection to the SQLite database with Row factory enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    # Enable foreign keys
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db(reset=False):
    """Initializes the database schema and performs auto-seeding if empty."""
    if reset and DB_PATH.exists():
        try:
            os.remove(str(DB_PATH))
            logger.info("Existing database file removed for reset.")
        except OSError as e:
            logger.warning(f"Could not remove db file: {e}")

    conn = get_db_connection()
    cursor = conn.cursor()

    # Create Jobs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        department TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Create Applications table with raw_data column
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS applications (
        candidate_id TEXT PRIMARY KEY,
        job_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        email TEXT,
        skills TEXT,
        years_experience REAL,
        resume_text TEXT,
        redrob_signals TEXT,  -- JSON string
        raw_data TEXT,        -- JSON string of the full Candidate profile
        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (job_id) REFERENCES jobs (id) ON DELETE CASCADE
    );
    """)
    conn.commit()

    # Auto-seed data
    seed_jobs(conn)
    seed_candidates(conn)

    conn.close()
    logger.info("Database initialized successfully.")

def seed_jobs(conn):
    """Seeds default job announcements if the jobs table is empty."""
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM jobs")
    if cursor.fetchone()[0] > 0:
        return

    logger.info("Seeding default job announcements...")

    # Try to load target JD from job_description.docx
    jd_file = PROJECT_ROOT / "data" / "job_description.docx"
    jd_text = ""
    if jd_file.exists():
        try:
            import docx
            doc = docx.Document(str(jd_file))
            jd_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            logger.warning(f"Could not parse docx for seeding: {e}")

    # Fallback JD if file parsing fails or is empty
    if not jd_text.strip():
        jd_text = (
            "We are looking for a Senior Machine Learning Engineer with experience in "
            "NLP, LLMs, and production ML systems. Must have strong Python skills, "
            "experience with PyTorch or TensorFlow, and familiarity with MLOps tools "
            "like MLflow or Weights & Biases. Experience with data pipelines (Spark, "
            "Airflow) is a plus. 5+ years of experience preferred."
        )

    # Job 1: ML Engineer (the hackathon focus)
    cursor.execute(
        "INSERT INTO jobs (title, description, department) VALUES (?, ?, ?)",
        ("Senior Machine Learning Engineer", jd_text, "Data & AI")
    )

    # Job 2: Frontend Engineer (multi-job visualization)
    cursor.execute(
        "INSERT INTO jobs (title, description, department) VALUES (?, ?, ?)",
        (
            "Frontend UI/UX Engineer",
            "We are looking for a Frontend Engineer with strong expertise in React, TypeScript, and modern styling libraries. "
            "You should have experience building highly responsive, beautiful developer interfaces and dashboards. "
            "Familiarity with visual state management, TailwindCSS, and client-side charting libraries (Recharts, Chart.js) is preferred.",
            "Engineering"
        )
    )
    conn.commit()
    logger.info("Jobs seeded successfully.")

def seed_candidates(conn):
    """Seeds default candidate applications from the sample dataset if applications table is empty."""
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM applications")
    if cursor.fetchone()[0] > 0:
        return

    sample_path = PROJECT_ROOT / "data" / "sample_candidates.json"
    if not sample_path.exists():
        logger.warning(f"Sample candidates file not found at {sample_path}. Skipping candidate seeding.")
        return

    logger.info("Seeding candidates from sample dataset...")
    try:
        with open(sample_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)

        # Let's seed for Job 1 (Senior ML Engineer)
        cursor.execute("SELECT id FROM jobs WHERE title = 'Senior Machine Learning Engineer' LIMIT 1")
        job_row = cursor.fetchone()
        if not job_row:
            return
        job_id = job_row["id"]

        for cand in candidates:
            cand_id = cand.get("candidate_id")
            profile = cand.get("profile", {})
            name = profile.get("anonymized_name", "Unknown Candidate")
            email = f"{name.lower().replace(' ', '_')}@example.com"
            years_exp = float(profile.get("years_of_experience") or 0.0)

            # Convert skills list to comma-separated string
            skills_list = [s.get("name", "") for s in cand.get("skills", [])]
            skills_str = ", ".join(skills_list)

            # Serialize redrob signals as JSON
            signals = cand.get("redrob_signals", {})
            signals_str = json.dumps(signals)

            # Generate a rich resume text representation
            career_history = cand.get("career_history", [])
            experience_lines = []
            for role in career_history:
                experience_lines.append(
                    f"Company: {role.get('company','')}\n"
                    f"Title: {role.get('title','')}\n"
                    f"Duration: {role.get('duration_months',0)} months\n"
                    f"Description: {role.get('description','')}"
                )
            experience_str = "\n\n".join(experience_lines)

            education = cand.get("education", [])
            edu_lines = []
            for edu in education:
                edu_lines.append(f"{edu.get('degree','')} in {edu.get('field_of_study','')} from {edu.get('institution','')}")
            edu_str = "\n".join(edu_lines)

            resume_text = (
                f"Candidate Name: {name}\n"
                f"Headline: {profile.get('headline','')}\n"
                f"Summary: {profile.get('summary','')}\n"
                f"Skills: {skills_str}\n\n"
                f"Professional Experience:\n{experience_str}\n\n"
                f"Education:\n{edu_str}"
            )

            # Ensure candidate_id matches inside the JSON raw_data
            cand["candidate_id"] = cand_id

            cursor.execute(
                """
                INSERT INTO applications 
                (candidate_id, job_id, name, email, skills, years_experience, resume_text, redrob_signals, raw_data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cand_id, job_id, name, email, skills_str, years_exp, resume_text, signals_str, json.dumps(cand))
            )

        conn.commit()
        logger.info(f"Seeded {len(candidates)} candidates for Job ID {job_id}.")
    except Exception as e:
        logger.error(f"Failed to seed candidates: {e}")

# ── CRUD Interface ───────────────────────────────────────────────────────────

def create_job(title, description, department):
    """Creates a new job announcement in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO jobs (title, description, department) VALUES (?, ?, ?)",
        (title, description, department)
    )
    job_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return job_id

def get_all_jobs():
    """Retrieves all jobs."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM jobs ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_job_by_id(job_id):
    """Retrieves a specific job announcement."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
    row = cursor.fetchone()
    conn.close()
    return row

def generate_next_candidate_id():
    """Generates a unique candidate ID matching CAND_XXXXXXX format."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT candidate_id FROM applications")
    ids = cursor.fetchall()
    conn.close()

    max_num = 0
    for row in ids:
        cand_id = row["candidate_id"]
        if cand_id.startswith("CAND_"):
            try:
                num = int(cand_id.split("_")[1])
                if num > max_num:
                    max_num = num
            except (ValueError, IndexError):
                continue
    
    next_num = max_num + 1
    return f"CAND_{str(next_num).zfill(7)}"

def create_application(job_id, name, email, skills, years_experience, resume_text, redrob_signals=None):
    """Creates a new application in the database, generating full raw profile json."""
    candidate_id = generate_next_candidate_id()
    
    if redrob_signals is None:
        # Default mock signals for external uploads
        redrob_signals = {
            "profile_completeness_score": 85,
            "open_to_work_flag": True,
            "verified_email": True,
            "verified_phone": False,
            "github_activity_score": 75,
            "interview_completion_rate": 0.9,
            "recruiter_response_rate": 0.8
        }
        
    signals_str = json.dumps(redrob_signals)
    
    # Synthesize the complete raw candidate JSON structure for this applicant
    skills_list = [s.strip() for s in skills.split(",") if s.strip()]
    skills_json = [{"name": s, "proficiency": "intermediate", "endorsements": 5, "duration_months": 12} for s in skills_list]
    
    raw_data = {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": name,
            "headline": f"Applicant for Job ID {job_id}",
            "summary": resume_text[:300] if len(resume_text) > 300 else resume_text,
            "location": "Online",
            "country": "India",
            "years_of_experience": years_experience,
            "current_title": "Software Engineer",
            "current_company": "Independent Candidate"
        },
        "skills": skills_json,
        "career_history": [
            {
                "company": "Prior Company",
                "title": "Software Engineer",
                "duration_months": int(years_experience * 12),
                "description": resume_text
            }
        ],
        "education": [],
        "certifications": [],
        "redrob_signals": redrob_signals
    }
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO applications 
        (candidate_id, job_id, name, email, skills, years_experience, resume_text, redrob_signals, raw_data)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (candidate_id, job_id, name, email, skills, years_experience, resume_text, signals_str, json.dumps(raw_data))
    )
    conn.commit()
    conn.close()
    return candidate_id

def get_applications_for_job(job_id):
    """Retrieves all applications submitted to a specific job."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM applications WHERE job_id = ? ORDER BY applied_at DESC", (job_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows

# Standalone test
if __name__ == "__main__":
    # Force rebuild database to update schema
    init_db(reset=True)
    jobs = get_all_jobs()
    print(f"Total jobs in DB: {len(jobs)}")
    for j in jobs:
        print(f"- Job #{j['id']}: {j['title']} ({j['department']})")
        apps = get_applications_for_job(j["id"])
        print(f"  -> Applications: {len(apps)}")
        if apps:
            sample_app = apps[0]
            print(f"     Sample raw_data type: {type(sample_app['raw_data'])} | length: {len(sample_app['raw_data'])}")
