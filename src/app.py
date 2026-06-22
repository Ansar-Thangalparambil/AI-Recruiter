"""
app.py — Streamlit UI for AI Hiring Platform (ATS)
India.Runs Hackathon | Data & AI Challenge

Role-based workflow (Candidate Portal and Recruiter Portal) 
backed by local SQLite database and ChromaDB semantic search.
"""

import sys
import os
import json
from pathlib import Path
import pandas as pd
import streamlit as st

# Insert project parent to path for clean package imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import (
    init_db,
    get_all_jobs,
    get_job_by_id,
    create_job,
    create_application,
    get_applications_for_job
)
from src.parser import parse_uploaded_files

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Hiring Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize SQLite database
init_db()

# ── Custom CSS — Dark Editorial Theme ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Base ── */
:root {
    --bg:        #0a0a0f;
    --surface:   #12121a;
    --border:    #1e1e2e;
    --accent:    #00e5a0;
    --accent2:   #ff6b35;
    --text:      #e8e8f0;
    --muted:     #6b6b80;
    --gold:      #f5c842;
}

html, body, [data-testid="stApp"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Headers ── */
h1 { font-family: 'DM Serif Display', serif !important; font-size: 2.4rem !important; color: var(--text) !important; letter-spacing: -0.5px !important; }
h2 { font-family: 'DM Serif Display', serif !important; color: var(--text) !important; }
h3 { font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important; color: var(--text) !important; }

/* ── Inputs ── */
.stTextArea textarea, .stTextInput input, .stNumberInput input {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    border-radius: 6px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(0,229,160,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #00b37a) !important;
    color: #0a0a0f !important;
    border: none !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 2rem !important;
    border-radius: 6px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0,229,160,0.3) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 1.8rem !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.8rem !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stExpander"] summary { color: var(--text) !important; }

/* ── Score badge ── */
.score-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    font-weight: 500;
}
.score-high   { background: rgba(0,229,160,0.15); color: #00e5a0; border: 1px solid rgba(0,229,160,0.3); }
.score-medium { background: rgba(245,200,66,0.15); color: #f5c842; border: 1px solid rgba(245,200,66,0.3); }
.score-low    { background: rgba(255,107,53,0.15); color: #ff6b35; border: 1px solid rgba(255,107,53,0.3); }

/* ── Candidate card ── */
.candidate-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s;
}
.candidate-card:hover { border-color: rgba(0,229,160,0.4); }
.candidate-rank {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}
.candidate-name {
    font-family: 'DM Serif Display', serif;
    font-size: 1.25rem;
    color: var(--text);
    margin: 0.2rem 0;
}
.candidate-headline {
    font-size: 0.9rem;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.skill-chip {
    display: inline-block;
    background: rgba(0,229,160,0.08);
    border: 1px solid rgba(0,229,160,0.2);
    color: var(--accent);
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.78rem;
    font-family: 'DM Mono', monospace;
    margin: 2px;
}
.score-bar-bg {
    background: var(--border);
    border-radius: 4px;
    height: 6px;
    margin: 3px 0 8px 0;
}
.score-bar-fill {
    height: 6px;
    border-radius: 4px;
    transition: width 0.5s ease;
}
.divider { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 8px !important;
}

/* Hide Streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Lazy imports (avoid slow imports on every rerun) ──────────────────────────
@st.cache_resource(show_spinner=False)
def get_engine():
    from src.engine import HiringEngine
    return HiringEngine(chroma_dir="./chroma_db")


# ── Helpers for styles ────────────────────────────────────────────────────────
def score_class(score: float) -> str:
    if score >= 0.65: return "score-high"
    if score >= 0.45: return "score-medium"
    return "score-low"

def score_bar_color(score: float) -> str:
    if score >= 0.65: return "#00e5a0"
    if score >= 0.45: return "#f5c842"
    return "#ff6b35"

def pct(score: float) -> str:
    return f"{score:.0%}"


# ── Sidebar view configuration ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 0.5rem 0 1.5rem 0;'>
        <div style='font-family: DM Serif Display, serif; font-size: 1.6rem; color: #e8e8f0;'>🧠 AI Hiring Platform</div>
        <div style='font-size: 0.75rem; color: #6b6b80; margin-top: 4px; font-family: DM Mono, monospace;'>Recruitment & Candidate Portal</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 👤 User View Role")
    user_role = st.selectbox(
        "Select Role",
        ["Recruiter Portal", "Candidate Portal"],
        help="Switch between candidate application flow and recruiter dashboard flow."
    )

    st.markdown("---")
    
    if user_role == "Recruiter Portal":
        st.markdown("### ⚙️ Ranking Parameters")
        
        top_k = st.slider("Target Shortlist Size (Top K)", min_value=3, max_value=100, value=10)
        retrieve_k = st.slider("Vector Retrieval Pool", min_value=10, max_value=200, value=50,
                               help="Initial candidates retrieved via vector search before hybrid re-ranking.")
        
        reset_index = st.checkbox("♻️ Re-index candidates", value=False,
                                  help="Force rebuilding candidate vector database embeddings.")
        
        st.markdown("---")
        st.markdown("### 🎯 Score Weighting")
        st.caption("Blended ranking calculations (Configured in engine.py)")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Semantic Match", "40%")
            st.metric("Redrob Signals", "20%")
        with col2:
            st.metric("Skills Overlap", "25%")
            st.metric("Experience Fit", "15%")
    else:
        st.info("💡 You are currently in the **Candidate Portal**. Browse announcements, review job details, and upload your resume to apply.")

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 0.72rem; color: #6b6b80; font-family: DM Mono, monospace; line-height: 1.8;'>
    STACK<br>
    SQLite · ChromaDB · Python<br>
    all-MiniLM-L6-v2 · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CANDIDATE PORTAL VIEW
# ══════════════════════════════════════════════════════════════════════════════
if user_role == "Candidate Portal":
    st.markdown("""
    <div style='padding: 2rem 0 1rem 0;'>
        <h1>Candidate Application Portal</h1>
        <p style='color: #6b6b80; font-size: 1rem; margin-top: -0.5rem;'>
            Discover open positions and apply directly with your professional profile.
        </p>
    </div>
    <hr class='divider'>
    """, unsafe_allow_html=True)

    jobs = get_all_jobs()
    if not jobs:
        st.info("There are currently no active job announcements available.")
        st.stop()

    # Layout: List jobs and show application form side-by-side
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### 📢 Active Job Announcements")
        
        job_options = {f"{j['title']} ({j['department']})": j["id"] for j in jobs}
        selected_job_label = st.selectbox("Select a position to view description", list(job_options.keys()))
        selected_job_id = job_options[selected_job_label]
        
        selected_job = get_job_by_id(selected_job_id)
        
        if selected_job:
            st.markdown(f"#### **{selected_job['title']}**")
            st.markdown(f"💼 **Department**: {selected_job['department']} &nbsp;|&nbsp; 📅 **Announced**: {selected_job['created_at'][:10]}")
            st.markdown("---")
            st.markdown("**Job Description / Requirements**:")
            st.write(selected_job["description"])

    with col_right:
        st.markdown("### 📝 Submit Your Application")
        st.caption("Apply for the selected position. Upload your resume PDF to let our AI scan your compatibility.")

        with st.form("application_form", clear_on_submit=True):
            name = st.text_input("Full Name", placeholder="e.g. John Doe")
            email = st.text_input("Email Address", placeholder="e.g. john.doe@example.com")
            skills = st.text_input("Skills (comma-separated)", placeholder="e.g. Python, Machine Learning, NLP, Docker")
            years_experience = st.number_input("Years of Relevant Experience", min_value=0.0, max_value=40.0, value=0.0, step=0.5)
            
            uploaded_file = st.file_uploader("Upload Resume (PDF format)", type=["pdf"])
            
            submit_btn = st.form_submit_button("Submit Application")

            if submit_btn:
                if not name.strip() or not email.strip():
                    st.error("Please fill in your Name and Email Address.")
                elif not uploaded_file:
                    st.error("Please upload your PDF resume.")
                else:
                    with st.spinner("Parsing resume PDF and registering profile..."):
                        # Parse uploaded PDF in-memory
                        parsed_resumes = parse_uploaded_files([uploaded_file])
                        if not parsed_resumes or parsed_resumes[0].error:
                            st.error(f"Failed to parse PDF resume: {parsed_resumes[0].error if parsed_resumes else 'Unknown error'}")
                        else:
                            parsed_resume = parsed_resumes[0]
                            
                            # Construct a default mock set of signals for this candidate
                            mock_signals = {
                                "profile_completeness_score": 90,
                                "signup_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                                "last_active_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                                "open_to_work_flag": True,
                                "profile_views_received_30d": 15,
                                "applications_submitted_30d": 3,
                                "recruiter_response_rate": 0.9,
                                "avg_response_time_hours": 4.5,
                                "skill_assessment_scores": {s.strip(): 85 for s in skills.split(",") if s.strip()},
                                "connection_count": 42,
                                "endorsements_received": 18,
                                "notice_period_days": 30,
                                "expected_salary_range_inr_lpa": {"min": 12.0, "max": 18.0},
                                "preferred_work_mode": "remote",
                                "willing_to_relocate": True,
                                "github_activity_score": 80,
                                "search_appearance_30d": 25,
                                "saved_by_recruiters_30d": 4,
                                "interview_completion_rate": 1.0,
                                "offer_acceptance_rate": 1.0,
                                "verified_email": True,
                                "verified_phone": True,
                                "linkedin_connected": True
                            }

                            candidate_id = create_application(
                                job_id=selected_job_id,
                                name=name,
                                email=email,
                                skills=skills,
                                years_experience=years_experience,
                                resume_text=parsed_resume.raw_text,
                                redrob_signals=mock_signals
                            )
                            
                            st.balloons()
                            st.success(f"🎉 Application submitted successfully!")
                            st.markdown(f"""
                            **Application Details**:
                            - **Candidate ID**: `{candidate_id}`
                            - **Name**: {name}
                            - **Position**: {selected_job['title']}
                            - **Parsed Word Count**: {parsed_resume.word_count} words
                            """)


# ══════════════════════════════════════════════════════════════════════════════
# RECRUITER PORTAL VIEW
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("""
    <div style='padding: 2rem 0 1rem 0;'>
        <h1>Recruiter Dashboard & Match Engine</h1>
        <p style='color: #6b6b80; font-size: 1rem; margin-top: -0.5rem;'>
            Announce job listings, view applicants, and filter candidates using AI ranking.
        </p>
    </div>
    <hr class='divider'>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🔍 Match Candidates", "➕ Announce New Job", "📊 Platform Analytics"])

    # ──────────────────────────────────────────────────────────────────────────
    # TAB 1: MATCH CANDIDATES
    # ──────────────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Select Job Listing to View & Rank Applicants")
        
        jobs = get_all_jobs()
        if not jobs:
            st.info("No jobs announced yet. Go to 'Announce New Job' to add one.")
        else:
            job_options = {f"{j['title']} ({j['department']})": j["id"] for j in jobs}
            selected_job_label = st.selectbox("Select Job Listing", list(job_options.keys()))
            selected_job_id = job_options[selected_job_label]
            
            # Retrieve details
            job_data = get_job_by_id(selected_job_id)
            applicants = get_applications_for_job(selected_job_id)
            
            col_info1, col_info2 = st.columns([2, 1])
            with col_info1:
                st.markdown(f"#### **{job_data['title']}**")
                st.caption(f"💼 **Department**: {job_data['department']} &nbsp;|&nbsp; 📅 **Announced**: {job_data['created_at']}")
                with st.expander("📝 View Full Job Description"):
                    st.write(job_data["description"])
            with col_info2:
                st.metric("Total Applicants", len(applicants))

            st.markdown("---")
            
            if not applicants:
                st.warning("There are currently no candidate applications submitted for this job.")
            else:
                run_btn = st.button("⚡ Find Top Candidates", use_container_width=True)
                
                if run_btn:
                    engine = get_engine()
                    
                    with st.status("🧠 AI Matching Engine is searching database...", expanded=True) as status:
                        st.write("📂 Loading candidates from SQLite applications database...")
                        n_loaded = engine.load_dataset_from_db(selected_job_id)
                        st.write(f"✅ Loaded **{n_loaded}** candidates.")
                        
                        st.write("🔢 Creating vector embeddings and updating ChromaDB index...")
                        engine.index(reset=reset_index)
                        st.write(f"✅ Vector index complete (Collection: `{engine.vector_store.collection.name}`).")
                        
                        st.write(f"🔍 Executing semantic query + multi-dimensional re-ranking...")
                        results = engine.rank(
                            jd_text=job_data["description"],
                            top_k=top_k,
                            retrieve_k=retrieve_k
                        )
                        st.write("🏆 Shortlist of matching candidates generated.")
                        status.update(label="✅ Ranking Complete!", state="complete")
                        
                    if not results:
                        st.error("No matches returned. Make sure the Chroma DB collection matches.")
                    else:
                        # Summary metrics
                        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Candidates Shortlisted", len(results))
                        m2.metric("Highest Final Score", pct(results[0].final_score))
                        m3.metric("Average Score", pct(sum(r.final_score for r in results) / len(results)))
                        m4.metric("Indexed Candidates Pool", engine.vector_store.collection.count())
                        
                        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
                        st.markdown("### 🏆 Top Ranked Shortlist")

                        # Display candidates
                        for rank, sc in enumerate(results, 1):
                            r = sc.record
                            sig = r.redrob_signals
                            
                            is_trap = sc.is_honeypot
                            
                            # Define container border based on honeypot status
                            border_style = "border: 1px solid #ff6b35;" if is_trap else ""
                            
                            with st.container():
                                st.markdown(f"""
                                <div class='candidate-card' style='{border_style}'>
                                    <div style='display: flex; justify-content: space-between;'>
                                        <div>
                                            <div class='candidate-rank'>Rank #{rank} {"⚠️ FLAG" if is_trap else ""}</div>
                                            <div class='candidate-name'>{r.anonymized_name}</div>
                                            <div class='candidate-headline'>{r.headline}</div>
                                            <div style='font-size:0.82rem; color:#6b6b80; margin-bottom:0.8rem;'>
                                                📍 {r.location}, {r.country} &nbsp;|&nbsp;
                                                🕐 {r.years_experience} yrs experience &nbsp;|&nbsp;
                                                🏢 {r.current_title} @ {r.current_company}
                                            </div>
                                        </div>
                                        <div style='text-align: right;'>
                                            <span class='score-badge {score_class(sc.final_score)}'>Final Score: {pct(sc.final_score)}</span>
                                        </div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Details expander
                                with st.expander("🔍 View Profile Breakdown & Scoring Details", expanded=(rank <= 2)):
                                    col_left, col_right = st.columns([1, 1])
                                    
                                    with col_left:
                                        st.markdown("**📊 Match Metric Scores**")
                                        dims = [
                                            ("Semantic Relevance", sc.semantic_score),
                                            ("Skills Match", sc.skills_score),
                                            ("Redrob Signals", sc.redrob_score),
                                            ("Experience Fit", sc.experience_score),
                                        ]
                                        for label, val in dims:
                                            color = score_bar_color(val)
                                            st.markdown(f"""
                                            <div style='display:flex; align-items:center; gap:8px; margin-bottom:4px;'>
                                                <div style='font-size:0.78rem; color:#6b6b80; width:120px;'>{label}</div>
                                                <div class='score-bar-bg' style='flex:1;'>
                                                    <div class='score-bar-fill' style='width:{val*100:.1f}%; background:{color};'></div>
                                                </div>
                                                <div style='font-family: DM Mono, monospace; font-size:0.78rem; color:{color}; width:38px; text-align:right;'>{pct(val)}</div>
                                            </div>
                                            """, unsafe_allow_html=True)
                                            
                                        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                                        st.markdown("**✍️ Justification Reasoning**")
                                        st.write(sc.justification)

                                    with col_right:
                                        # Skills
                                        if sc.matched_skills:
                                            st.markdown("**✅ Matched Skills**")
                                            chips = "".join(f"<span class='skill-chip'>{s}</span>" for s in sc.matched_skills[:8])
                                            st.markdown(f"<div style='margin-bottom:0.8rem;'>{chips}</div>", unsafe_allow_html=True)
                                        
                                        all_skills = [s["name"] for s in r.skills[:6]]
                                        if all_skills:
                                            st.markdown(f"**🛠 Registered Skills ({', '.join(all_skills)})**")
                                            
                                        # Signals
                                        st.markdown("**📡 Engagement Signals**")
                                        st.markdown(f"""
                                        - **Profile Completeness**: {sig.get('profile_completeness_score', 0)}%
                                        - **GitHub Activity Score**: {sig.get('github_activity_score', 0)}/100
                                        - **Response Rate**: {sig.get('recruiter_response_rate', 0.0):.0%}
                                        - **Interview Attendance**: {sig.get('interview_completion_rate', 0.0):.0%}
                                        - **Notice Period**: {sig.get('notice_period_days', 0)} days
                                        """)
                                        
                                    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                                    st.markdown("**📄 Parsed Candidate Profile Resume Text**")
                                    st.text_area("Parsed Text Preview", r.resume_text[:1000] + ("..." if len(r.resume_text) > 1000 else ""), height=150, disabled=True, key=f"text_area_{r.candidate_id}")
                                
                                st.markdown("<hr class='divider'>", unsafe_allow_html=True)

                        # CSV Export matching validation schema (candidate_id, rank, score, reasoning)
                        st.markdown("### 📥 Export Shortlist")
                        st.caption("Downloads a CSV format validated by `validate_submission.py`.")
                        
                        def build_submission_csv(results):
                            import io as _io, csv
                            output = _io.StringIO()
                            writer = csv.writer(output)
                            writer.writerow(["candidate_id", "rank", "score", "reasoning"])
                            
                            for rank_idx, scored_cand in enumerate(results, 1):
                                r = scored_cand.record
                                # Re-clean justification to be single line text for reasoning column
                                reasoning_clean = f"{r.anonymized_name} - {r.headline}. Verified experience: {r.years_experience} yrs. "
                                if scored_cand.matched_skills:
                                    reasoning_clean += f"Matches JD on: {', '.join(scored_cand.matched_skills[:4])}."
                                else:
                                    reasoning_clean += "Matches adjacent skills profile."
                                
                                if scored_cand.is_honeypot:
                                    reasoning_clean = "Anomalous candidate profile flagged by trap filter."
                                    
                                writer.writerow([
                                    r.candidate_id,
                                    rank_idx,
                                    f"{scored_cand.final_score:.4f}",
                                    reasoning_clean
                                ])
                            return output.getvalue()
                            
                        csv_data = build_submission_csv(results)
                        st.download_button(
                            label="⬇️ Download Shortlist CSV",
                            data=csv_data,
                            file_name="team_submission.csv",
                            mime="text/csv",
                        )

    # ──────────────────────────────────────────────────────────────────────────
    # TAB 2: ANNOUNCE NEW JOB
    # ──────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Create and Publish a Job Announcement")
        st.caption("Describe the role specifications. It will be added to the SQLite applications database for candidates to view.")

        with st.form("new_job_form", clear_on_submit=True):
            title = st.text_input("Job Title", placeholder="e.g. Senior Machine Learning Engineer")
            department = st.text_input("Department / Team", placeholder="e.g. Data & AI")
            description = st.text_area("Job Description & Requirements", placeholder="Provide detailed job requirements, skills, and qualifications...", height=250)
            
            submit_job_btn = st.form_submit_button("Post Announcement")
            
            if submit_job_btn:
                if not title.strip() or not description.strip():
                    st.error("Please provide both Job Title and Job Description.")
                else:
                    job_id = create_job(title=title, description=description, department=department)
                    st.success(f"🎉 Job Listing #{job_id} '{title}' posted successfully!")

    # ──────────────────────────────────────────────────────────────────────────
    # TAB 3: PLATFORM ANALYTICS
    # ──────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 📊 Applicants Database Statistics")
        
        jobs = get_all_jobs()
        if not jobs:
            st.info("No data available to analyze.")
        else:
            job_options = {f"{j['title']} ({j['department']})": j["id"] for j in jobs}
            selected_job_label = st.selectbox("Select Job Listing to Analyze", list(job_options.keys()), key="analytics_job")
            selected_job_id = job_options[selected_job_label]
            
            applicants = get_applications_for_job(selected_job_id)
            
            if not applicants:
                st.warning("No applicants registered yet for this position to run analytics.")
            else:
                df = pd.DataFrame([dict(r) for r in applicants])
                
                # Column calculations
                st.markdown("#### **Overview**")
                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Registered Candidates", len(df))
                col_m2.metric("Average Experience", f"{df['years_experience'].mean():.1f} yrs")
                
                # Parse signals
                def get_completeness(s_str):
                    try:
                        return json.loads(s_str).get("profile_completeness_score", 0)
                    except Exception: return 0
                    
                df['completeness'] = df['redrob_signals'].apply(get_completeness)
                col_m3.metric("Avg Profile Completeness", f"{df['completeness'].mean():.0f}%")
                
                st.markdown("---")
                col_c1, col_c2 = st.columns(2)
                
                with col_c1:
                    st.markdown("**Years of Experience Distribution**")
                    st.bar_chart(df['years_experience'].value_counts().sort_index())
                    
                with col_c2:
                    st.markdown("**Frequent Skills Stated by Applicants**")
                    # Split comma-separated skills
                    all_skills = []
                    for s_str in df['skills'].dropna():
                        all_skills.extend([s.strip().lower() for s in s_str.split(",") if s.strip()])
                    
                    if all_skills:
                        skills_series = pd.Series(all_skills).value_counts()
                        st.bar_chart(skills_series.head(10))
                    else:
                        st.caption("No skills extracted.")