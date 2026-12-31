import json
import re
from dataclasses import dataclass
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_TAXONOMY = {
    "python", "java", "javascript", "typescript", "c++", "sql", "nosql",
    "postgresql", "mysql", "mongodb", "redis", "docker", "kubernetes",
    "aws", "azure", "gcp", "git", "ci/cd", "linux", "bash",
    "react", "next.js", "node.js", "angular", "html", "css", "flutter",
    "fastapi", "flask", "django", "rest api", "graphql",
    "streamlit", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "nlp", "rag", "langchain", "langgraph", "llm", "prompt engineering",
    "mlflow", "airflow", "spark", "agile", "scrum", "unit testing", "playwright"
}

SKILL_ALIASES = {
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "postgres": "postgresql",
    "node": "node.js",
    "nextjs": "next.js",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "cicd": "ci/cd",
    "rest": "rest api",
    "restful": "rest api",
    "llms": "llm",
    "ml": "machine learning",
    "ai": "artificial intelligence",
}

SAMPLES = {
    "Strong Fit (AI/Backend Engineer)": {
        "resume": (
            "Aerva Neha - B.Tech Computer Science & Design\n"
            "Skills: Python, FastAPI, Streamlit, SQL, PostgreSQL, MongoDB, Scikit-learn, "
            "PyTorch, TensorFlow, RAG, Prompt Engineering, Docker, Git, CI/CD, REST API.\n"
            "Projects:\n"
            "- SmartDose AI: Built an ML optimization pipeline in Python and Scikit-learn "
            "reducing dosage variance by 28% across 5,000+ simulated records.\n"
            "- Enterprise RAG Assistant: Shipped FastAPI + Streamlit prototype with PDF ingestion."
        ),
        "jd": (
            "Forward Deployed Engineer (AI)\n"
            "We need a builder proficient in Python, FastAPI, Streamlit, REST API, SQL, "
            "PostgreSQL, RAG, Prompt Engineering, LLM evaluation, Docker, and Git. "
            "Experience with Kubernetes and AWS is a plus."
        ),
    },
    "Partial Gap (Frontend-Heavy Candidate)": {
        "resume": (
            "Candidate B - Frontend Developer\n"
            "Skills: JavaScript, TypeScript, React, Next.js, HTML, CSS, Git, Playwright.\n"
            "Experience: Built responsive dashboards and automated UI tests."
        ),
        "jd": (
            "Backend & AI Engineer\n"
            "Required: Python, FastAPI, PostgreSQL, Docker, AWS, RAG, LLM, Scikit-learn, Git."
        ),
    },
    "Edge Case (Empty / Corrupted Text)": {
        "resume": "",
        "jd": "Software Engineer requiring Python, SQL, and Docker.",
    },
}


@dataclass
class ParseResult:
    text: str
    error: str | None = None
    page_count: int = 0


def parse_uploaded_resume(uploaded_file) -> ParseResult:
    if uploaded_file is None:
        return ParseResult("", "No file uploaded.")
    raw = uploaded_file.getvalue()
    if not raw:
        return ParseResult("", "File is 0 bytes (empty). Upload a valid PDF or TXT file.")

    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return ParseResult("", "TXT file contains only whitespace.")
        return ParseResult(text=text, page_count=1)

    if name.endswith(".pdf"):
        try:
            reader = PdfReader(uploaded_file)
            if reader.is_encrypted:
                return ParseResult("", "PDF is password-protected/encrypted. Upload an unlocked PDF or paste text.")
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            combined = "\n".join(p for p in pages if p)
            if not combined:
                return ParseResult(
                    "",
                    "No selectable text found (likely a scanned image PDF). Paste text manually or run OCR first.",
                    page_count=len(reader.pages),
                )
            return ParseResult(text=combined, page_count=len(reader.pages))
        except Exception as exc:
            return ParseResult("", f"Malformed or unreadable PDF: {exc}")

    return ParseResult("", "Unsupported file type. Please upload a .pdf or .txt file.")


def normalize_text(text: str) -> str:
    cleaned = text.lower()
    for alias, canonical in SKILL_ALIASES.items():
        cleaned = re.sub(rf"\b{re.escape(alias)}\b", canonical, cleaned)
    return cleaned


def extract_skills(text: str) -> set[str]:
    norm = normalize_text(text)
    found = set()
    for skill in SKILL_TAXONOMY:
        pattern = rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])"
        if re.search(pattern, norm):
            found.add(skill)
    return found


def find_evidence_snippet(resume_text: str, skill: str) -> str:
    norm_skill = SKILL_ALIASES.get(skill.lower(), skill.lower())
    for line in resume_text.splitlines():
        if norm_skill in normalize_text(line):
            return line.strip()[:140]
    return "Matched via normalized token"


def extract_metric_claims(resume_text: str) -> list[str]:
    claims = []
    for line in resume_text.splitlines():
        if re.search(r"\b\d+(\.\d+)?%|\b\d{1,3}(,\d{3})+\b|\b\d+\+\b", line):
            claims.append(line.strip())
    return claims


def build_screening_questions(missing_skills: list[str], claims: list[str], matched_skills: list[str]) -> list[str]:
    questions = []
    for skill in missing_skills[:2]:
        questions.append(
            f"[Gap Check — {skill}] The JD asks for {skill}, which isn't explicit on your resume. "
            f"Have you used {skill} or an equivalent tool in production, and how would you ramp up?"
        )
    if claims:
        questions.append(
            f"[Claim Verification] Your resume notes: \"{claims[0][:110]}\". "
            "Walk through your exact architecture, dataset/baseline, and how you measured that result."
        )
    elif missing_skills:
        skill = missing_skills[min(2, len(missing_skills) - 1)]
        questions.append(
            f"[Gap Check — {skill}] Describe how you would design a small prototype using {skill} for our workflow."
        )
    while len(questions) < 3:
        anchor = matched_skills[len(questions) % max(1, len(matched_skills))] if matched_skills else "your core stack"
        questions.append(
            f"[Depth Check — {anchor}] What was the hardest production bug or tradeoff you faced using {anchor}?"
        )
    return questions[:3]


st.set_page_config(page_title="Resume vs. JD Matcher", layout="wide")
st.title("Resume vs. Job Description Matcher")
st.caption("No-key deterministic skill + semantic matcher with transparent scoring and recruiter export.")

with st.sidebar:
    st.header("Quick Test Fixtures")
    preset = st.selectbox("Load sample data", ["None"] + list(SAMPLES.keys()))
    st.markdown("---")
    st.markdown("**Scoring Formula**")
    st.code("Final = 0.70 * Skill_Match + 0.30 * TFIDF_Similarity", language="text")

default_resume = SAMPLES[preset]["resume"] if preset != "None" else ""
default_jd = SAMPLES[preset]["jd"] if preset != "None" else ""

col1, col2 = st.columns(2)
with col1:
    uploaded_resume = st.file_uploader("Upload Candidate Resume (.pdf or .txt)", type=["pdf", "txt"])
    pasted_resume = st.text_area("Or paste Resume text directly", value=default_resume, height=220)
with col2:
    jd_text = st.text_area("Paste Job Description (JD)", value=default_jd, height=295)

if st.button("Evaluate Candidate", type="primary"):
    if uploaded_resume is not None:
        parsed = parse_uploaded_resume(uploaded_resume)
        if parsed.error:
            st.error(parsed.error)
            resume_text = ""
        else:
            st.info(f"Parsed {parsed.page_count} page(s) from {uploaded_resume.name}.")
            resume_text = parsed.text
    else:
        resume_text = pasted_resume.strip()

    if not resume_text:
        st.warning("Provide a readable resume (PDF, TXT, or pasted text) to run matching.")
    elif len(jd_text.strip()) < 20:
        st.warning("Job Description is empty or too short. Paste a full JD for accurate gap detection.")
    else:
        jd_skills = extract_skills(jd_text)
        resume_skills = extract_skills(resume_text)

        if not jd_skills:
            st.warning("No standard technical skills detected in JD; falling back to pure TF-IDF text similarity.")

        matched = sorted(jd_skills & resume_skills)
        missing = sorted(jd_skills - resume_skills)

        st.subheader("Recruiter Live Override (Delta Validation)")
        verified_overrides = st.multiselect(
            "Mark missing skills as verified during pre-screen:",
            options=missing,
            default=[],
        )

        effective_matched = sorted(set(matched) | set(verified_overrides))
        effective_missing = sorted(set(missing) - set(verified_overrides))

        skill_score = (
            100.0 * len(effective_matched) / len(jd_skills)
            if jd_skills
            else 0.0
        )

        vec = TfidfVectorizer(stop_words="english")
        tfidf = vec.fit_transform([normalize_text(resume_text), normalize_text(jd_text)])
        semantic_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]) * 100.0

        final_score = round(
            0.70 * skill_score + 0.30 * semantic_score if jd_skills else semantic_score,
            1,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Match Score", f"{final_score}%")
        m2.metric("Skill Coverage", f"{len(effective_matched)}/{len(jd_skills)}" if jd_skills else "N/A")
        m3.metric("TF-IDF Context Similarity", f"{round(semantic_score, 1)}%")

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Matched Skills & Evidence")
            if effective_matched:
                for s in effective_matched:
                    tag = " (verified override)" if s in verified_overrides else ""
                    snippet = find_evidence_snippet(resume_text, s)
                    st.markdown(f"- **{s}**{tag} — *{snippet}*")
            else:
                st.write("No direct JD skill matches found.")

        with c_right:
            st.subheader("Missing / Gap Skills")
            if effective_missing:
                for s in effective_missing:
                    st.markdown(f"- **{s}**")
            else:
                st.success("Zero skill gaps detected against parsed JD skills!")

        claims = extract_metric_claims(resume_text)
        questions = build_screening_questions(effective_missing, claims, effective_matched)

        st.subheader("3 Tailored Screening Questions")
        for idx, q in enumerate(questions, 1):
            st.markdown(f"{idx}. {q}")

        summary_lines = [
            f"1. Match Score: {final_score}% (Skills: {len(effective_matched)}/{len(jd_skills)}, Context: {round(semantic_score, 1)}%).",
            f"2. Core Strengths: {', '.join(effective_matched[:6]) if effective_matched else 'Limited direct keyword overlap'}.",
            f"3. Key Skill Gaps: {', '.join(effective_missing[:6]) if effective_missing else 'None identified'}.",
            f"4. Validation Focus: {questions[0]}",
            f"5. Recommendation: {'Proceed to technical screen' if final_score >= 65 else 'Hold / clarify gaps before advancing'}.",
        ]
        summary_text = "\n".join(summary_lines)

        st.subheader("Recruiter-Ready 5-Line Summary")
        st.code(summary_text, language="text")

        export_payload = json.dumps(
            {
                "overall_score": final_score,
                "matched_skills": effective_matched,
                "missing_skills": effective_missing,
                "screening_questions": questions,
                "five_line_summary": summary_lines,
            },
            indent=2,
        )
        st.download_button("Download Summary (.txt)", data=summary_text, file_name="candidate_summary.txt")
        st.download_button("Download Full Report (.json)", data=export_payload, file_name="match_report.json")

        with c_left:
            st.subheader("Matched Skills & Evidence")
            if effective_matched:
