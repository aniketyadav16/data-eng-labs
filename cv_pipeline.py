"""
CV Data Pipeline
================
Extracts structured information from CV/Resume files (PDF or DOCX)
using an LLM and stores results in a SQLite database.

Usage:
    python cv_pipeline.py path/to/cv.pdf
    python cv_pipeline.py path/to/cv.docx --db my_cvs.db
"""

import os
import sys
import json
import sqlite3
import argparse
import logging
from pathlib import Path
from datetime import datetime

# ── Text extraction ──────────────────────────────────────────────────────────
import pdfplumber          # pip install pdfplumber
import docx                # pip install python-docx

# ── LLM client ───────────────────────────────────────────────────────────────
import anthropic           # pip install anthropic

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEXT EXTRACTION  (Python modules — fast, free, no LLM needed)
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(path: str) -> str:
    """Extract raw text from a PDF, preserving layout."""
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text(x_tolerance=2, y_tolerance=2)
            if page_text:
                text_parts.append(f"--- Page {i+1} ---\n{page_text}")
    return "\n\n".join(text_parts)


def extract_text_from_docx(path: str) -> str:
    """Extract raw text from a DOCX file."""
    doc = docx.Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    # Also extract tables
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    return "\n".join(paragraphs)


def extract_text(file_path: str) -> str:
    """Auto-detect file type and extract text."""
    ext = Path(file_path).suffix.lower()
    log.info(f"Extracting text from {ext.upper()} file: {file_path}")

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext in (".docx", ".doc"):
        return extract_text_from_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF or DOCX.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. LLM EXTRACTION  (Claude — semantic understanding of unstructured text)
# ─────────────────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are an expert CV/Resume parser. Extract ALL structured information from the CV text below.

Return ONLY a valid JSON object — no markdown, no explanation, just the JSON.

Required JSON schema:
{
  "personal_info": {
    "full_name": "string or null",
    "email": "string or null",
    "phone": "string or null",
    "location": "string or null",
    "linkedin": "string or null",
    "github": "string or null",
    "website": "string or null",
    "summary": "string or null"
  },
  "work_experience": [
    {
      "company": "string",
      "title": "string",
      "location": "string or null",
      "start_date": "YYYY-MM or YYYY or null",
      "end_date": "YYYY-MM or YYYY or 'Present' or null",
      "is_current": true/false,
      "description": "string — key responsibilities and achievements",
      "technologies": ["list of tools/tech mentioned"]
    }
  ],
  "education": [
    {
      "institution": "string",
      "degree": "string or null",
      "field_of_study": "string or null",
      "start_date": "YYYY or null",
      "end_date": "YYYY or null",
      "grade": "string or null",
      "description": "string or null"
    }
  ],
  "skills": {
    "technical": ["list of technical skills"],
    "soft": ["list of soft skills"],
    "languages": ["list of spoken languages with proficiency if mentioned"],
    "tools": ["list of tools, frameworks, platforms"]
  },
  "certifications": [
    {
      "name": "string",
      "issuer": "string or null",
      "date": "YYYY-MM or YYYY or null",
      "expiry": "YYYY-MM or YYYY or null"
    }
  ],
  "projects": [
    {
      "name": "string",
      "description": "string or null",
      "technologies": ["list"],
      "url": "string or null"
    }
  ],
  "publications": [
    {
      "title": "string",
      "journal": "string or null",
      "date": "string or null",
      "url": "string or null"
    }
  ],
  "awards": [
    {
      "title": "string",
      "issuer": "string or null",
      "date": "string or null"
    }
  ],
  "total_years_experience": "number or null",
  "seniority_level": "Junior / Mid / Senior / Lead / Executive or null",
  "primary_domain": "e.g. Software Engineering, Data Science, Marketing, etc."
}

Rules:
- Use null for missing fields, never empty strings for optional fields.
- Infer total_years_experience from work history if not stated.
- Be thorough — do not skip any section present in the CV.
- Return ONLY the JSON object.

CV TEXT:
\"\"\"
{cv_text}
\"\"\"
"""

def extract_cv_data(raw_text: str, api_key: str = None) -> dict:
    """
    Send CV text to Claude and get back structured JSON.
    Uses the Anthropic API key from the environment if not provided.
    """
    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    log.info("Sending CV text to Claude for structured extraction...")

    prompt = EXTRACTION_PROMPT.format(cv_text=raw_text[:12000])  # safe token limit

    message = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text.strip()

    # Strip accidental markdown fences
    if response_text.startswith("```"):
        response_text = response_text.split("```")[1]
        if response_text.startswith("json"):
            response_text = response_text[4:]

    try:
        data = json.loads(response_text)
        log.info("LLM extraction successful.")
        return data
    except json.JSONDecodeError as e:
        log.error(f"Failed to parse LLM response as JSON: {e}")
        log.debug(f"Raw response: {response_text[:500]}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATABASE  (SQLite via sqlite3 — no ORM dependency for portability)
# ─────────────────────────────────────────────────────────────────────────────

DDL = """
-- Core candidate record
CREATE TABLE IF NOT EXISTS candidates (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file     TEXT NOT NULL,
    full_name       TEXT,
    email           TEXT,
    phone           TEXT,
    location        TEXT,
    linkedin        TEXT,
    github          TEXT,
    website         TEXT,
    summary         TEXT,
    total_years_exp REAL,
    seniority_level TEXT,
    primary_domain  TEXT,
    raw_json        TEXT,          -- full LLM output stored for auditing
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS work_experience (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    company         TEXT,
    title           TEXT,
    location        TEXT,
    start_date      TEXT,
    end_date        TEXT,
    is_current      INTEGER DEFAULT 0,
    description     TEXT,
    technologies    TEXT           -- JSON array stored as text
);

CREATE TABLE IF NOT EXISTS education (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    institution     TEXT,
    degree          TEXT,
    field_of_study  TEXT,
    start_date      TEXT,
    end_date        TEXT,
    grade           TEXT,
    description     TEXT
);

CREATE TABLE IF NOT EXISTS skills (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    category        TEXT,          -- technical | soft | language | tool
    skill_name      TEXT
);

CREATE TABLE IF NOT EXISTS certifications (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    name            TEXT,
    issuer          TEXT,
    issue_date      TEXT,
    expiry_date     TEXT
);

CREATE TABLE IF NOT EXISTS projects (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    name            TEXT,
    description     TEXT,
    technologies    TEXT,          -- JSON array
    url             TEXT
);

CREATE TABLE IF NOT EXISTS publications (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    title           TEXT,
    journal         TEXT,
    pub_date        TEXT,
    url             TEXT
);

CREATE TABLE IF NOT EXISTS awards (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
    title           TEXT,
    issuer          TEXT,
    award_date      TEXT
);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    """Create the database and all tables if they don't exist."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    conn.commit()
    log.info(f"Database ready: {db_path}")
    return conn


def store_cv(conn: sqlite3.Connection, data: dict, source_file: str) -> int:
    """Insert a parsed CV into the database. Returns the new candidate ID."""
    cur = conn.cursor()

    personal = data.get("personal_info", {})

    # ── candidates ──────────────────────────────────────────────────────────
    cur.execute(
        """INSERT INTO candidates
           (source_file, full_name, email, phone, location,
            linkedin, github, website, summary,
            total_years_exp, seniority_level, primary_domain, raw_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            source_file,
            personal.get("full_name"),
            personal.get("email"),
            personal.get("phone"),
            personal.get("location"),
            personal.get("linkedin"),
            personal.get("github"),
            personal.get("website"),
            personal.get("summary"),
            data.get("total_years_experience"),
            data.get("seniority_level"),
            data.get("primary_domain"),
            json.dumps(data),
        ),
    )
    candidate_id = cur.lastrowid

    # ── work_experience ──────────────────────────────────────────────────────
    for job in data.get("work_experience", []):
        cur.execute(
            """INSERT INTO work_experience
               (candidate_id, company, title, location, start_date, end_date,
                is_current, description, technologies)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                candidate_id,
                job.get("company"),
                job.get("title"),
                job.get("location"),
                job.get("start_date"),
                job.get("end_date"),
                1 if job.get("is_current") else 0,
                job.get("description"),
                json.dumps(job.get("technologies", [])),
            ),
        )

    # ── education ────────────────────────────────────────────────────────────
    for edu in data.get("education", []):
        cur.execute(
            """INSERT INTO education
               (candidate_id, institution, degree, field_of_study,
                start_date, end_date, grade, description)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                candidate_id,
                edu.get("institution"),
                edu.get("degree"),
                edu.get("field_of_study"),
                edu.get("start_date"),
                edu.get("end_date"),
                edu.get("grade"),
                edu.get("description"),
            ),
        )

    # ── skills ───────────────────────────────────────────────────────────────
    skills_map = {
        "technical": data.get("skills", {}).get("technical", []),
        "soft":      data.get("skills", {}).get("soft", []),
        "language":  data.get("skills", {}).get("languages", []),
        "tool":      data.get("skills", {}).get("tools", []),
    }
    for category, skill_list in skills_map.items():
        for skill in skill_list:
            cur.execute(
                "INSERT INTO skills (candidate_id, category, skill_name) VALUES (?,?,?)",
                (candidate_id, category, skill),
            )

    # ── certifications ───────────────────────────────────────────────────────
    for cert in data.get("certifications", []):
        cur.execute(
            """INSERT INTO certifications
               (candidate_id, name, issuer, issue_date, expiry_date)
               VALUES (?,?,?,?,?)""",
            (
                candidate_id,
                cert.get("name"),
                cert.get("issuer"),
                cert.get("date"),
                cert.get("expiry"),
            ),
        )

    # ── projects ─────────────────────────────────────────────────────────────
    for proj in data.get("projects", []):
        cur.execute(
            """INSERT INTO projects
               (candidate_id, name, description, technologies, url)
               VALUES (?,?,?,?,?)""",
            (
                candidate_id,
                proj.get("name"),
                proj.get("description"),
                json.dumps(proj.get("technologies", [])),
                proj.get("url"),
            ),
        )

    # ── publications ─────────────────────────────────────────────────────────
    for pub in data.get("publications", []):
        cur.execute(
            """INSERT INTO publications
               (candidate_id, title, journal, pub_date, url)
               VALUES (?,?,?,?,?)""",
            (
                candidate_id,
                pub.get("title"),
                pub.get("journal"),
                pub.get("date"),
                pub.get("url"),
            ),
        )

    # ── awards ───────────────────────────────────────────────────────────────
    for award in data.get("awards", []):
        cur.execute(
            """INSERT INTO awards (candidate_id, title, issuer, award_date)
               VALUES (?,?,?,?)""",
            (candidate_id, award.get("title"), award.get("issuer"), award.get("date")),
        )

    conn.commit()
    log.info(f"Stored candidate ID={candidate_id}: {personal.get('full_name', 'Unknown')}")
    return candidate_id


# ─────────────────────────────────────────────────────────────────────────────
# 4. PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(file_path: str, db_path: str = "cvs.db", api_key: str = None) -> dict:
    """
    Full end-to-end pipeline:
      1. Extract text from CV file
      2. Send to LLM for structured extraction
      3. Store results in SQLite
    Returns the parsed data dict.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CV file not found: {file_path}")

    # Step 1 — Text extraction (Python modules)
    raw_text = extract_text(file_path)
    if not raw_text.strip():
        raise ValueError("Could not extract any text from the file. It may be a scanned/image PDF.")

    log.info(f"Extracted {len(raw_text)} characters of text.")

    # Step 2 — LLM structured extraction
    parsed_data = extract_cv_data(raw_text, api_key=api_key)

    # Step 3 — Persist to database
    conn = init_db(db_path)
    candidate_id = store_cv(conn, parsed_data, source_file=file_path)
    conn.close()

    log.info(f"Pipeline complete. Candidate ID: {candidate_id}")
    return {"candidate_id": candidate_id, "data": parsed_data}


# ─────────────────────────────────────────────────────────────────────────────
# 5. QUERY HELPERS  (handy for inspecting the database)
# ─────────────────────────────────────────────────────────────────────────────

def query_candidate(db_path: str, candidate_id: int) -> dict:
    """Retrieve a full candidate profile from the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    def rows(sql, *args):
        return [dict(r) for r in conn.execute(sql, args).fetchall()]

    candidate = dict(conn.execute(
        "SELECT * FROM candidates WHERE id=?", (candidate_id,)
    ).fetchone())

    candidate["work_experience"] = rows(
        "SELECT * FROM work_experience WHERE candidate_id=?", candidate_id)
    candidate["education"] = rows(
        "SELECT * FROM education WHERE candidate_id=?", candidate_id)
    candidate["skills"] = rows(
        "SELECT * FROM skills WHERE candidate_id=?", candidate_id)
    candidate["certifications"] = rows(
        "SELECT * FROM certifications WHERE candidate_id=?", candidate_id)
    candidate["projects"] = rows(
        "SELECT * FROM projects WHERE candidate_id=?", candidate_id)
    candidate["publications"] = rows(
        "SELECT * FROM publications WHERE candidate_id=?", candidate_id)
    candidate["awards"] = rows(
        "SELECT * FROM awards WHERE candidate_id=?", candidate_id)

    conn.close()
    return candidate


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse a CV/Resume and store it in a SQLite database."
    )
    parser.add_argument("file", help="Path to the CV file (.pdf or .docx)")
    parser.add_argument("--db", default="cvs.db", help="SQLite database path (default: cvs.db)")
    parser.add_argument("--api-key", help="Anthropic API key (or set ANTHROPIC_API_KEY env var)")
    parser.add_argument("--output-json", help="Also save extracted JSON to this file")
    args = parser.parse_args()

    result = run_pipeline(
        file_path=args.file,
        db_path=args.db,
        api_key=args.api_key,
    )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(result["data"], f, indent=2)
        log.info(f"JSON saved to {args.output_json}")

    print(json.dumps(result["data"], indent=2))
