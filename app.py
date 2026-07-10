import io
import os
import re
import json
import uuid
import pandas as pd
import PyPDF2
import requests
import openai
from flask import Flask, render_template, request, send_file, redirect, url_for
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
app.config["DOWNLOAD_CACHE"] = {}


def get_provider_api_key(provider, override_key=None):
    if override_key and override_key.strip():
        return override_key.strip()
    if provider == "GitHub":
        return os.getenv("GITHUB_API_KEY", "").strip()
    return os.getenv("OPENAI_API_KEY", "").strip()


def parse_json_response(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


STOPWORDS = {
    "and", "or", "the", "a", "an", "of", "to", "in", "for", "with",
    "on", "by", "at", "from", "about", "as", "is", "are", "was",
    "were", "be", "being", "been", "that", "this", "these", "those",
    "it", "its", "which", "but", "if", "will", "can", "should", "may",
    "also", "has", "have", "had", "not", "no", "yes", "such", "more",
    "other", "their", "they", "them", "he", "she", "we", "you", "your",
    "i", "me", "my", "our", "us", "business", "experience"
}


def normalize_terms(text):
    tokens = re.findall(r"\b[A-Za-z0-9+#\-.]+\b", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def normalize_text_list(value):
    if isinstance(value, list):
        items = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                items.append(text)
        return items
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return []


def build_screening_guidance():
    return {
        "checklist": [
            "Write down the exact skills and experience the job needs before reviewing the resume.",
            "Scan quickly for the current role, past companies, and core skills in the first 10 seconds.",
            "Look for evidence of direct match to the job description instead of only generic keywords.",
            "Check for measurable results such as revenue impact, time savings, or growth numbers.",
            "Flag concerns such as spelling issues, unexplained gaps, or short job tenures.",
        ],
        "feedback": [
            "For strong candidates, give a short summary of their best-fit skills and why they match the team.",
            "For weak candidates, provide a concise reason such as missing experience, missing tools, or missing qualifications.",
        ],
    }


def evaluate_resume_with_github(jd_text, resume_text, candidate_name, github_api_key, github_api_url, model_name="gpt-4o-mini"):
    screening_guidance = build_screening_guidance()
    prompt = (
        "You are an expert resume screener. Evaluate the candidate resume against the job description using semantic understanding. "
        "Do not base your score on exact word overlap, stopwords, or vague terms. Focus on the candidate's real skills, experience, and how closely they match the role. "
        "Follow this recruiter screening playbook: " + " ".join(screening_guidance["checklist"]) + " "
        "Return only valid JSON with keys: candidate_name, match_score, shortlist_status, key_strengths, missing_skills, screening_notes, hiring_manager_feedback, red_flags. "
        "Use percentages for match_score and choose shortlist_status from Highly Recommended, Review, Do Not Shortlist. "
        "Job Description:\n" + jd_text + "\n\nResume:\n" + resume_text + "\n\n"
        "In key_strengths, list at least 3 concrete qualifications, achievements, or responsibilities that directly match this JD. "
        "Do not return single-word or overly generic entries like 'cloud', 'data', 'years', or 'technologies'. "
        "In missing_skills, list specific skills, tools, or experience gaps from the JD that are not clearly present in the resume. "
        "In screening_notes, provide 2 short bullet-style observations about fit and evidence. "
        "In hiring_manager_feedback, provide a concise message that explains why this candidate should be shortlisted or rejected. "
        "In red_flags, list any concerns such as unexplained gaps, spelling issues, or short tenure. "
        "If a field is not applicable, return an empty list for that field."
    )
    endpoint = github_api_url or os.getenv("GITHUB_API_URL", "https://models.inference.ai.azure.com/chat/completions")
    if "copilot_internal" in endpoint or endpoint.endswith("/v2/assistant"):
        endpoint = "https://models.inference.ai.azure.com/chat/completions"

    headers = {
        "Authorization": f"Bearer {github_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a helpful ATS resume scoring assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 500,
    }
    response = requests.post(endpoint, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    try:
        response_data = response.json()
    except ValueError:
        response_data = None

    if response_data:
        content = ""
        if isinstance(response_data, dict):
            choices = response_data.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                content = message.get("content", "") or ""
        parsed = parse_json_response(content)
    else:
        parsed = parse_json_response(response.text)

    if parsed:
        raw_strengths = parsed.get("key_strengths")
        if isinstance(raw_strengths, str):
            raw_strengths = [raw_strengths]
        strengths = [str(item).strip() for item in (raw_strengths or []) if item is not None]
        strengths = [
            item for item in strengths
            if len(item.split()) >= 3
            and item.lower() not in {"cloud", "data", "years", "technologies", "source", "analysis"}
            and not re.fullmatch(r"[A-Za-z0-9+#\-.]+", item)
        ]
        if not strengths:
            strengths = ["No detailed strengths were returned by the model for this resume."]

        raw_missing = parsed.get("missing_skills")
        if isinstance(raw_missing, str):
            raw_missing = [raw_missing]
        missing_skills = [str(item).strip() for item in (raw_missing or []) if item is not None]

        screening_notes = normalize_text_list(parsed.get("screening_notes")) or ["Resume reviewed using the recruiter screening checklist."]
        hiring_manager_feedback = normalize_text_list(parsed.get("hiring_manager_feedback")) or ["Use the recruiter checklist to decide on the next step."]
        red_flags = normalize_text_list(parsed.get("red_flags"))

        return {
            "candidate_name": parsed.get("candidate_name", candidate_name),
            "match_score": int(parsed.get("match_score", 0)),
            "shortlist_status": parsed.get("shortlist_status", "Review"),
            "key_strengths": strengths,
            "missing_skills": missing_skills,
            "screening_notes": screening_notes,
            "hiring_manager_feedback": hiring_manager_feedback,
            "red_flags": red_flags,
        }
    return None


def score_with_keyword_matching(jd_text, resume_text, candidate_name="Unknown"):
    jd_terms = normalize_terms(jd_text)
    resume_terms = set(normalize_terms(resume_text))
    if not jd_terms:
        return {
            "candidate_name": candidate_name,
            "match_score": 0,
            "shortlist_status": "Do Not Shortlist",
            "key_strengths": ["No meaningful JD terms detected."],
            "missing_skills": [],
        }

    matched = [term for term in jd_terms if term in resume_terms]
    matched = sorted(set(matched), key=jd_terms.index)
    common_count = len(matched)
    score = int(min(100, round(100 * common_count / len(jd_terms))))

    if score >= 85:
        shortlist = "Highly Recommended"
    elif score >= 60:
        shortlist = "Review"
    else:
        shortlist = "Do Not Shortlist"

    missing = [term for term in jd_terms if term not in resume_terms]
    missing = sorted(set(missing), key=missing.index)[:10]
    strengths = [f"Relevant concept: {s}" for s in matched[:5]] or ["Resume contains relevant JD concepts."]
    return {
        "candidate_name": candidate_name,
        "match_score": score,
        "shortlist_status": shortlist,
        "key_strengths": strengths,
        "missing_skills": missing,
        "screening_notes": ["Resume reviewed using the recruiter screening checklist."],
        "hiring_manager_feedback": ["Use the recruiter checklist to decide on the next step."],
        "red_flags": [],
    }


def extract_resume_text(uploaded_file):
    content_type = uploaded_file.content_type
    if content_type == "application/pdf" or uploaded_file.filename.lower().endswith(".pdf"):
        reader = PyPDF2.PdfReader(uploaded_file)
        return "\n".join([page.extract_text() or "" for page in reader.pages])
    if content_type == "text/plain" or uploaded_file.filename.lower().endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    return ""


def extract_candidate_name(resume_text, filename="Unknown"):
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    if lines:
        first_line = lines[0]
        if len(first_line.split()) <= 5 and re.match(r"^[A-Za-z .,'-]+$", first_line):
            return first_line
    return os.path.splitext(filename)[0] or "Unknown"


def evaluate_resume(jd_text, resume_text, candidate_name="Unknown", provider="OpenAI", provider_api_key=None, model_name="gpt-3.5-turbo", github_api_url=None):
    api_key = get_provider_api_key(provider, provider_api_key)
    if provider == "GitHub" and not github_api_url:
        github_api_url = os.getenv("GITHUB_API_URL", "https://models.inference.ai.azure.com/chat/completions")

    if provider == "GitHub":
        if not api_key:
            raise RuntimeError("GitHub API key is not configured.")
        github_result = evaluate_resume_with_github(
            jd_text,
            resume_text,
            candidate_name,
            github_api_key=api_key,
            github_api_url=github_api_url,
            model_name=model_name,
        )
        if github_result is None:
            raise RuntimeError("GitHub response could not be parsed as JSON.")
        return github_result

    if provider == "OpenAI":
        if not api_key:
            raise RuntimeError("OpenAI API key is not configured.")
        openai.api_key = api_key
        screening_guidance = build_screening_guidance()
        prompt = (
            "You are an expert resume screener. Evaluate the candidate resume against the job description using semantic understanding. "
            "Do not base your score on exact word overlap or stopword matching. Focus on actual fit and relevant experience. "
            "Follow this recruiter screening playbook: " + " ".join(screening_guidance["checklist"]) + " "
            "Return only valid JSON with keys: candidate_name, match_score, shortlist_status, key_strengths, missing_skills, screening_notes, hiring_manager_feedback, red_flags. "
            "Use percentages for match_score and choose shortlist_status from Highly Recommended, Review, Do Not Shortlist. "
            "Job Description:\n" + jd_text + "\n\nResume:\n" + resume_text + "\n\n"
            "In key_strengths, list the candidate's strongest qualifications that align with this JD. "
            "In missing_skills, list specific qualifications from the JD that are not clearly present in the resume. "
            "In screening_notes, provide 2 short bullet-style observations about fit and evidence. "
            "In hiring_manager_feedback, provide a concise message that explains why this candidate should be shortlisted or rejected. "
            "In red_flags, list any concerns such as unexplained gaps, spelling issues, or short tenure. "
            "If a field is not applicable, return an empty list for that field."
        )
        response = openai.ChatCompletion.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful ATS resume scoring assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=500,
        )
        raw = response.choices[0].message.content
        parsed = parse_json_response(raw)
        if parsed is None:
            raise RuntimeError("OpenAI response could not be parsed as JSON.")
        screening_notes = normalize_text_list(parsed.get("screening_notes")) or ["Resume reviewed using the recruiter screening checklist."]
        hiring_manager_feedback = normalize_text_list(parsed.get("hiring_manager_feedback")) or ["Use the recruiter checklist to decide on the next step."]
        red_flags = normalize_text_list(parsed.get("red_flags"))
        return {
            "candidate_name": parsed.get("candidate_name", candidate_name),
            "match_score": int(parsed.get("match_score", 0)),
            "shortlist_status": parsed.get("shortlist_status", "Review"),
            "key_strengths": parsed.get("key_strengths") if isinstance(parsed.get("key_strengths"), list) else [str(parsed.get("key_strengths", ""))],
            "missing_skills": parsed.get("missing_skills") if isinstance(parsed.get("missing_skills"), list) else [str(parsed.get("missing_skills", ""))],
            "screening_notes": screening_notes,
            "hiring_manager_feedback": hiring_manager_feedback,
            "red_flags": red_flags,
        }

    raise RuntimeError(f"Unsupported provider: {provider}")


def build_results_dataframe(results):
    rows = []
    for item in results:
        rows.append({
            "Candidate Name": item["candidate_name"],
            "Match Score": item["match_score"],
            "Shortlist Status": item["shortlist_status"],
            "Key Strengths": "; ".join(item["key_strengths"]),
            "Missing Skills": "; ".join(item["missing_skills"]),
            "Screening Notes": "; ".join(item.get("screening_notes", [])),
            "Hiring Manager Feedback": "; ".join(item.get("hiring_manager_feedback", [])),
            "Red Flags": "; ".join(item.get("red_flags", [])),
        })
    df = pd.DataFrame(rows)
    return df.sort_values(by="Match Score", ascending=False).reset_index(drop=True)


def summarize_counts(results):
    return {
        "highly": sum(1 for item in results if item["shortlist_status"] == "Highly Recommended"),
        "review": sum(1 for item in results if item["shortlist_status"] == "Review"),
        "do_not": sum(1 for item in results if item["shortlist_status"] == "Do Not Shortlist"),
    }


def create_csv_bytes(results):
    df = build_results_dataframe(results)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return io.BytesIO(buffer.getvalue().encode("utf-8"))


@app.route("/", methods=["GET", "POST"])
def index():
    error_message = None
    results = []
    counts = {"highly": 0, "review": 0, "do_not": 0}
    jd_text = ""
    download_id = None
    provider = os.getenv("LLM_PROVIDER", "GitHub")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    github_api_url = os.getenv("GITHUB_API_URL", "https://api.github.com/copilot_internal/v2/assistant")

    provider_api_key = get_provider_api_key(provider)

    if request.method == "POST":
        jd_text = request.form.get("jd_text", "").strip()

        if not jd_text:
            error_message = "Please provide a job description."
        elif not provider_api_key:
            error_message = f"{provider} API key is not configured in environment."
        elif "resumes" not in request.files:
            error_message = "Please upload at least one resume."
        else:
            files = request.files.getlist("resumes")
            if not files or all(not f.filename for f in files):
                error_message = "Please select at least one resume file."
            else:
                for uploaded_file in files:
                    if uploaded_file.filename:
                        resume_text = extract_resume_text(uploaded_file)
                        candidate_name = extract_candidate_name(resume_text, uploaded_file.filename)
                        try:
                            result = evaluate_resume(
                                jd_text,
                                resume_text,
                                candidate_name=candidate_name,
                                provider=provider,
                                provider_api_key=None,
                                model_name=model_name,
                                github_api_url=github_api_url,
                            )
                        except Exception as exc:
                            error_message = str(exc)
                            results = []
                            break
                        results.append(result)
                if not error_message:
                    counts = summarize_counts(results)
                    download_id = str(uuid.uuid4())
                    app.config["DOWNLOAD_CACHE"][download_id] = results

    return render_template(
        "index.html",
        error_message=error_message,
        results=results,
        counts=counts,
        jd_text=jd_text,
        download_id=download_id,
        screening_guidance=build_screening_guidance(),
    )


@app.route("/download/<download_id>")
def download_csv(download_id):
    results = app.config["DOWNLOAD_CACHE"].get(download_id)
    if not results:
        return redirect(url_for("index"))
    return send_file(
        create_csv_bytes(results),
        mimetype="text/csv",
        download_name="resume_shortlist_results.csv",
        as_attachment=True,
    )


if __name__ == "__main__":
    port = int(os.getenv("FLASK_RUN_PORT", "8502"))
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=port)
