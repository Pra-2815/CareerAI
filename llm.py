"""
llm.py - LLM module: personalised, grounded career explanation + 30-day action plan.

Providers (all optional - the app NEVER fails if none is configured):
  "gemini"  : Google Gemini over plain HTTPS (no SDK -> nothing to break when SDKs change)
  "claude"  : Anthropic Messages API over plain HTTPS
  "offline" : deterministic, template-based explanation built only from KG facts and the
              retrieved job-market evidence (always available, used automatically as fallback)

Keys are read from the sidebar, or from environment variables:
  GEMINI_API_KEY / GOOGLE_API_KEY , ANTHROPIC_API_KEY
Optional model overrides: GEMINI_MODEL, ANTHROPIC_MODEL

Every function returns (text, source) so the UI can show exactly what produced the answer.
"""

import hashlib
import json
import os
import urllib.error
import urllib.request

# Gemini model names change often (1.5 and 2.0 are retired, 2.5 is scheduled to retire in Oct 2026).
# The first name that answers is used and remembered; edit this list or set GEMINI_MODEL.
GEMINI_MODELS = ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash",
                 "gemini-1.5-flash-latest", "gemini-1.5-pro", "gemini-pro"]
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"
TIMEOUT_S = 20

_working_gemini_model = None
_cache = {}


# --------------------------------------------------------------------------- helpers
def env_key(provider: str) -> str:
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if provider == "claude":
        return os.getenv("ANTHROPIC_API_KEY") or ""
    return ""


def _post_json(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini(prompt: str, api_key: str) -> tuple:
    global _working_gemini_model
    override = os.getenv("GEMINI_MODEL")
    candidates = ([override] if override else []) + \
                 ([_working_gemini_model] if _working_gemini_model else []) + GEMINI_MODELS
    seen, last_err = set(), "no model tried"
    for model in candidates:
        if not model or model in seen:
            continue
        seen.add(model)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900}}
        try:
            data = _post_json(url, body, {"x-goog-api-key": api_key})
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                _working_gemini_model = model
                return text, f"Gemini ({model})"
            last_err = f"{model}: empty response"
        except urllib.error.HTTPError as e:
            last_err = f"{model}: HTTP {e.code}"
            if e.code in (400, 401, 403):       # bad key / not allowed: other models will fail too
                break
            # 404 (retired model) / 429 (quota) / 5xx -> try next model
        except Exception as e:                  # network down / timeout: no point trying other models
            last_err = f"{model}: {type(e).__name__}"
            break
    raise RuntimeError(last_err)


def _call_claude(prompt: str, api_key: str) -> tuple:
    model = os.getenv("ANTHROPIC_MODEL", ANTHROPIC_DEFAULT_MODEL)
    data = _post_json("https://api.anthropic.com/v1/messages",
                      {"model": model, "max_tokens": 900, "temperature": 0.4,
                       "messages": [{"role": "user", "content": prompt}]},
                      {"x-api-key": api_key, "anthropic-version": "2023-06-01"})
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    if not text:
        raise RuntimeError("empty response")
    return text, f"Claude ({model})"


# --------------------------------------------------------------------------- prompt
def build_prompt(profile: dict, career: str, info: dict, evidence: list, matched: list,
                 gap: list, scores: dict) -> str:
    matched_txt = ", ".join(m["name"] for m in matched[:8]) or "none recognised"
    gap_txt = ", ".join(g["name"] for g in gap[:6]) or "none"
    ev_txt = "\n".join(f"- [{e['title']}, {e['location']}] skills: {e['skills']}. {e['description']}"
                       for e in evidence[:3]) or "- (no retrieved evidence)"
    return f"""You are a career counsellor for Indian engineering students. Write a short, practical,
personalised explanation for ONE recommended career. Use ONLY the facts below - do not invent
salaries, company names, statistics or certifications that are not in the facts.

STUDENT
- Name: {profile.get('name', 'Student')}
- CGPA: {profile.get('gpa', 0) or 'not given'}
- Experience (years): {profile.get('experience_years', 0)}
- Recognised skills/tools: {', '.join(profile.get('skills', [])) or 'none'}

RECOMMENDED CAREER (from O*NET knowledge graph): {career}
- Role description: {info.get('description', '')}
- Skills the student already has that this role uses: {matched_txt}
- Core technologies the student is missing (skill gap): {gap_txt}
- Knowledge areas this role relies on most: {', '.join(info.get('knowledge', []))}
- Match score {scores['match']:.0%} (skill similarity {scores['content']:.0%}, graph affinity {scores['graph']:.0%},
  India demand index {scores['demand']:.0%} - a manually estimated prior)

RETRIEVED JOB-MARKET EVIDENCE (sample postings, India)
{ev_txt}

Write exactly three short markdown sections, under 220 words in total:
**Why this fits you** - cite the student's actual matched skills.
**What the market asks for** - based only on the retrieved evidence above.
**Your next 30 days** - exactly 3 concrete steps that close the skill gap.
Encouraging, direct, no filler."""


# --------------------------------------------------------------------------- offline explainer
def offline_explanation(profile: dict, career: str, info: dict, evidence: list,
                        matched: list, gap: list, scores: dict) -> str:
    name = profile.get("name", "Student")
    m_names = [m["name"] for m in matched if m.get("credit", 1) >= 1.0][:4] or \
              [m["name"] for m in matched][:4]
    g_names = [g["name"] for g in gap[:4]]
    first = name.split()[0] if name and name != "Student" else "You"

    # --- 1. why it fits
    if m_names:
        why = (f"{first} already work{'s' if first != 'You' else ''} with {', '.join(m_names)}, which "
               f"the knowledge graph links directly to **{career}**. Skill similarity is "
               f"{scores['content']:.0%} and graph affinity {scores['graph']:.0%}; with an India demand "
               f"index of {scores['demand']:.0%} this role ranks in your top three.")
    else:
        why = (f"None of your listed skills overlap directly with the technologies O*NET links to "
               f"**{career}**, so this role is ranked mainly on India demand ({scores['demand']:.0%}) "
               f"and on related skills reachable through the graph ({scores['graph']:.0%}). Treat it as "
               f"an exploration option.")
    top_k = ", ".join(info.get("knowledge", [])[:3])
    if top_k:
        why += f" The role leans most on: {top_k}."

    # --- 2. market evidence
    if evidence:
        ev_skills = []
        for e in evidence[:3]:
            ev_skills += [s.strip() for s in str(e["skills"]).split(",") if s.strip()]
        freq = {}
        for s in ev_skills:
            freq[s] = freq.get(s, 0) + 1
        common = [s for s, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))][:5]
        titles = ", ".join(sorted({e["title"] for e in evidence[:3]}))
        market = (f"The most relevant sample postings ({titles}) repeatedly ask for "
                  f"{', '.join(common)}.")
        in_gap = [g for g in g_names if any(g.lower() in str(e["skills"]).lower() for e in evidence[:3])]
        if in_gap:
            market += f" Of these, you are still missing: {', '.join(in_gap)}."
    else:
        market = "No job-market evidence could be retrieved for this role."

    # --- 3. plan
    if g_names:
        s1 = f"Learn the fundamentals of **{g_names[0]}**" + (f" and **{g_names[1]}**" if len(g_names) > 1 else "") + \
             " through a short hands-on course (about 10 days)."
        s2 = (f"Build one small project that combines {m_names[0] if m_names else 'your strongest skill'} "
              f"with {g_names[0]} and publish it on GitHub (about 15 days).")
    else:
        s1 = "Deepen your existing stack with one advanced, role-specific project (about 10 days)."
        s2 = "Publish the project on GitHub with a clear README and results (about 15 days)."
    s3 = "Add the project and new skills to your resume, then apply to 10 matching roles on Naukri and LinkedIn (last 5 days)."

    return (f"**Why this fits you**\n\n{why}\n\n**What the market asks for**\n\n{market}\n\n"
            f"**Your next 30 days**\n\n1. {s1}\n2. {s2}\n3. {s3}")


# --------------------------------------------------------------------------- public API
def generate_explanation(profile: dict, career: str, info: dict, evidence: list, matched: list,
                         gap: list, scores: dict, provider: str = "offline", api_key: str = "") -> tuple:
    """
    Returns (markdown_text, source_label).
    provider: "offline" | "gemini" | "claude".  The key comes from `api_key` (sidebar) or from the
    matching environment variable.  ANY provider problem (no key, no internet, quota, retired model)
    falls back to the offline explainer and says so in source_label - it never raises.
    """
    def fallback(note=""):
        text = offline_explanation(profile, career, info, evidence, matched, gap, scores)
        return text, "Offline explainer (KG + retrieved evidence)" + (f" - {note}" if note else "")

    provider = (provider or "offline").lower()
    if provider not in ("gemini", "claude"):
        return fallback()
    key = (api_key or "").strip() or env_key(provider)
    if not key:
        return fallback("no API key set")

    prompt = build_prompt(profile, career, info, evidence, matched, gap, scores)
    ck = hashlib.sha256((provider + prompt).encode("utf-8")).hexdigest()
    if ck in _cache:
        return _cache[ck]
    try:
        text, label = (_call_gemini if provider == "gemini" else _call_claude)(prompt, key)
        _cache[ck] = (text, label)
        return text, label
    except Exception as e:
        return fallback(f"{provider} unavailable: {str(e)[:70]}")


def provider_status(provider: str, api_key: str) -> str:
    """Short human-readable status for the sidebar."""
    provider = (provider or "offline").lower()
    if provider not in ("gemini", "claude"):
        return "Offline explainer - no API calls"
    return "API key found" if ((api_key or "").strip() or env_key(provider)) \
        else "No key yet - offline explainer will be used"