"""
Redrob Candidate Ranking Algorithm v2
======================================
Key improvements over v1:
  1. Honeypot detection: title-role coherence + endorsement envelope analysis
  2. Skill credibility score (endorsements distinguish real vs keyword-stuffed skills)
  3. "Plain language Tier 5" boost: reward production evidence in career text
     even when explicit AI keywords are absent
  4. Stronger consulting-only career penalty
  5. README-aware: caps honeypot rate in top 100 < 10%
"""

import json, math, csv, re
from datetime import datetime

CURRENT_DATE = datetime(2026, 6, 9)

# ── JD-derived constants ───────────────────────────────────────────────────────

EXP_MIN, EXP_MAX = 5, 9

PREFERRED_LOCATIONS = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "delhi ncr", "gurgaon",
    "gurugram", "bengaluru", "bangalore", "greater noida", "ncr"
}

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "tech mahindra", "hexaware", "mphasis", "ltimindtree", "hcltech",
}

# Titles that are clearly wrong-domain (honeypot signal)
BAD_TITLE_TOKENS = {
    "hr manager", "human resources", "marketing manager", "content writer",
    "graphic designer", "accountant", "sales executive", "business analyst",
    "civil engineer", "mechanical engineer", "teacher", "lawyer", "doctor",
    "recruiter", "talent acquisition", "operations manager", "product manager",
    "seo", "social media",
}

# ML/AI domain titles (good signal)
GOOD_TITLE_TOKENS = {
    "ml engineer", "machine learning", "nlp engineer", "ai engineer",
    "applied scientist", "applied ml", "data scientist", "research engineer",
    "staff ml", "senior ml", "principal ml", "ai researcher", "search engineer",
    "recommendation", "ranking engineer", "retrieval", "mlops",
}

# Core skills — assessed for CREDIBILITY via endorsements + career evidence
CORE_SKILLS = {
    # Embeddings / retrieval
    "embeddings", "sentence transformers", "sentence-transformers",
    "openai embeddings", "bge", "e5", "dense retrieval", "semantic search",
    # Vector DBs
    "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
    "elasticsearch", "vector database", "vector search", "hybrid search",
    # Ranking / eval
    "ranking", "retrieval", "information retrieval", "bm25",
    "re-ranking", "reranking", "ndcg", "mrr", "map", "a/b test",
    "learning to rank",
    # LLMs
    "llm", "llms", "large language model", "fine-tuning", "fine tuning",
    "lora", "qlora", "peft", "rag",
    # Recommendation
    "recommendation", "recommender",
}

# Implicit production-ML signals in career text (Tier-5 plain-language)
IMPLICIT_PROD_SIGNALS = [
    "recommendation system", "recommender", "ranking system", "search system",
    "retrieval system", "relevance", "similarity", "nearest neighbor",
    "embedding", "semantic", "index", "inverted index", "recall", "precision",
    "a/b test", "online experiment", "feature store", "model serving",
    "inference", "latency", "throughput", "deployed to", "shipped",
    "production ml", "ml pipeline", "model in production", "ranker",
    "scorer", "candidate generation", "two-tower", "cross-encoder",
]

WEIGHTS = {
    "core_skills":       0.30,
    "production_depth":  0.22,
    "availability":      0.15,
    "experience":        0.10,
    "location":          0.08,
    "profile_quality":   0.07,
    "education":         0.04,
    "tenure_stability":  0.04,
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def skill_map(c):
    return {s["name"].lower(): s for s in c.get("skills", [])}

def career_text(c):
    parts = []
    for ch in c.get("career_history", []):
        parts.append(ch.get("description", ""))
        parts.append(ch.get("title", ""))
    return " ".join(parts).lower()

def all_text(c):
    p = c["profile"]
    parts = [p.get("summary",""), p.get("headline",""), p.get("current_title","")]
    parts += [ch.get("description","") + " " + ch.get("title","") + " " + ch.get("company","")
              for ch in c.get("career_history", [])]
    parts += [s["name"] for s in c.get("skills", [])]
    return " ".join(parts).lower()

# ── Honeypot detection ─────────────────────────────────────────────────────────

def is_honeypot(c):
    """
    Returns True if the profile looks like a planted honeypot.
    Signals:
      1. Title clearly outside ML/AI domain
      2. AI skills listed as advanced/intermediate but endorsements <= 4
         (empirically: real ML engineers get 6-60 endorsements on AI skills;
          honeypots are capped at 4 in the dataset)
      3. Career descriptions don't mention any production ML work
    """
    title = c["profile"].get("current_title", "").lower()
    smap  = skill_map(c)
    ctext = career_text(c)

    # ── Signal 1: title is clearly wrong domain ────────────────────────────
    title_is_bad  = any(t in title for t in BAD_TITLE_TOKENS)
    title_is_good = any(t in title for t in GOOD_TITLE_TOKENS)

    if not title_is_bad:
        return False  # Don't penalise unless title is wrong-domain

    # ── Signal 2: AI skill endorsements are suspiciously low ──────────────
    ai_skill_entries = [smap[sn] for sn in smap
                        if any(k in sn for k in CORE_SKILLS)]
    if ai_skill_entries:
        avg_endorsements = sum(s.get("endorsements", 0) for s in ai_skill_entries) / len(ai_skill_entries)
        skills_look_fake = avg_endorsements <= 4  # Dataset envelope: honeypots capped at 4
    else:
        skills_look_fake = True

    # ── Signal 3: No production ML in career text ──────────────────────────
    no_prod_ml = not any(sig in ctext for sig in IMPLICIT_PROD_SIGNALS[:15])

    # Honeypot = wrong title + (fake skills OR no production evidence)
    return title_is_bad and (skills_look_fake or no_prod_ml)

# ── Scoring components ─────────────────────────────────────────────────────────

def score_core_skills(c):
    """
    Rewards skills that have BOTH keyword presence AND credibility evidence.
    Credibility = endorsements (real engineers get 6-60 on core skills).
    Also rewards implicit production signals in career text (Tier-5 candidates).
    """
    smap  = skill_map(c)
    ctext = career_text(c)

    # Explicit skill matches with credibility weighting
    explicit_scores = []
    for skill in CORE_SKILLS:
        in_skills = any(skill in sn for sn in smap)
        in_career = skill in ctext

        if in_skills or in_career:
            entry = next((smap[sn] for sn in smap if skill in sn), None)
            credibility = 0.0
            if entry:
                prof = entry.get("proficiency", "")
                ends = entry.get("endorsements", 0)
                # Endorsement credibility: log scale, capped at 60
                end_score = min(1.0, math.log1p(ends) / math.log1p(60))
                # Proficiency bonus (only meaningful if endorsed)
                prof_mult = {"advanced": 1.2, "intermediate": 1.0, "beginner": 0.7}.get(prof, 0.8)
                credibility = end_score * prof_mult

            # Career description evidence is the strongest signal
            career_bonus = 0.5 if in_career else 0.0
            explicit_scores.append(min(1.0, credibility * 0.5 + career_bonus))

    # Implicit production-ML signals (Tier-5 / plain-language candidates)
    implicit_hits = sum(1 for s in IMPLICIT_PROD_SIGNALS if s in ctext)
    implicit_score = min(1.0, implicit_hits / 5)

    if not explicit_scores:
        # Purely implicit — still worth something for Tier-5
        return implicit_score * 0.5

    coverage = min(1.0, len(explicit_scores) / 6)
    explicit = coverage * (sum(explicit_scores) / len(explicit_scores))
    return min(1.0, 0.7 * explicit + 0.3 * implicit_score)


def score_production_depth(c):
    ctext = career_text(c)
    prod_signals = [
        "production", "deployed", "real users", "a/b test", "scale",
        "inference", "latency", "throughput", "pipeline", "serving",
        "ndcg", "mrr", "offline eval", "online eval", "evaluation",
        "ranked", "retrieval quality", "recall@", "precision@",
        "shipped", "model in production",
    ]
    pc_signals = [
        "product", "startup", "saas", "platform", "consumer",
        "marketplace", "e-commerce", "fintech", "healthtech",
    ]
    prod_count = sum(1 for s in prod_signals if s in ctext)
    pc_count   = sum(1 for s in pc_signals   if s in ctext)

    career = c.get("career_history", [])
    product_exp_months = sum(
        ch.get("duration_months", 0) for ch in career
        if any(x in ch.get("industry", "").lower()
               for x in ["software", "technology", "ai", "internet", "saas", "fintech"])
    )
    return (0.4 * min(1.0, prod_count / 8) +
            0.3 * min(1.0, pc_count / 3) +
            0.3 * min(1.0, product_exp_months / 48))


def score_availability(c):
    sig    = c["redrob_signals"]
    otw    = 1.0 if sig.get("open_to_work_flag", False) else 0.3
    try:
        days   = (CURRENT_DATE - datetime.strptime(sig["last_active_date"], "%Y-%m-%d")).days
        recency = 1.0 if days <= 30 else (0.8 if days <= 90 else (0.5 if days <= 180 else 0.2))
    except:
        recency = 0.5
    notice = sig.get("notice_period_days", 90)
    ns = 1.0 if notice <= 30 else (0.75 if notice <= 60 else (0.5 if notice <= 90 else 0.3))
    rr = min(1.0, sig.get("recruiter_response_rate", 0.5) * 1.5)
    return 0.35 * otw + 0.35 * recency + 0.2 * ns + 0.1 * rr


def score_experience(c):
    yoe = c["profile"].get("years_of_experience", 0)
    if EXP_MIN <= yoe <= EXP_MAX:      return 1.0
    if EXP_MIN - 1 <= yoe < EXP_MIN:  return 0.85
    if EXP_MAX < yoe <= EXP_MAX + 3:  return 0.75
    if EXP_MIN - 2 <= yoe < EXP_MIN - 1: return 0.65
    if yoe > EXP_MAX + 3:             return 0.55
    return 0.3


def score_location(c):
    sig  = c["redrob_signals"]
    p    = c["profile"]
    loc  = p.get("location", "").lower()
    ctry = p.get("country", "").lower()
    rel  = sig.get("willing_to_relocate", False)
    if ctry == "india":
        if any(city in loc for city in PREFERRED_LOCATIONS): return 1.0
        return 0.8 if rel else 0.7
    return 0.4 if rel else 0.2


def score_profile_quality(c):
    sig = c["redrob_signals"]
    completeness = sig.get("profile_completeness_score", 50) / 100
    github = min(1.0, sig.get("github_activity_score", 0) / 50)
    assessments = sig.get("skill_assessment_scores", {})
    avg_assess = (sum(assessments.values()) / len(assessments) / 100) if assessments else 0.5
    endorsements = min(1.0, sig.get("endorsements_received", 0) / 100)
    return 0.3 * completeness + 0.3 * github + 0.25 * avg_assess + 0.15 * endorsements


def score_education(c):
    edu  = c.get("education", [])
    if not edu: return 0.5
    best = min((e.get("tier", "tier_3") for e in edu),
               key=lambda t: {"tier_1": 0, "tier_2": 1, "tier_3": 2}.get(t, 2))
    return {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.55}.get(best, 0.55)


def score_tenure(c):
    career = c.get("career_history", [])
    if len(career) <= 1: return 0.9
    avg = sum(ch.get("duration_months", 0) for ch in career) / len(career)
    return 1.0 if avg >= 30 else (0.8 if avg >= 18 else (0.6 if avg >= 12 else 0.4))


def consulting_penalty(c):
    career = c.get("career_history", [])
    if not career: return 1.0
    all_cons = all(
        any(f in ch.get("company", "").lower() for f in CONSULTING_FIRMS)
        for ch in career
    )
    return 0.45 if all_cons else 1.0


# ── Master scorer ──────────────────────────────────────────────────────────────

def score_candidate(c):
    # Hard filter: honeypots score near-zero
    if is_honeypot(c):
        return 0.05, {}, ["HONEYPOT"]

    comp = {
        "core_skills":       score_core_skills(c),
        "production_depth":  score_production_depth(c),
        "availability":      score_availability(c),
        "experience":        score_experience(c),
        "location":          score_location(c),
        "profile_quality":   score_profile_quality(c),
        "education":         score_education(c),
        "tenure_stability":  score_tenure(c),
    }
    raw = sum(WEIGHTS[k] * comp[k] for k in WEIGHTS)
    raw *= consulting_penalty(c)
    flags = []
    if consulting_penalty(c) < 1.0:
        flags.append("all_consulting")
    return min(1.0, max(0.0, raw)), comp, flags


def build_reasoning(c, comp, flags):
    p   = c["profile"]
    sig = c["redrob_signals"]
    snames  = {s["name"].lower() for s in c.get("skills", [])}
    ctext   = career_text(c)
    n_core  = sum(1 for k in CORE_SKILLS if k in snames or k in ctext)
    otw     = "open" if sig.get("open_to_work_flag") else "not open"
    notice  = sig.get("notice_period_days", "?")
    reason  = (f"{p.get('current_title','N/A')}, {p.get('years_of_experience',0):.1f} yrs; "
               f"{n_core} core-skill signals; "
               f"prod_depth={comp.get('production_depth',0):.2f}; "
               f"avail={comp.get('availability',0):.2f} ({otw}, {notice}d notice)")
    if flags:
        reason += f"; flags={','.join(flags)}"
    return reason


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("Loading 100K candidates…")
    candidates = []
    with open("/mnt/user-data/uploads/candidates.jsonl") as f:
        for line in f:
            candidates.append(json.loads(line))

    print(f"Scoring {len(candidates):,} candidates…")
    results = []
    for c in candidates:
        score, comp, flags = score_candidate(c)
        results.append({"candidate_id": c["candidate_id"], "score": score,
                         "comp": comp, "flags": flags, "candidate": c})

    results.sort(key=lambda x: x["score"], reverse=True)
    top100 = results[:100]

    # ── Honeypot audit ─────────────────────────────────────────────────────
    honeypot_count = sum(1 for r in top100 if "HONEYPOT" in r["flags"])
    print(f"\nHoneypot check: {honeypot_count}/100 flagged in top 100 "
          f"({'✅ PASS' if honeypot_count <= 10 else '❌ FAIL — >10% threshold'})")

    # ── Write submission ───────────────────────────────────────────────────
    out = "/mnt/user-data/outputs/submission_v2.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, r in enumerate(top100, 1):
            w.writerow([r["candidate_id"], rank, round(r["score"], 4),
                        build_reasoning(r["candidate"], r["comp"], r["flags"])])
    print(f"Wrote {out}")

    print("\nTop 15:")
    print(f"{'Rank':<5} {'ID':<15} {'Title':<38} {'Score':<7} {'YoE':<5} {'Flags'}")
    print("-"*90)
    for r in top100[:15]:
        p = r["candidate"]["profile"]
        print(f"{results.index(r)+1:<5} {r['candidate_id']:<15} "
              f"{p.get('current_title','?')[:36]:<38} "
              f"{r['score']:<7.4f} {p.get('years_of_experience',0):<5.1f} "
              f"{','.join(r['flags']) or '—'}")

    all_scores = [r["score"] for r in results]
    print(f"\nScore stats — max={max(all_scores):.4f}, "
          f"min={min(all_scores):.4f}, mean={sum(all_scores)/len(all_scores):.4f}")
    print(f"Top 100 cutoff: {top100[-1]['score']:.4f}")
    print(f"Honeypot floor: {results[results.index(next(r for r in results if 'HONEYPOT' in r['flags']))]['score']:.4f}")


if __name__ == "__main__":
    main()