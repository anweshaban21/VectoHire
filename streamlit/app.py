"""
Redrob Candidate Ranking — Streamlit App v2
Upload a .docx JD + candidates.jsonl → ranked CSV
Honeypot-aware | Credibility-weighted skills | Tier-5 support | Redis-backed
"""

import streamlit as st
import json, math, csv, io, time, re, sys, os
from datetime import datetime
from docx import Document

# ── Redis store (optional — graceful fallback if Redis is down) ───────────────
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'DB'))
try:
    from redis_db import CandidateStore
    _store = CandidateStore()
    REDIS_OK = _store.ping()
except Exception:
    REDIS_OK = False
    _store   = None

CURRENT_DATE = datetime(2026, 6, 9)

# ─────────────────────────────────────────────────────────────
# JD PARSING
# ─────────────────────────────────────────────────────────────

def extract_jd_text(docx_bytes: bytes) -> str:
    doc = Document(io.BytesIO(docx_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def parse_jd_signals(jd_text: str) -> dict:
    text = jd_text.lower()
    exp_match = re.search(r'(\d+)[–\-—to]+\s*(\d+)\s*year', text)
    exp_min, exp_max = (int(exp_match.group(1)), int(exp_match.group(2))) if exp_match else (5, 9)

    all_locations = ["pune", "noida", "hyderabad", "mumbai", "delhi", "bangalore",
                     "bengaluru", "gurgaon", "gurugram", "chennai", "kolkata",
                     "ahmedabad", "jaipur", "kochi", "indore", "coimbatore"]
    preferred_locations = {c for c in all_locations if c in text} or set(all_locations[:6])

    all_tech = [
        "embeddings", "sentence transformers", "sentence-transformers", "bge", "e5",
        "dense retrieval", "semantic search", "hybrid search", "hybrid retrieval",
        "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
        "elasticsearch", "vector database", "vector search",
        "ranking", "retrieval", "information retrieval", "bm25", "re-ranking",
        "ndcg", "mrr", "map", "a/b test", "learning to rank",
        "llm", "llms", "fine-tuning", "lora", "qlora", "peft", "rag",
        "python", "mlops", "recommendation", "recommender",
    ]
    core_skills = {t for t in all_tech if t in text} or set(all_tech)

    default_firms = {"tcs", "infosys", "wipro", "accenture", "cognizant",
                     "capgemini", "tech mahindra", "hexaware", "mindtree"}
    consulting_firms = {f for f in default_firms if f in text} or default_firms

    return {
        "exp_min": exp_min, "exp_max": exp_max,
        "preferred_locations": preferred_locations,
        "core_skills": core_skills,
        "consulting_firms": consulting_firms,
        "jd_text": jd_text,
    }

# ─────────────────────────────────────────────────────────────
# SCORING ENGINE
# ─────────────────────────────────────────────────────────────

BAD_TITLE_TOKENS = {
    "hr manager", "human resources", "marketing manager", "content writer",
    "graphic designer", "accountant", "sales executive", "business analyst",
    "civil engineer", "mechanical engineer", "teacher", "lawyer", "doctor",
    "recruiter", "talent acquisition", "operations manager", "seo", "social media",
}
IMPLICIT_PROD_SIGNALS = [
    "recommendation system", "recommender", "ranking system", "search system",
    "retrieval system", "relevance", "similarity", "nearest neighbor",
    "embedding", "semantic", "inverted index", "a/b test", "online experiment",
    "feature store", "model serving", "inference", "latency", "deployed to",
    "shipped", "ml pipeline", "ranker", "scorer", "candidate generation",
    "two-tower", "cross-encoder",
]

def _skill_map(c):
    return {s["name"].lower(): s for s in c.get("skills", [])}

def _career_text(c):
    return " ".join(ch.get("description","") + " " + ch.get("title","")
                    for ch in c.get("career_history", [])).lower()

def is_honeypot(c):
    title = c["profile"].get("current_title", "").lower()
    if not any(t in title for t in BAD_TITLE_TOKENS):
        return False
    smap  = _skill_map(c)
    ctext = _career_text(c)
    ai_entries = [smap[sn] for sn in smap if any(k in sn for k in [
        "rag","pinecone","faiss","milvus","embeddings","llm","sentence",
        "vector","semantic","ranking","retrieval",
    ])]
    if ai_entries:
        avg_end = sum(s.get("endorsements",0) for s in ai_entries) / len(ai_entries)
        skills_fake = avg_end <= 4
    else:
        skills_fake = True
    no_prod_ml = not any(s in ctext for s in IMPLICIT_PROD_SIGNALS[:12])
    return skills_fake or no_prod_ml

def _score_core_skills(c, jd):
    smap  = _skill_map(c)
    ctext = _career_text(c)
    explicit = []
    for skill in jd["core_skills"]:
        in_skills = any(skill in sn for sn in smap)
        in_career = skill in ctext
        if in_skills or in_career:
            entry = next((smap[sn] for sn in smap if skill in sn), None)
            cred = 0.0
            if entry:
                ends = entry.get("endorsements", 0)
                prof = entry.get("proficiency", "")
                end_score = min(1.0, math.log1p(ends) / math.log1p(60))
                prof_mult = {"advanced":1.2,"intermediate":1.0,"beginner":0.7}.get(prof, 0.8)
                cred = end_score * prof_mult
            career_bonus = 0.5 if in_career else 0.0
            explicit.append(min(1.0, cred * 0.5 + career_bonus))
    implicit = min(1.0, sum(1 for s in IMPLICIT_PROD_SIGNALS if s in ctext) / 5)
    if not explicit:
        return implicit * 0.5
    coverage = min(1.0, len(explicit) / max(1, len(jd["core_skills"]) * 0.3))
    return min(1.0, 0.7 * (coverage * sum(explicit)/len(explicit)) + 0.3 * implicit)

def _score_production_depth(c):
    ctext = _career_text(c)
    prod = sum(1 for s in ["production","deployed","real users","a/b test","scale",
                            "inference","latency","ndcg","mrr","shipped","evaluation"] if s in ctext)
    pc   = sum(1 for s in ["product","startup","saas","platform","consumer",
                            "marketplace","fintech","healthtech"] if s in ctext)
    months = sum(ch.get("duration_months",0) for ch in c.get("career_history",[])
                 if any(x in ch.get("industry","").lower()
                        for x in ["software","technology","ai","internet","saas","fintech"]))
    return 0.4*min(1.0,prod/8) + 0.3*min(1.0,pc/3) + 0.3*min(1.0,months/48)

def _score_availability(c):
    sig = c["redrob_signals"]
    otw = 1.0 if sig.get("open_to_work_flag") else 0.3
    try:
        days = (CURRENT_DATE - datetime.strptime(sig["last_active_date"],"%Y-%m-%d")).days
        rec  = 1.0 if days<=30 else (0.8 if days<=90 else (0.5 if days<=180 else 0.2))
    except: rec = 0.5
    n  = sig.get("notice_period_days",90)
    ns = 1.0 if n<=30 else (0.75 if n<=60 else (0.5 if n<=90 else 0.3))
    rr = min(1.0, sig.get("recruiter_response_rate",0.5)*1.5)
    return 0.35*otw + 0.35*rec + 0.2*ns + 0.1*rr

def _score_experience(c, jd):
    yoe = c["profile"].get("years_of_experience",0)
    lo, hi = jd["exp_min"], jd["exp_max"]
    if lo<=yoe<=hi:        return 1.0
    if lo-1<=yoe<lo:       return 0.85
    if hi<yoe<=hi+3:       return 0.75
    if lo-2<=yoe<lo-1:     return 0.65
    if yoe>hi+3:           return 0.55
    return 0.3

def _score_location(c, jd):
    sig  = c["redrob_signals"]
    p    = c["profile"]
    loc  = p.get("location","").lower()
    ctry = p.get("country","").lower()
    rel  = sig.get("willing_to_relocate",False)
    if ctry == "india":
        return 1.0 if any(city in loc for city in jd["preferred_locations"]) else (0.8 if rel else 0.7)
    return 0.4 if rel else 0.2

def _score_profile_quality(c):
    sig  = c["redrob_signals"]
    comp = sig.get("profile_completeness_score",50)/100
    gh   = min(1.0, sig.get("github_activity_score",0)/50)
    asmt = sig.get("skill_assessment_scores",{})
    avg  = (sum(asmt.values())/len(asmt)/100) if asmt else 0.5
    end  = min(1.0, sig.get("endorsements_received",0)/100)
    return 0.3*comp + 0.3*gh + 0.25*avg + 0.15*end

def _score_education(c):
    edu = c.get("education",[])
    if not edu: return 0.5
    best = min((e.get("tier","tier_3") for e in edu),
               key=lambda t:{"tier_1":0,"tier_2":1,"tier_3":2}.get(t,2))
    return {"tier_1":1.0,"tier_2":0.75,"tier_3":0.55}.get(best,0.55)

def _score_tenure(c):
    career = c.get("career_history",[])
    if len(career)<=1: return 0.9
    avg = sum(ch.get("duration_months",0) for ch in career)/len(career)
    return 1.0 if avg>=30 else (0.8 if avg>=18 else (0.6 if avg>=12 else 0.4))

def score_candidate(c, jd, weights):
    if is_honeypot(c):
        return 0.05, {}, ["HONEYPOT"]
    career = c.get("career_history",[])
    all_cons = bool(career) and all(
        any(f in ch.get("company","").lower() for f in jd["consulting_firms"])
        for ch in career)
    comp = {
        "core_skills":      _score_core_skills(c, jd),
        "production_depth": _score_production_depth(c),
        "availability":     _score_availability(c),
        "experience":       _score_experience(c, jd),
        "location":         _score_location(c, jd),
        "profile_quality":  _score_profile_quality(c),
        "education":        _score_education(c),
        "tenure_stability": _score_tenure(c),
    }
    raw = sum(weights[k] * comp[k] for k in weights)
    if all_cons: raw *= 0.45
    return min(1.0, max(0.0, raw)), comp, (["all_consulting"] if all_cons else [])

def build_reasoning(c, comp, flags):
    p   = c["profile"]
    sig = c["redrob_signals"]
    snames = {s["name"].lower() for s in c.get("skills",[])}
    ctext  = _career_text(c)
    n_core = sum(1 for k in ["embeddings","ranking","retrieval","vector","llm",
                              "rag","pinecone","milvus","faiss","ndcg"] if k in snames or k in ctext)
    otw    = "open" if sig.get("open_to_work_flag") else "not open"
    notice = sig.get("notice_period_days","?")
    r = (f"{p.get('current_title','N/A')}, {p.get('years_of_experience',0):.1f} yrs; "
         f"{n_core} core-skill signals; "
         f"prod_depth={comp.get('production_depth',0):.2f}; "
         f"avail={comp.get('availability',0):.2f} ({otw}, {notice}d notice)")
    if flags: r += f"; flags={','.join(flags)}"
    return r

# ─────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Redrob Candidate Ranker", page_icon="🎯", layout="wide")

st.markdown("""
<h1 style='margin-bottom:0'>🎯 Redrob Candidate Ranker</h1>
<p style='color:#888;margin-top:4px'>Upload a JD (.docx) + candidate pool (.jsonl) → ranked CSV &nbsp;|&nbsp;
<span style='color:#22c55e'>Honeypot-aware</span> &nbsp;·&nbsp;
<span style='color:#3b82f6'>Credibility-weighted skills</span> &nbsp;·&nbsp;
<span style='color:#f59e0b'>Tier-5 support</span></p>
""", unsafe_allow_html=True)
st.divider()

with st.sidebar:
    st.header("📂 Upload Files")

    # ── Redis status badge ────────────────────────────────────────────────
    if REDIS_OK:
        cached_count = _store.count()
        if cached_count > 0:
            meta = _store.meta()
            st.success(f"🗄️ Redis: **{cached_count:,}** candidates cached\n\n"
                       f"Source: `{meta.get('source','?')}`\n\n"
                       f"Loaded: {meta.get('loaded_at','?')[:16]}")
            if st.button("🗑️ Flush cache", use_container_width=True):
                _store.flush()
                st.rerun()
        else:
            st.info("🗄️ Redis connected — no candidates cached yet")
    else:
        st.warning("⚠️ Redis not reachable — candidates will load from upload each run")

    st.divider()
    jd_file   = st.file_uploader("Job Description (.docx)", type=["docx"])

    # Only show candidate uploader if Redis is empty or unavailable
    need_upload = not REDIS_OK or (REDIS_OK and _store.count() == 0)
    cand_file   = st.file_uploader("Candidate Pool (.jsonl / .jsonl.gz)",
                                    type=["jsonl","json","gz"],
                                    disabled=not need_upload,
                                    help="Already cached in Redis — flush to re-upload" if not need_upload else "")

    st.divider()
    top_n = st.slider("Top N candidates to return", 10, 500, 100, step=10)
    st.divider()
    st.markdown("### ⚙️ Dimension Weights")
    st.caption("Renormalised automatically")
    w = {
        "core_skills":      st.slider("Core Skills",       0, 100, 30),
        "production_depth": st.slider("Production Depth",  0, 100, 22),
        "availability":     st.slider("Availability",      0, 100, 15),
        "experience":       st.slider("Experience",        0, 100, 10),
        "location":         st.slider("Location",          0, 100,  8),
        "profile_quality":  st.slider("Profile Quality",   0, 100,  7),
        "education":        st.slider("Education",         0, 100,  4),
        "tenure_stability": st.slider("Tenure Stability",  0, 100,  4),
    }
    total = sum(w.values()) or 1
    WEIGHTS = {k: v/total for k,v in w.items()}

    candidates_ready = (REDIS_OK and _store.count() > 0) or (cand_file is not None)
    run_btn = st.button("🚀 Run Matching", type="primary", use_container_width=True,
                        disabled=(jd_file is None or not candidates_ready))

col1, col2 = st.columns(2)
with col1:
    if jd_file:
        jd_bytes  = jd_file.read()
        jd_text   = extract_jd_text(jd_bytes)
        jd_signals = parse_jd_signals(jd_text)
        st.success(f"✅ JD: **{jd_file.name}**")
        with st.expander("📄 JD Preview"):
            st.text_area("", jd_text[:3000]+("…" if len(jd_text)>3000 else ""),
                         height=280, disabled=True, label_visibility="collapsed")
        with st.expander("🔍 Parsed Signals"):
            st.json({"exp_range": f"{jd_signals['exp_min']}–{jd_signals['exp_max']} yrs",
                     "preferred_locations": sorted(jd_signals["preferred_locations"]),
                     "core_skills_detected": sorted(jd_signals["core_skills"])})
    else:
        st.info("⬆️ Upload a Job Description (.docx)")

with col2:
    if REDIS_OK and _store.count() > 0:
        st.success(f"✅ Candidates: **{_store.count():,}** records (from Redis cache)")
    elif cand_file:
        raw_bytes = cand_file.read()
        if REDIS_OK:
            prog_ph = st.empty()
            def _cb(n):
                prog_ph.caption(f"Ingesting… {n:,} done")
            n = _store.load_from_uploaded_bytes(raw_bytes, cand_file.name, progress_callback=_cb)
            prog_ph.empty()
            st.success(f"✅ Ingested **{n:,}** candidates into Redis")
        else:
            st.session_state["raw_candidates"] = raw_bytes
            lines = [l for l in raw_bytes.decode("utf-8").splitlines() if l.strip()]
            st.success(f"✅ Candidates: **{len(lines):,}** records (in-memory, Redis unavailable)")
    else:
        st.info("⬆️ Upload candidates (.jsonl or .jsonl.gz)")

if run_btn:
    st.divider()

    # ── Load candidates ───────────────────────────────────────────────────
    load_start = time.time()
    if REDIS_OK and _store.count() > 0:
        with st.spinner(f"Streaming {_store.count():,} candidates from Redis…"):
            candidates = list(_store.get_all())
    else:
        raw_bytes = st.session_state.get("raw_candidates", b"")
        candidates = []
        for line in raw_bytes.decode("utf-8").splitlines():
            if line.strip():
                try: candidates.append(json.loads(line))
                except: pass
    load_time = time.time() - load_start

    prog   = st.progress(0, "Scoring…")
    t0     = time.time()
    results = []
    batch  = max(1, len(candidates)//200)

    for i, c in enumerate(candidates):
        score, comp, flags = score_candidate(c, jd_signals, WEIGHTS)
        results.append({"candidate_id": c["candidate_id"], "score": score,
                         "comp": comp, "flags": flags, "candidate": c})
        if i % batch == 0:
            prog.progress(int((i+1)/len(candidates)*100),
                          f"Scored {i+1:,} / {len(candidates):,}…")

    prog.progress(100, "Done!")
    elapsed = time.time() - t0
    results.sort(key=lambda x: x["score"], reverse=True)
    top = results[:top_n]

    honeypot_count = sum(1 for r in top if "HONEYPOT" in r["flags"])
    hp_status = "✅ PASS" if honeypot_count <= max(1, top_n//10) else "❌ FAIL"

    st.success(f"✅ Loaded in **{load_time:.1f}s** · Scored **{len(candidates):,}** candidates in **{elapsed:.1f}s**")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Top Score",        f"{top[0]['score']:.3f}")
    m2.metric("Cutoff Score",     f"{top[-1]['score']:.3f}")
    m3.metric("Mean (all)",       f"{sum(r['score'] for r in results)/len(results):.3f}")
    m4.metric("Honeypots in top", f"{honeypot_count} {hp_status}")
    m5.metric("Total Pool",       f"{len(candidates):,}")

    import pandas as pd
    rows = []
    for rank, r in enumerate(top, 1):
        p   = r["candidate"]["profile"]
        sig = r["candidate"]["redrob_signals"]
        rows.append({
            "Rank": rank, "ID": r["candidate_id"],
            "Name": p.get("anonymized_name","—"),
            "Title": p.get("current_title","—"),
            "Exp": p.get("years_of_experience",0),
            "Location": p.get("location","—"),
            "Score": round(r["score"],4),
            "Core Skills": round(r["comp"].get("core_skills",0),3),
            "Prod Depth":  round(r["comp"].get("production_depth",0),3),
            "Availability":round(r["comp"].get("availability",0),3),
            "OTW": "✅" if sig.get("open_to_work_flag") else "❌",
            "Notice": sig.get("notice_period_days","?"),
            "Flag": ",".join(r["flags"]) or "—",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True, column_config={
        "Score":        st.column_config.ProgressColumn("Score",       min_value=0, max_value=1),
        "Core Skills":  st.column_config.ProgressColumn("Core Skills", min_value=0, max_value=1),
        "Prod Depth":   st.column_config.ProgressColumn("Prod Depth",  min_value=0, max_value=1),
        "Availability": st.column_config.ProgressColumn("Availability",min_value=0, max_value=1),
    })

    # Score distribution
    st.subheader("📊 Score Distribution")
    score_df = pd.DataFrame({"score": [r["score"] for r in results]})
    score_df["bucket"] = pd.cut(score_df["score"], bins=[i/20 for i in range(21)])
    hist = score_df["bucket"].value_counts().sort_index().reset_index()
    hist.columns = ["Range","Count"]
    hist["Range"] = hist["Range"].astype(str)
    st.bar_chart(hist.set_index("Range")["Count"])

    # CSV download
    out = io.StringIO()
    wtr = csv.writer(out)
    wtr.writerow(["candidate_id","rank","score","reasoning"])
    for rank, r in enumerate(top, 1):
        wtr.writerow([r["candidate_id"], rank, round(r["score"],4),
                      build_reasoning(r["candidate"], r["comp"], r["flags"])])
    st.download_button("⬇️ Download submission.csv", out.getvalue(),
                       "submission.csv", "text/csv", type="primary")

    # Deep-dive
    st.subheader("🔎 Candidate Deep-Dive")
    sel_id = st.selectbox("Select a candidate", [r["candidate_id"] for r in top],
        format_func=lambda cid: next(
            f"{r['candidate_id']} — {r['candidate']['profile'].get('current_title','?')} "
            f"({r['candidate']['profile'].get('years_of_experience',0):.1f} yrs)"
            for r in top if r["candidate_id"] == cid))
    sel = next((r for r in top if r["candidate_id"] == sel_id), None)
    if sel:
        p, sig, cs = sel["candidate"]["profile"], sel["candidate"]["redrob_signals"], sel["comp"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"### {p.get('anonymized_name','—')}")
            st.markdown(f"**{p.get('current_title','—')}** @ {p.get('current_company','—')}")
            st.markdown(f"📍 {p.get('location','—')}, {p.get('country','—')}")
            st.markdown(f"⏱ {p.get('years_of_experience',0):.1f} yrs &nbsp;|&nbsp; "
                        f"📬 {sig.get('notice_period_days','?')}d notice &nbsp;|&nbsp; "
                        f"🔓 {'Open ✅' if sig.get('open_to_work_flag') else 'Closed ❌'}")
            st.markdown(f"📅 Last active: `{sig.get('last_active_date','?')}`")
            st.caption(p.get("summary","—"))
        with c2:
            st.markdown("### Score Breakdown")
            for dim, wgt in WEIGHTS.items():
                val   = cs.get(dim,0)
                color = "#22c55e" if val>=0.7 else ("#f59e0b" if val>=0.4 else "#ef4444")
                st.markdown(f"**{dim.replace('_',' ').title()}** ({wgt*100:.0f}%) "
                            f"<span style='color:{color}'>{int(val*100)}%</span>",
                            unsafe_allow_html=True)
                st.progress(val)
        st.markdown("**Career:**")
        for ch in sel["candidate"].get("career_history",[]):
            with st.expander(f"{ch.get('title','?')} @ {ch.get('company','?')} ({ch.get('duration_months',0)}mo)"):
                st.caption(ch.get("description","—"))
        st.markdown("**Skills:**")
        scols = st.columns(4)
        for i, s in enumerate(sel["candidate"].get("skills",[])):
            dot = {"advanced":"🟢","intermediate":"🟡","beginner":"🔴"}.get(s.get("proficiency",""),"⚪")
            end = s.get("endorsements",0)
            scols[i%4].markdown(f"{dot} {s['name']} _{end}✦_")