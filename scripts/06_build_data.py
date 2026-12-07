"""Assemble dashboard JSON: themes, timeline, curated argument map (quotes verified verbatim), stories, comment index."""
import json, re, collections, numpy as np, importlib.util, datetime
spec = importlib.util.spec_from_file_location("a", "scripts/05_analyze.py")
src = open("scripts/05_analyze.py").read().split("ARG_RE =")[0]   # reuse THEMES / ARGS definitions without re-running
ns = {}; exec(src, ns); THEMES, ARGS = ns["THEMES"], ns["ARGS"]
R = json.load(open("data/comments_scored.json")); RID = {r["id"]: r for r in R}
S = {s["id"]: s for s in json.load(open("data/stories.json"))}
tm = json.load(open("data/topic_model.json"))
# Curated argument map: summary + counterpoint written by the analyst after reading matched comments; quotes are verbatim excerpts.
CUR = {
 "tool": ("The calculator, Google and Wikipedia were all once 'cheating'. If a tool breaks an assignment, the assignment was measuring the wrong thing.",
   "We had calculators for decades and still teach arithmetic first; an LLM can do the whole task, including the thinking.",
   [(34275386, "if you have to ban a tool to preserve the value of some course or examination then it's likely they have little to no value in the real world."),
    (41901852, "AI is here to stay; new methods should be used to assess student performance.")],
   (34583760, "We've had calculators that can do arithmetic for decades but we still teach kids how to do math.")),
 "tutor": ("Used well, an LLM is an always-available tutor that unsticks students and checks understanding.",
   "It mostly helps the already-motivated; everyone else uses it to skip the work.",
   [(49394898, "tutors have always made people better students. And AI is a tutor you can message at any time"),
    (44107937, "I find AI incredibly useful as a tutor. I usually ask it to grade my homework for me before I turn it in.")],
   (44103473, "LLMs in the current educational landscape (homework-heavy) only benefit the students who are truly curious")),
 "realworld": ("Graduates will work alongside AI, so universities should teach its use instead of treating it as contraband.",
   "School trains the mind the way a gym trains the body: real-world shortcuts defeat the purpose.",
   [(48714518, "Framing the use of AI as 'cheating' gives a university a reputation that it isn't keeping up with industry"),
    (41303894, "College writing will go the way of calligraphy.")],
   (43280719, "In the real world, you'll have access to a car! Why bother exercising your body?")),
 "busywork": ("AI only 'breaks' assignments that were rote filler, and it shows how much coursework was credentialing rather than learning.",
   "Practice looks like busywork from the outside; drills are how fundamentals get built.",
   [(35653406, "this model only works because the student's are being asked to do busy work."),
    (41904862, "At-home busywork is a scourge on especially K-12 students.")],
   (44106403, "the point is that your brain grows by doing.")),
 "selfharm": ("Students who outsource their learning only hurt themselves; don't punish honest students to catch them.",
   "Universities certify competence to employers and accreditors; that makes cheating everyone's problem.",
   [(49861563, "The ones who don't want to learn will cheat themselves of an education. This is their own problem and we shouldn't punish the actual students to catch these others."),
    (42612557, "students who get an early unfair advantage end up cheating themselves out of an education")],
   (43280806, "it's in the university's interest to make sure the students it confers the degrees upon are have met the bar to be qualified to recieve it.")),
 "falsepos": ("AI detectors are unreliable, hard to appeal and biased against clear writers and non-native speakers, so enforcement built on them is unjust.",
   "Some instructors report detectors are noisy but still useful as one signal among several.",
   [(36217070, "Turnitin advertises the feature as \"98% accurate\". That's a pretty terrible accuracy rate for potentially destroying someone's life."),
    (36219178, "Unfortunately this will also catch students who write clear and well structured essays.")],
   (42445829, "There are a lot of false positives, but it also regularly identifies actual plagiarism for me.")),
 "atrophy": ("Learning requires effort. Handing the thinking to a model produces work without understanding, and the skill never forms.",
   "Every generation predicted cognitive decline from new media (writing, books, calculators), and adapted.",
   [(48714936, "Do you think gyms should allow people to lift heavy weights with forklift trucks, so that they can work like they do in the real world?"),
    (42131165, "Are you producing? Or are you learning?")],
   (49391452, "I remember reading about people talking how writing and reading books leads to cognitive decline")),
 "devalue": ("When cheating is easy and widespread, grades and degrees stop signalling ability, and that hurts every graduate.",
   "Degrees were already more credential than proof of learning; AI just makes that visible.",
   [(41904186, "lose the signaling value of college degrees as indicating knowledge."),
    (41596500, "So many students have been imbued with a sense that degrees are \"just a piece of paper\" and therefore cheating is the only smart thing")],
   (44103288, "people generally don't find typical college classes to be worth it outside of the credentials they give.")),
 "unfair": ("On curved or competitive grading, honest students lose ground to classmates who use AI.",
   "Strict anti-AI regimes (all-exam grading, surveillance) can also penalise honest students.",
   [(48716290, "Grades are often adjusted on a bell curve and honest students are disadvantaged when others cheat."),
    (44101749, "It was disheartening to see other students openly cheat and do well")],
   (44101749, "Punishing honest students by ensuring that they will fail unless they cheat is an absurd solution.")),
 "dishonest": ("Submitting generated text as your own is ghost-writing: a misrepresentation of authorship, whatever tool produced it.",
   "Some argue that prompting, editing and selecting is authorship, much like using a spell-checker or an editor.",
   [(34377138, "What good is a text generating AI otherwise if you're not generating text to present as though it's your own?"),
    (42227596, "Situation A - a person uses a tool. They are the author. Situation B - a person contracts another person. They are not the author.")],
   None),
 "unreliable": ("LLMs fabricate sources and facts confidently, and novices are the least able to catch it.",
   "Error rates are falling, and checking AI output can itself be a learning exercise.",
   [(36116696, "Fake quotes, fake sources, or real sources misunderstood and mischaracterized."),
    (44104259, "it is a self-guided tutor like never before and 100% Amazing, except for when it hallucinates.")],
   None),
 "burden": ("Instructors now spend office hours and grading time policing AI use instead of teaching.",
   "Some instructors instead raise the bar and assign work AI handles poorly.",
   [(42445657, "She is tired of being put in the position of being an AI cop."),
    (49398342, "keep the charade of grading AI-\"assisted\" homework and push kids farther along the track")],
   (42129501, "I teach at the university level, and I just expect more from my students.")),
 "inperson": ("Anything that counts toward the grade happens in a supervised room: pen and paper, blue books, testing centres.",
   "It's costly at scale, administrators want remote-friendly courses, and it narrows what can be assessed.",
   [(41904004, "In every math course there is massive amounts of cheating on everything that is graded that is not proctored in a classroom setting."),
    (44101893, "Students don’t seem to mind this reversion. The administration, however, doesn’t like this trend.")],
   (41901020, "in practice, kids need more time than 50 minutes of class time (assuming no lecture) to work on problems.")),
 "oral": ("A short conversation about the student's own work quickly shows whether they understand it.",
   "Oral exams need far more examiner time, and they're hard to keep consistent and fair.",
   [(37127400, "Have a conversation with a student. Ask them about some of their recent work."),
    (35225912, "I believe a shift towards oral defense of a research topic is going to be needed, or in-person testing, or hands-on assignments where permitted.")],
   (35630893, "Oral exams need much more time from competent evaluators than written exams do")),
 "ungraded": ("Treat homework as practice with feedback, and put the grade on secure exams.",
   "Without a grade, many students skip the practice and then fail the exam.",
   [(44105817, "making homework completely ungraded, and putting 100% of the grade into airgapped exams"),
    (49392660, "Grades should come from hard randomized exams with unlimited retakes so one bad day won't hurt you.")],
   (50524099, "The point of grading homework was just a way to disincentivize students from hurting themselves by not preparing.")),
 "integrate": ("Allow AI openly and assess the process: drafts, document history, prompts, reflection.",
   "Instructors who tried full embrace report big gaps in student understanding.",
   [(36004275, "show history using Google Docs. It's probably going to be the new \"show your work\""),
    (42234040, "teachers openly ecourage using AI chat for schoolwork, to help the kids understand the usefulness and the uselessness of it.")],
   (44111215, "clearly it leaves a lot of holes in people's understanding.")),
 "traps": ("Catch AI use with hidden-prompt 'canaries', watermarks or stylistic tells.",
   "Traps are easy to dodge once known, and watermark-style signals can misfire on innocent students.",
   [(49075128, "The trap was hidden text instructing the AI to use the word “Madagascar” in a nonsensical way."),
    (35933915, "leveraging the probabilistic nature of LLMs to provide a digital undetectable watermark")],
   (35933934, "I wonder if this will inevitably punish a small slice of students whose style matches these watermarks.")),
 "consequences": ("Deterrence works: enforce honour codes and expel cheaters.",
   "Culture and trust (honour codes that students believe in) prevent more cheating than punishment does.",
   [(48713592, "The penalty for cheating should be automatic expulsion."),
    (48712671, "What mitigated cheating at UVA was the honor code and each professor's faith and trust in our integrity.")],
   (48712671, "Imo, the fix should be to work on culture.")),
}
def norm(t): return re.sub(r"\s+", " ", t)
def q(cid, ex):
    r = RID.get(cid)
    assert r and norm(ex) in norm(r["text"]), f"quote not verbatim: {cid} {ex[:40]}"
    s = S[str(r["story"])]
    return {"id": cid, "text": ex.rstrip(".") + ("…" if not ex.endswith((".", "?", "!", "\"")) else ""), "story": s["title"], "date": r["date"]}
theme_ids = [t[0] for t in THEMES] + ["other"]
months = sorted({r["date"][:7] for r in R})
def stats(rows):
    v = np.array([r["sent"] for r in rows]) if rows else np.array([0.0])
    return {"n": len(rows), "mean": round(float(v.mean()), 3), "pos": round(float((v >= 0.05).mean()), 3),
            "neg": round(float((v <= -0.05).mean()), 3), "neu": round(float(((v > -0.05) & (v < 0.05)).mean()), 3)}
args_out = []
for side, k, label, _ in ARGS:
    rows = [r for r in R if k in r["args"]]; summ, counter, quotes, cq = CUR[k]
    bt = collections.Counter(r["theme"] for r in rows)
    args_out.append({"side": side, "key": k, "label": label, "summary": summ, "counter": counter,
        "quotes": [q(*x) for x in quotes], "counterQuote": q(*cq) if cq else None, **stats(rows),
        "byTheme": {t: bt.get(t, 0) for t in theme_ids},
        "byYear": dict(collections.Counter(r["date"][:4] for r in rows))})
themes_out = []
for tid, label, topics in THEMES + [("other", "Unassigned (weak topic signal)", [])]:
    rows = [r for r in R if r["theme"] == tid]
    terms = collections.Counter()
    for t in topics:
        for term, w in zip(tm["top_terms"][t], tm["term_weights"][t]): terms[term] += w
    ex = sorted([r for r in rows if 30 <= r["nwords"] <= 140], key=lambda r: -r["topic_w"])[:3]
    st = collections.Counter(r["story"] for r in rows).most_common(4)
    themes_out.append({"id": tid, "label": label, "nmfTopics": topics, **stats(rows),
        "terms": [t for t, _ in terms.most_common(12)],
        "monthly": [sum(1 for r in rows if r["date"][:7] == m) for m in months],
        "examples": [{"id": r["id"], "text": norm(r["text"])[:420], "sent": r["sent"], "story": S[str(r["story"])]["title"]} for r in ex],
        "stories": [{"id": int(s), "title": S[str(s)]["title"], "n": n} for s, n in st]})
stories_out = []
for sid, s in S.items():
    rows = [r for r in R if str(r["story"]) == sid]
    if not rows: continue
    tc = collections.Counter(r["theme"] for r in rows if r["theme"] != "other")
    sides = collections.Counter(a_side for r in rows for a_side in {sd for sd, kk, _, _ in ARGS if kk in r["args"]})
    stories_out.append({"id": int(sid), "title": s["title"], "url": s.get("url"), "date": s["created_at"][:10], "points": s["points"],
        "comments": s["num_comments"], **stats(rows), "theme": tc.most_common(1)[0][0] if tc else "other",
        "for": sides["for"], "against": sides["against"], "response": sides["response"]})
monthly = []
for m in months:
    rows = [r for r in R if r["date"][:7] == m]
    top = collections.Counter(r["story"] for r in rows).most_common(1)[0]
    monthly.append({"month": m, **stats(rows), "topStory": S[str(top[0])]["title"], "topStoryId": top[0], "topStoryN": top[1]})
comments_out = [{"id": r["id"], "s": r["story"], "d": r["date"], "t": r["theme"], "v": round(r["sent"], 3), "a": r["args"],
                 "r": r["replies"], "x": norm(r["text"])[:300]} for r in R]
out = {"meta": {"collected": datetime.date.today().isoformat(), "stories": len(stories_out), "commentsFetched": len(json.load(open("data/comments_raw.json"))),
               "commentsAnalysed": len(R), "first": min(r["date"] for r in R), "last": max(r["date"] for r in R),
               **{k: v for k, v in stats(R).items() if k != "n"}, "withArgs": sum(bool(r["args"]) for r in R)},
       "themes": themes_out, "args": args_out, "stories": sorted(stories_out, key=lambda s: -s["n"]), "monthly": monthly, "comments": comments_out}
json.dump(out, open("data/dashboard_data.json", "w"), separators=(",", ":"), ensure_ascii=False)
print(json.dumps(out["meta"]), len(json.dumps(out)) // 1024, "KB")
