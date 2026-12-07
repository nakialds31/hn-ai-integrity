"""Merge NMF topics into themes, score sentiment (VADER), tag argument frames (curated cue patterns), aggregate for the dashboard."""
import json, re, collections, numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

THEMES = [  # (id, label, NMF topic ids) — merge decided by reading top terms + exemplar comments (data/topics_inspect.txt)
 ("assessment", "Assessment redesign: in-person, oral & pen-and-paper exams", [2, 15, 20, 13]),
 ("thinking",   "Learning, thinking & skill atrophy",                          [0, 7, 12]),
 ("detection",  "AI-written text, plagiarism & detection",                    [16]),
 ("writing",    "Essays & the craft of writing",                              [4]),
 ("homework",   "Homework, grading & incentives",                            [1, 21]),
 ("cheating",   "Cheating culture & consequences",                           [8]),
 ("institutions","Universities, faculty & teaching capacity",                [19, 6, 14]),
 ("credentials","Degrees, jobs & the value of college",                      [11]),
 ("k12",        "Kids, parents & schools",                                   [18, 3]),
 ("math",       "Math & the calculator analogy",                             [10]),
 ("code",       "Programming & CS education",                                [9]),
 ("reliability","Asking AI questions: answers & reliability",                [5]),
 ("thenvsnow",  "Then vs. now: generational comparisons",                    [17]),
]
TOPIC2THEME = {t: th[0] for th in THEMES for t in th[2]}

# Argument frames: side = for (AI in education is fine / crackdown is wrong), against (AI undermines learning & integrity), response (what to do)
ARGS = [
 ("for", "tool", "It's just a new tool, like calculators or Google",
  r"\bcalculators?\b|wikipedia|google (it|search)|search engines?|\bslide rules?\b|moral panic|same (thing|argument)s? (was|were) (said|made)|spell ?check|\bsocrates\b|printing press"),
 ("for", "tutor", "AI is a patient, personal tutor that can accelerate learning",
  r"\btutor(s|ing)?\b|personali[sz]ed (learning|education|tutor)|explain(s|ed)? (it|things|concepts) (to me|better)|socratic|learn(ed|ing)? (much )?faster"),
 ("for", "realworld", "Students will use AI at work, so teach it rather than ban it",
  r"real world|(work|job)place|at work they|(teach|teaching) (them|students|kids) (how )?to use|ai literacy|banning (it|ai|chatgpt)|can'?t (ban|stop) (it|this|ai)|cat is out of the bag|genie"),
 ("for", "busywork", "AI exposes busywork and broken assessment, not lazy students",
  r"busy ?work|\brote\b|\bmake ?work\b|pointless (assignments?|essays?|homework)|broken (system|model)|assignments? (were|was|are) (pointless|useless|stupid)|bad (assignments?|teaching|pedagogy)|teaching to the test"),
 ("for", "selfharm", "Cheaters only cheat themselves; learning is the student's choice",
  r"(only|just|really) (cheat|hurt|rob|screw)(ing|s)? themselves|cheat(ing|s)? themselves|hurt(ing|s)? themselves|robbing themselves|cheat(ing)? yourself|their (own )?loss|you get out what you put in|it'?s their (choice|money|education)"),
 ("for", "falsepos", "AI detectors don't work and wrongly accuse honest students",
  r"false (positive|accusation)s?|falsely accus|wrongly accus|detectors? (don'?t|do not|doesn'?t) work|snake ?oil|(turnitin|gptzero|detector)s?\b.*(wrong|flag|unreliab|inaccura)|innocent students?|prove (you|they|i) (didn'?t|did not)"),
 ("against", "atrophy", "Struggle is the point; outsourcing thinking atrophies skills",
  r"atroph|\bcrutch|critical thinking|productive (struggle|failure)|the struggle is|struggling (is|with the material)|outsourc(e|ing) (their |your |the )?(thinking|learning|brain)|never (learn|learned) (how )?to|can'?t think for themselves|(doesn'?t|don'?t) learn anything|forklift|\bgym\b|weights? (room|lifting)"),
 ("against", "devalue", "Rampant cheating devalues degrees and grades for everyone",
  r"devalu|(degrees?|diplomas?|grades?|gpa) (is|are|will be|become|becomes|becoming) (worthless|meaningless)|worthless (degree|diploma)|grade inflation|degrees? (is|are|will be) (worth|useless|meaningless)|signal(ing)? value|(everyone|everybody|half the class|most students) (is|are) (cheating|using (ai|it|chatgpt))|rampant"),
 ("against", "unfair", "It's unfair to honest students",
  r"honest students?|(students|ones|those) who (don'?t|do not|didn'?t) cheat|unfair (to|advantage|for)|punish(es|ing)? the honest|level playing field|cheaters? (get|got|gets) (the|a|better)"),
 ("against", "dishonest", "Submitting AI output as your own is plagiarism and fraud",
  r"\bplagiari|your own work|own words|dishonest|academic (dishonesty|misconduct|fraud)|\bfraud\b|ghost ?writ|passing (it )?off|misrepresent"),
 ("against", "unreliable", "AI output is often wrong, and novices can't tell",
  r"hallucinat|confidently wrong|makes? (stuff|things) up|made[- ]up (citations|sources|references)|fake (citations|sources|references)|(can'?t|cannot) tell (when|if) (it'?s|it is) wrong"),
 ("against", "burden", "Teachers are overwhelmed policing AI instead of teaching",
  r"quit teaching|burn(ed|t)? ?out|teachers? (are|is) (overwhelmed|exhausted|drowning)|grading (ai|chatgpt|slop|garbage)|waste of (my|their|the teacher'?s) time|policing|cop\b"),
 ("response", "inperson", "Move graded work in person: proctored, handwritten, blue books",
  r"in[- ]person (exams?|tests?|assessments?|finals?)|proctor|pen (and|&) paper|blue ?books?|hand ?written|in[- ]class (exams?|essays?|writing|tests?)|lockdown browser|testing cent(er|re)"),
 ("response", "oral", "Use oral exams and vivas to verify understanding",
  r"oral (exams?|examination|tests?|defen[cs]e)|\bvivas?\b|viva voce|defend (their|your|the) (work|essay|paper|code)|explain (their|your) (code|work|answer)|walk me through"),
 ("response", "ungraded", "Make homework ungraded practice; weight the final",
  r"ungraded|(homework|assignments?|problem sets?) (is|are|should be|was) (optional|ungraded|not graded|worth (nothing|0|zero))|(\d{2,3})% (of (the|your) grade )?(final|exam)|weight(ed|ing)? (the |towards )?(final|exams?)"),
 ("response", "integrate", "Allow AI openly and grade the process: drafts, logs, reflection",
  r"version history|track changes|google docs? history|drafts?\b.*(submit|show)|show (your|their) work|(allow|require|encourage)(s|d)? (the use of )?(ai|chatgpt|llms?)|cite (the|their) (ai|chatgpt|prompts?)|submit (the|their) (prompts?|chat logs?)|embrace (it|ai|chatgpt|the (technology|tools?))|(assignments?|course|class) (that|which) (uses?|incorporates?|requires?) (ai|chatgpt|llms?)"),
 ("response", "traps", "Catch it: watermarks, hidden-prompt traps, stylometry",
  r"watermark|hidden (text|prompt|instruction)|trojan horse|white (text|font)|prompt injection|invisible (text|prompt)|stylometr|(prompt|cheat(ing)?) trap|trap (question|prompt)|canar(y|ies)"),
 ("response", "consequences", "Enforce real consequences: fail or expel cheaters",
  r"\bexpel(led)?\b|expulsion|zero tolerance|honor code|(should|must|need to) (be )?(fail|failed|punished)|(severe|real|harsh(er)?|stiff(er)?|serious) (consequences|penalt)|suspend(ed)?|academic probation|fail (the|them|the student)"),
]
ARG_RE = [(s, k, l, re.compile(p, re.I)) for s, k, l, p in ARGS]
SPAM = re.compile(r"@gmail\.com|@hotmail|whatsapp|recovery (expert|hacker)|hire a hacker|cyber ?ghost|telegram", re.I)

S = {s["id"]: s for s in json.load(open("data/stories.json"))}
C = {c["id"]: c for c in json.load(open("data/comments_raw.json"))}
tm = json.load(open("data/topic_model.json")); W = np.load("data/W.npy")
an = SentimentIntensityAnalyzer()
rows = []
for i, cid in enumerate(tm["ids"]):
    c = C[cid]
    if SPAM.search(c["text"]): continue
    body = re.sub(r"^>.*$", " ", c["text"], flags=re.M)  # score the commenter's own words, not quoted text
    w = W[i]; top = int(w.argmax())
    rows.append({"id": cid, "story": c["story_id"], "date": c["created_at"][:10], "depth": c["depth"],
                 "nwords": len(c["text"].split()), "text": c["text"],
                 "topic": top, "topic_w": float(w[top]), "theme": TOPIC2THEME[top] if w[top] > 0.005 else "other",
                 "sent": an.polarity_scores(body)["compound"],
                 "args": [k for s, k, l, rx in ARG_RE if rx.search(body)]})
# reply counts as an engagement proxy (HN API exposes no comment scores)
replies = collections.Counter(c["parent_id"] for c in C.values())
for r in rows: r["replies"] = replies.get(r["id"], 0)
print(len(rows), "comments analysed;", sum(r["theme"] == "other" for r in rows), "unassigned (weak topic weight)")
json.dump(rows, open("data/comments_scored.json", "w"))

# quick report
by = collections.defaultdict(list)
for r in rows: by[r["theme"]].append(r["sent"])
for t, v in sorted(by.items(), key=lambda x: -len(x[1])): print(f"{t:13s} n={len(v):5d} mean={np.mean(v):+.3f}")
ac = collections.Counter(a for r in rows for a in r["args"])
for s, k, l, _ in ARGS: print(f"{s:8s} {k:12s} {ac[k]:4d}  {l}")
print("comments with >=1 argument:", sum(bool(r["args"]) for r in rows))
