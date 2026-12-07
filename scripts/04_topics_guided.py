"""Guided (seeded) NMF topic model over HN comments. Seeds only initialise topics; NMF then fits them to the data."""
import json, re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
SEEDS = {
 "detectors": "detector detectors detect detecting detection false positive positives accused falsely turnitin flagged",
 "assessment": "exam exams oral proctored person pen paper handwritten blue book written final in-class",
 "homework": "homework graded grading practice assignments weight final grade problem sets",
 "thinking": "thinking think brain effort struggle skills atrophy critical cognitive outsourcing",
 "calculator": "calculator calculators arithmetic math calculus tools wolfram",
 "credentials": "degree degrees credential employers job jobs signal worth money tuition hire",
 "cheating": "cheating cheat cheaters caught rampant incentives pressure gpa honor",
 "writing": "essay essays writing write prose style voice english clear",
 "code": "code programming coding cs programmer software leetcode compiler",
 "tutor": "tutor tutoring explain explanation personalized patient socratic concepts teacher",
 "k12": "kids parents children child high school middle elementary",
 "institutions": "university universities professors faculty administration administrators teaching research tenure lecturers",
 "reliability": "wrong hallucinate hallucinations errors confident correct facts mistakes accurate",
}
C = json.load(open("data/comments_raw.json"))
C = [c for c in C if len(c["text"].split()) >= 15]
def prep(t):
    t = re.sub(r"https?://\S+", " ", t.lower()); return re.sub(r"^>.*$", " ", t, flags=re.M)
stop = list(ENGLISH_STOP_WORDS | set("""just like think don people really thing things way know make going doesn didn isn ve ll re use
 used using lot actually say said does did want good time need right sure yes pretty probably maybe point mean got get gets ai chatgpt
 llm llms gpt student students generated human humans article case different bad better work doing problem""".split()) - {"think"})
vec = TfidfVectorizer(preprocessor=prep, stop_words=stop, max_df=0.4, min_df=5, ngram_range=(1,2), token_pattern=r"(?u)\b[a-z][a-z]+\b")
X = vec.fit_transform([c["text"] for c in C]); terms = list(vec.get_feature_names_out()); idx = {t:i for i,t in enumerate(terms)}
rng = np.random.default_rng(0); k = len(SEEDS)
H0 = rng.uniform(0, 0.01, (k, len(terms)))
for j, words in enumerate(SEEDS.values()):
    for w in words.split():
        if w in idx: H0[j, idx[w]] = 3.0
W0 = np.maximum(X @ H0.T, 1e-6)
m = NMF(n_components=k, init="custom", max_iter=800, random_state=0)
W = m.fit_transform(X, W=np.asarray(W0, dtype=float), H=H0); H = m.components_
lab = W.argmax(1); strength = W.max(1)
for j, name in enumerate(SEEDS):
    print(f"{name:13s} n={(lab==j).sum():4d}", ", ".join(np.array(terms)[H[j].argsort()[::-1][:12]]))
np.save("data/W.npy", W); json.dump({"ids":[c["id"] for c in C], "topics":list(SEEDS),
  "top_terms":[[terms[i] for i in H[j].argsort()[::-1][:15]] for j in range(k)]}, open("data/topic_model.json","w"))
