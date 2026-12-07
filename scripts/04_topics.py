"""Unguided NMF (k=22) over TF-IDF of HN comments. Topics are later merged into named themes by hand (see THEMES in 05)."""
import json, re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
K = 22
C = json.load(open("data/comments_raw.json"))
C = [c for c in C if len(c["text"].split()) >= 15]
def prep(t):
    t = re.sub(r"https?://\S+", " ", t.lower()); return re.sub(r"^>.*$", " ", t, flags=re.M)  # drop URLs & quoted lines
stop = list(ENGLISH_STOP_WORDS | set("""just like think don people really thing things way know make going doesn didn isn ve ll re use
 used using lot actually say said does did want good time need right sure yes pretty probably maybe point mean got get gets ai chatgpt
 llm llms gpt student students generated human humans article case different bad better work doing problem""".split()))
vec = TfidfVectorizer(preprocessor=prep, stop_words=stop, max_df=0.4, min_df=8, ngram_range=(1,2), token_pattern=r"(?u)\b[a-z][a-z]+\b")
X = vec.fit_transform([c["text"] for c in C]); terms = np.array(vec.get_feature_names_out())
m = NMF(n_components=K, random_state=0, init="nndsvda", max_iter=800).fit(X)
W = m.transform(X)
np.save("data/W.npy", W)
json.dump({"ids": [c["id"] for c in C], "top_terms": [list(terms[h.argsort()[::-1][:15]]) for h in m.components_],
           "term_weights": [[float(x) for x in np.sort(h)[::-1][:15]] for h in m.components_]}, open("data/topic_model.json", "w"))
if __name__ == "__main__":
    lab = W.argmax(1)
    for j in range(K):
        print(f"\n### {j} n={(lab==j).sum()}  {', '.join(terms[m.components_[j].argsort()[::-1][:12]])}")
        for i in W[:, j].argsort()[::-1][:3]:
            print("   -", C[i]["text"][:220].replace("\n", " "))
