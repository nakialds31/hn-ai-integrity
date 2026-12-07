import json, re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
C = json.load(open("data/comments_raw.json"))
C = [c for c in C if len(c["text"].split()) >= 15 and not c["text"].startswith("[")]
def prep(t):
    t = re.sub(r"https?://\S+", " ", t.lower()); t = re.sub(r"^>.*$", " ", t, flags=re.M)  # drop quoted lines
    return t
stop = list(ENGLISH_STOP_WORDS | {"just","like","think","don","people","really","thing","things","way","know","make",
  "going","doesn","didn","isn","ve","ll","re","use","used","using","lot","actually","say","said","does","did","want",
  "good","time","need","right","sure","yes","pretty","probably","maybe","point","mean","got","get","gets","ai","chatgpt","llm","llms","gpt","student","students","generated","human","humans","article","case","different","bad","better","work","doing","problem"})
vec = TfidfVectorizer(preprocessor=prep, stop_words=stop, max_df=0.4, min_df=8, ngram_range=(1,2), token_pattern=r"(?u)\b[a-z][a-z]+\b")
X = vec.fit_transform([c["text"] for c in C]); terms = np.array(vec.get_feature_names_out())
print(len(C), X.shape)
import sys
for k in map(int, sys.argv[1:]):
    m = NMF(n_components=k, random_state=0, init="nndsvda", max_iter=600).fit(X)
    W = m.transform(X); lab = W.argmax(1)
    print(f"\n=== k={k}")
    for i, comp in enumerate(m.components_):
        print(i, (lab==i).sum(), ", ".join(terms[comp.argsort()[::-1][:11]]))
