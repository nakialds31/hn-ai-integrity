"""Hand-curate on-topic stories, then fetch full comment trees from the Algolia items API."""
import json, re, time, urllib.request, html
EXCLUDE = [  # title fragments judged off-topic for 'AI & academic integrity / learning in education'
 "Can LLMs learn from a single example", "CNET's AI journalist", "AI flagged a gun", "banned books",
 "Learning Persian", "full stack developer", "GPT-4 could pass bar", "AI outperforms law professors",
 "unauthorised plagiarism", "PhD student's perspective on research in NLP", "deletes professor's syllabus",
 "Learning Rust with ChatGPT", "60% of OpenAI model", "Fair Use, Law Professors", "MBA Students vs. ChatGPT",
 "lot of sex and homework", "Doge Put a College Student", "Fake Company with AI Agents",
 "motivate high school math", "Visual Plagiarism", "new programmers learn", "Huawei", "Digital News into Hot",
 "learn AI-assisted development", "16 Year old used AI", "Medical Licensing", "agentic AI",
 "right path to learn AI", "learn while chatting", "fairest pricing", "medical licensing",
 "AI subscription for a new CS", "Writer Used AI to Plagiarize", "Law Professors Prefer", "Im 14",
 "Where to learn what you can do", "How important is learning AI", "Can GPT pass the bar",
 "Parents pay $75k", "Feign ADHD", "administrators used ChatGPT to write email", "deans suspended",
 "Oslo acquires", "lost enthusiasm for programming", "How has AI changed your learning",
 "lost my ability to learn", "AI based Software for Students", "Claude is a crap learning",
 "Can Universities Survive",  # audio, few comments
]
S = json.load(open("data/stories_filtered.json"))
keep = [s for s in S if not any(x.lower() in s["title"].lower() for x in EXCLUDE)]
print(len(keep), "stories kept")
def clean(t):
    t = re.sub(r"<p>", "\n\n", t or ""); t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t).strip()
comments = []
def walk(node, story_id, depth):
    for c in node.get("children", []):
        if c.get("type") == "comment" and c.get("text"):
            comments.append({"id": c["id"], "story_id": story_id, "parent_id": c.get("parent_id"),
                             "author": c.get("author"), "created_at": c.get("created_at"),
                             "depth": depth, "text": clean(c["text"])})
        walk(c, story_id, depth + 1)
for i, s in enumerate(keep):
    for attempt in range(4):
        try:
            d = json.load(urllib.request.urlopen(f"https://hn.algolia.com/api/v1/items/{s['id']}", timeout=60)); break
        except Exception as e:
            print("retry", s["id"], e); time.sleep(2 ** attempt)
    s["text"] = clean(d.get("text"))
    walk(d, s["id"], 0)
    time.sleep(0.15)
json.dump(keep, open("data/stories.json", "w"), indent=1)
json.dump(comments, open("data/comments_raw.json", "w"))
print(len(comments), "comments")
