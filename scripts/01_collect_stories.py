"""Collect HN stories on AI + academic integrity via the Algolia HN Search API."""
import json, time, urllib.request, urllib.parse
QUERIES = [
 "chatgpt cheating", "ai cheating students", "ai cheating college", "ai cheating university",
 "chatgpt essay", "chatgpt students", "chatgpt homework", "ai homework", "ai plagiarism",
 "chatgpt plagiarism", "ai detector", "gptzero", "turnitin ai", "ai detection students",
 "academic integrity ai", "ai academic integrity", "chatgpt professor", "ai professors",
 "chatgpt university", "llm students", "ai education cheating", "students using ai",
 "chatgpt exam", "ai exams", "college essay ai", "ai written essays", "chatgpt banned schools",
 "ai teachers grading", "blue book exams", "oral exams ai", "ai higher education",
 "chatgpt college", "ai writing detection", "falsely accused ai", "ai generated assignments",
 "chatgpt learning", "students ai learning", "ai killing college essay", "cheating chatgpt",
]
BASE = "https://hn.algolia.com/api/v1/search?"
stories = {}
for q in QUERIES:
    for page in range(3):
        url = BASE + urllib.parse.urlencode({"query": q, "tags": "story", "hitsPerPage": 100,
              "page": page, "numericFilters": "created_at_i>1669852800,num_comments>=5"})  # since Dec 2022
        d = json.load(urllib.request.urlopen(url, timeout=30))
        for h in d["hits"]:
            s = stories.setdefault(h["objectID"], {"id": h["objectID"], "title": h["title"], "url": h.get("url"),
                 "points": h.get("points") or 0, "num_comments": h.get("num_comments") or 0,
                 "created_at": h["created_at"], "queries": []})
            s["queries"].append(q)
        if page + 1 >= d["nbPages"]: break
        time.sleep(0.2)
print(len(stories), "candidate stories")
json.dump(list(stories.values()), open("/home/user/hn-ai-integrity/data/stories_raw.json", "w"), indent=1)
