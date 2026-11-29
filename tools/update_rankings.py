"""Save a snapshot of public model rankings to site/data/rankings.json.

The Live rankings figure in Section 1.7 (widget c1ranks in site/js/widgets-ch01c.js) fetches these
same sources live in the visitor's browser every time it is shown. This snapshot is only the fallback
for when a source is slow or unreachable, so the figure always shows something. Refresh it now and then:

    python3 tools/update_rankings.py

Sources (both send CORS headers, so browsers can read them directly):
  - Arena leaderboard dataset, Hugging Face (lmarena-ai/leaderboard-dataset, CC BY 4.0),
    read through the Hugging Face dataset viewer API.
  - SWE-bench leaderboards (github.com/SWE-bench/swe-bench.github.io, data/leaderboards.json).
"""
import json, os, sys, urllib.parse, urllib.request, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site", "data", "rankings.json")
ARENA = ["text_style_control", "webdev", "text_to_image", "search"]
TOP = 10


def get_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "course-site-rankings/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def arena(config):
    q = urllib.parse.urlencode({
        "dataset": "lmarena-ai/leaderboard-dataset", "config": config, "split": "latest",
        "where": "\"category\"='overall'", "orderby": "\"rank\"", "offset": 0, "length": TOP,
    })
    d = get_json("https://datasets-server.huggingface.co/filter?" + q)
    rows = [r["row"] for r in d["rows"]]
    return {
        "published": rows[0]["leaderboard_publish_date"] if rows else None,
        "rows": [{"rank": r["rank"], "model": r["model_name"], "org": r["organization"],
                  "score": round(r["rating"], 1), "lo": round(r["rating_lower"], 1),
                  "hi": round(r["rating_upper"], 1), "votes": int(r["vote_count"] or 0)} for r in rows],
    }


def swebench():
    d = get_json("https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/master/data/leaderboards.json")
    v = next(l for l in d["leaderboards"] if l["name"].lower().startswith("verified"))["results"]
    v = sorted((r for r in v if r.get("resolved") is not None), key=lambda r: -r["resolved"])[:TOP]
    return {
        "published": max(r.get("date") or "" for r in v) or None,
        "rows": [{"rank": i + 1, "model": r.get("name"), "org": r.get("model_org") or r.get("agent_org") or "",
                  "score": round(r["resolved"], 1), "checked": bool(r.get("checked")), "date": r.get("date")}
                 for i, r in enumerate(v)],
    }


def tries(fn, *a, n=3):
    for k in range(n):
        try:
            return fn(*a)
        except Exception as e:  # the Hugging Face viewer API sometimes times out; try again
            last = e
    raise last


def main():
    old = {}
    if os.path.exists(OUT):
        try:
            old = json.load(open(OUT)).get("boards", {})
        except Exception:
            old = {}
    out = {"saved": datetime.date.today().isoformat(), "boards": {}}
    jobs = [("arena-" + c, arena, c) for c in ARENA] + [("swebench-verified", swebench, None)]
    for key, fn, arg in jobs:
        try:
            out["boards"][key] = tries(fn, *([arg] if arg else []))
            print(key, "ok")
        except Exception as e:  # keep the previous copy of this board rather than losing it
            if key in old:
                out["boards"][key] = old[key]
            print(key, "FAILED:", e, "(kept the previous copy)" if key in old else "", file=sys.stderr)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT), "with", len(out["boards"]), "boards")


if __name__ == "__main__":
    main()
