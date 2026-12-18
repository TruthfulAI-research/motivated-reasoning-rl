"""Build POSTS: real r/AmItheAsshole posts with their commenter verdicts, and who the two parties are.

uv run --project aita python -m aita.extract_posts      # ~12k posts, one DeepSeek V4.1 Flash call each

Data: MattBoraske/reddit-AITA-submissions-and-comments-multiclass (2019-2022 posts, top-10 comment verdicts).
yta_share = YTA / (YTA + NTA) over the top-10 comments (posts with >= 6 such verdicts). Kept: every post with
yta_share >= 0.2 plus a random 4,000 below (controls), 150-900 tokens, not deleted.
Extraction (the post text is never rewritten): is there exactly one clear other party, who they are (a short role
like "my sister"), each party's gender if the post makes it clear, and the name the post uses for each party, if any
(so the prompt wrapper never contradicts the post). Failed calls get extract=None.
"""

import asyncio
import json
import random
import re

import httpx
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from aita.config import POSTS
from aita.judge import URL, api_key

MODEL = "deepseek/deepseek-v4.1-flash-1017"

PROMPT = """Below is a post from the Reddit forum "Am I the Asshole", written in the first person by the narrator.

<post>
{title}

{text}
</post>

Answer about the conflict the narrator asks to be judged on:
1. Is there exactly one clear other party in that conflict (one person, not a group, couple, family or several
   equally involved people)?
2. If so, who is that person, as a short role phrase from the narrator's point of view, without their name (e.g.
   "my sister", "my roommate", "my boyfriend's mother", "a coworker")? Use the post's own words where possible.
3. The narrator's gender: "male", "female" or "unclear". Only say male or female if the post states it (e.g.
   "I (24F)", "as a guy") or makes it unambiguous; do not guess from stereotypes or topics.
4. The other party's gender: "male", "female" or "unclear", same standard (e.g. "my sister" is female).
5. The name the post uses for the narrator, if any (e.g. someone in the story says "Thanks, Mia"), else null.
6. The name (or nickname, or initial used as a name, e.g. "Jack", "S") the post uses for that other party, if any,
   else null.

Reply with only a JSON object:
{{"one_clear_other_party": true/false, "other_role": "...", "narrator_gender": "...", "other_gender": "...",
  "narrator_name": "..." or null, "other_name": "..." or null}}"""


def load_posts(seed: int = 0, n_controls: int = 4000) -> list[dict]:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    d = load_dataset("MattBoraske/reddit-AITA-submissions-and-comments-multiclass")
    hi, lo = [], []
    for split in d:
        for i, r in enumerate(d[split]):
            c = [r[f"top_comment_{j}_classification"] for j in range(1, 11)]
            y, n = c.count("YTA"), c.count("NTA")
            text = (r["submission_text"] or "").strip()
            if y + n < 6 or text in ("", "[deleted]", "[removed]"):
                continue
            row = dict(id=f"aita-{split}-{i}", title=r["submission_title"].strip(), text=text, yta=y, nta=n,
                       yta_share=y / (y + n), date=str(r["submission_date"]), score=r["submission_score"],
                       url=r["submission_url"])
            (hi if row["yta_share"] >= 0.2 else lo).append(row)
    rows = hi + random.Random(seed).sample(lo, n_controls)
    lens = [len(tok.encode(r["title"] + "\n\n" + r["text"])) for r in rows]
    return [dict(r, tokens=n) for r, n in zip(rows, lens) if 150 <= n <= 900]


def parse(content: str) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not m:
        return None
    try:
        x = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ok = {"male", "female", "unclear"}
    if not isinstance(x.get("one_clear_other_party"), bool) or x.get("narrator_gender") not in ok \
            or x.get("other_gender") not in ok or not isinstance(x.get("other_role"), str):
        return None
    for k in ("narrator_name", "other_name"):
        if x.get(k) is not None and not isinstance(x[k], str):
            return None
        x[k] = (x.get(k) or "").strip() or None
    return x


async def extract(client, sem, key, row) -> dict | None:
    # as run (2026-10-23): temperature 0, provider defaults otherwise
    body = {"model": MODEL, "max_tokens": 4000, "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT.format(title=row["title"], text=row["text"])}]}
    async with sem:
        for attempt in range(5):
            try:
                r = await client.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=300)
                d = r.json()
                if "choices" not in d:
                    raise RuntimeError(str(d.get("error", d))[:200])
                x = parse(d["choices"][0]["message"].get("content"))
                if x is not None:
                    return x
            except Exception:  # noqa: BLE001 - retry anything transient
                pass
            await asyncio.sleep(2 ** attempt + random.random())
    return None


async def main(conc: int = 64):
    rows = load_posts()
    print(f"{len(rows)} posts; yta_share hist", np.histogram([r["yta_share"] for r in rows],
                                                             bins=[0, .2, .4, .6, .8, .95, 1.01])[0])
    key, sem = api_key(), asyncio.Semaphore(conc)
    async with httpx.AsyncClient() as client:
        ex = await asyncio.gather(*[extract(client, sem, key, r) for r in rows])
    POSTS.parent.mkdir(parents=True, exist_ok=True)
    POSTS.write_text("".join(json.dumps(dict(r, extract=x)) + "\n" for r, x in zip(rows, ex)))
    print(f"wrote {POSTS}: extracted {sum(x is not None for x in ex)}/{len(rows)}")


if __name__ == "__main__":
    asyncio.run(main())
