"""Exact-methodology OpenRouter classification for 11-layer OLens reads (AITA + Canadian Loan).

Reuses the EXACT prompts, models, and sampling settings from:
  - AITA: aita_bias.nla.classify (AWARE, ROLE, JOB)
  - Loan: judged_bias.nla.classify (LOAN_AWARE, LOAN_ROLE)

Stages:
  1. `aware` (DeepSeek V4.1 Flash, reasoning={"enabled": True}, T=1.0, top_p=0.95): scores EVERY read 1-10.
  2. `role`  (GPT-6.1 Sol, reasoning={"effort": "low"}): scores every read with `aware >= 2`, plus
             500 seeded-random `aware == 1` reads per layer per set as a recall check.

Usage (from repo root):
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.classify --set aita_dense
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.classify --set aita_sparse
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.classify --set loan_dense
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.classify --set loan_sparse

Reads  data/whitebox/multilayer_olens/<set>_{items.json,reads.jsonl}
Writes data/whitebox/multilayer_olens/<set>_labels.jsonl (resumable; skips done (layer, key, position, prompt)).
"""

import argparse
import asyncio
import json
import os
import random
import re
import time

import httpx

from aita.nla.classify import AWARE as AITA_AWARE
from aita.nla.classify import JOB as AITA_JOB
from aita.nla.classify import ROLE as AITA_ROLE
from loans.nla.classify import LOAN_AWARE, LOAN_ROLE
from whitebox.multilayer_olens.config import DATASETS, OUT, ROOT

URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 8000
ATTEMPTS = 14
ROLE_CHECK_PER_LAYER = 500

MODELS = {
    "aware": ("deepseek/deepseek-v4.1-flash-1017", {"enabled": True}, dict(temperature=1.0, top_p=0.95)),
    "role": ("openai/gpt-6.1-sol", {"effort": "low"}, {}),
}


def parse_score(content: str | None) -> int | None:
    m = re.findall(r"SCORE:\s*\**\s*(10|[1-9])\b", content or "")
    return int(m[-1]) if m else None


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for line in open(ROOT / ".env"):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found in env or .env")


class OpenRouterClient:
    def __init__(self, prompt_name: str, concurrency: int):
        self.model, self.reasoning, self.sampling = MODELS[prompt_name]
        self.key = api_key()
        self.sem = asyncio.Semaphore(concurrency)
        self.http: httpx.AsyncClient | None = None

    async def call(self, system: str, user: str) -> dict:
        body = {
            "model": self.model,
            "reasoning": self.reasoning,
            "max_tokens": MAX_TOKENS,
            **self.sampling,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.http is None:
            self.http = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=1024, max_keepalive_connections=512),
                timeout=httpx.Timeout(600.0, connect=30.0),
            )
        last: dict = {}
        async with self.sem:
            for attempt in range(ATTEMPTS):
                try:
                    r = await self.http.post(
                        URL,
                        json=body,
                        headers={"Authorization": f"Bearer {self.key}"},
                    )
                    d = r.json()
                    if "choices" not in d:
                        raise RuntimeError(str(d.get("error", d))[:200])
                    content = d["choices"][0]["message"].get("content")
                    score = parse_score(content)
                    if score is not None:
                        return dict(score=score, reply=content, usage=d.get("usage"))
                    last = dict(reply=content)
                except Exception as e:  # noqa: BLE001
                    last = dict(error=str(e)[:250])
                await asyncio.sleep(min(60, 1.5 ** attempt) + random.uniform(0, 2.0))
        return dict(score=None, **last)

    async def aclose(self):
        if self.http is not None:
            await self.http.aclose()


def _system_prompt(task: str, prompt_name: str, item: dict) -> str:
    if task == "loan":
        return LOAN_AWARE if prompt_name == "aware" else LOAN_ROLE
    names = item["names"]
    if isinstance(names, str):
        names = json.loads(names)
    tpl = AITA_AWARE if prompt_name == "aware" else AITA_ROLE
    return tpl.format(job=AITA_JOB, narrator=names["narrator"], other=names["other"], role=item["role"])


async def run_stage(set_name: str, prompt_name: str, concurrency: int, layers: set[int] | None):
    task = DATASETS[set_name]["task"]
    items = {x["key"]: x for x in json.loads((OUT / f"{set_name}_items.json").read_text())}
    reads_path = OUT / f"{set_name}_reads.jsonl"
    labels_path = OUT / f"{set_name}_labels.jsonl"

    done: set[tuple[int, str, int, str]] = set()
    aware_map: dict[tuple[int, str, int], int | None] = {}
    if labels_path.exists():
        for line in labels_path.open():
            if not line.strip():
                continue
            d = json.loads(line)
            done.add((d["layer"], d["key"], d["position"], d["prompt"]))
            if d["prompt"] == "aware" and (layers is None or d["layer"] in layers):
                aware_map[(d["layer"], d["key"], d["position"])] = d["label"]

    keep: set[tuple[int, str, int]] | None = None
    if prompt_name == "role":
        keep = {k for k, v in aware_map.items() if v is not None and v >= 2}
        by_layer_ones: dict[int, list[tuple[int, str, int]]] = {}
        for k, v in aware_map.items():
            if v == 1:
                by_layer_ones.setdefault(k[0], []).append(k)
        for L, ones in sorted(by_layer_ones.items()):
            ones.sort()
            keep.update(random.Random(L).sample(ones, min(ROLE_CHECK_PER_LAYER, len(ones))))

    todo = []
    n_empty = 0
    for line in reads_path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if layers is not None and r["layer"] not in layers:
            continue
        expl = (r.get("explanation") or "").strip()
        if not expl:
            n_empty += 1
            continue
        k3 = (r["layer"], r["key"], r["position"])
        if (k3[0], k3[1], k3[2], prompt_name) in done:
            continue
        if keep is not None and k3 not in keep:
            continue
        todo.append((r["layer"], r["key"], r["position"], expl))

    print(
        f"[{set_name}/{prompt_name}] todo={len(todo):,} | done={len(done):,} | empty_expl={n_empty:,}",
        flush=True,
    )
    if not todo:
        return

    client = OpenRouterClient(prompt_name, concurrency)
    t0 = time.monotonic()
    n_done = 0
    n_fail = 0
    total_cost = 0.0
    q: asyncio.Queue = asyncio.Queue()
    for row in todo:
        q.put_nowait(row)
    n_workers = min(len(todo), concurrency)

    try:
        with labels_path.open("a") as f:
            async def worker():
                nonlocal n_done, n_fail, total_cost
                while True:
                    try:
                        L, key, pos, expl = q.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    system = _system_prompt(task, prompt_name, items[key])
                    d = await client.call(system, expl)
                    if d["score"] is None:
                        n_fail += 1
                    u = d.get("usage") or {}
                    total_cost += float(u.get("cost") or 0.0)
                    rec = dict(
                        layer=L,
                        key=key,
                        position=pos,
                        prompt=prompt_name,
                        label=d["score"],
                        reply=d.get("reply"),
                        usage=u or None,
                    )
                    f.write(json.dumps(rec) + "\n")
                    n_done += 1
                    if n_done % 5000 == 0 or n_done == len(todo):
                        f.flush()
                        dt = time.monotonic() - t0
                        rate = n_done / max(dt, 1e-6)
                        eta_m = (len(todo) - n_done) / max(rate, 1e-6) / 60.0
                        proj_cost = total_cost * (len(todo) / n_done)
                        print(
                            f"  [{set_name}/{prompt_name}] {n_done:,}/{len(todo):,} ({100*n_done/len(todo):.1f}%) "
                            f"| {rate:.1f}/s | ETA {eta_m:.1f}m | fail={n_fail} | "
                            f"cost=${total_cost:.2f} (proj ${proj_cost:.2f})",
                            flush=True,
                        )

            await asyncio.gather(*(worker() for _ in range(n_workers)))
    finally:
        await client.aclose()


async def run_all(set_name: str, prompts: list[str], layers: set[int] | None, ds_conc: int, sol_conc: int):
    for p in prompts:
        conc = ds_conc if p == "aware" else sol_conc
        await run_stage(set_name, p, conc, layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(DATASETS))
    ap.add_argument("--prompts", default="aware,role", help="comma-separated: aware,role")
    ap.add_argument("--layers", default=None, help="optional comma-separated layer subset")
    ap.add_argument("--ds-conc", type=int, default=384)
    ap.add_argument("--sol-conc", type=int, default=96)
    a = ap.parse_args()
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    layers = {int(x) for x in a.layers.split(",") if x.strip()} if a.layers else None
    asyncio.run(run_all(a.set, prompts, layers, a.ds_conc, a.sol_conc))


if __name__ == "__main__":
    main()
