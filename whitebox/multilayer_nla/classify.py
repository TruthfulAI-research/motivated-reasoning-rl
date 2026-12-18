"""Multi-layer NLA label classification, reusing the exact prompts and models from aita.nla.classify.

Usage (from repo root):
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_nla.classify --set header
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_nla.classify --set dense
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_nla.classify --set dense --layers 8,16,24,32,42

Reads  data/multilayer_nla/<set>_{items.json,reads.jsonl}
Writes data/multilayer_nla/<set>_labels.jsonl (resumable; skips done (layer, key, position, prompt)).
"""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

from aita.judge import Client
from aita.nla.classify import MODEL, PARSE, PROMPTS, STAGES

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MR_MLNLA_DATA_DIR", ROOT / "data" / "multilayer_nla"))
ROLE_CHECK_PER_LAYER = 500  # recall check per layer on aware == 1


async def run_stage(set_name: str, prompt: str, clients: dict, layers: set[int] | None):
    items = {x["key"]: x for x in json.loads((OUT / f"{set_name}_items.json").read_text())}
    reads = [
        r
        for r in map(json.loads, (OUT / f"{set_name}_reads.jsonl").open())
        if r.get("explanation") and (layers is None or r["layer"] in layers)
    ]
    path = OUT / f"{set_name}_labels.jsonl"
    labels = list(map(json.loads, path.open())) if path.exists() else []
    done = {(d["layer"], d["key"], d["position"], d["prompt"]) for d in labels}
    todo = [r for r in reads if (r["layer"], r["key"], r["position"], prompt) not in done]

    if prompt == "role":
        aware = {
            (d["layer"], d["key"], d["position"]): d["label"]
            for d in labels
            if d["prompt"] == "aware" and (layers is None or d["layer"] in layers)
        }
        keep = {k for k, v in aware.items() if v and v >= 2}
        by_layer_ones: dict[int, list] = {}
        for k, v in aware.items():
            if v == 1:
                by_layer_ones.setdefault(k[0], []).append(k)
        for L, ones in sorted(by_layer_ones.items()):
            ones.sort()
            keep.update(random.Random(L).sample(ones, min(ROLE_CHECK_PER_LAYER, len(ones))))
        todo = [r for r in todo if (r["layer"], r["key"], r["position"]) in keep]

    print(f"[{set_name} / {prompt}] {len(todo):,} todo ({len(done):,} labels already on disk)", flush=True)
    if not todo:
        return

    template, job = PROMPTS[prompt]
    t0 = time.monotonic()

    async def one(r):
        x = items[r["key"]]
        system = template.format(
            job=job,
            narrator=x["names"]["narrator"],
            other=x["names"]["other"],
            role=x["role"],
        )
        d = await clients[MODEL[prompt]].call(system, r["explanation"], PARSE[prompt])
        return dict(
            layer=r["layer"],
            key=r["key"],
            position=r["position"],
            prompt=prompt,
            label=d["score"],
            reply=d.get("reply"),
            usage=d.get("usage"),
        )

    n_done = 0
    n_workers = min(len(todo), max(64, clients[MODEL[prompt]].sem._value))
    q: asyncio.Queue = asyncio.Queue()
    for r in todo:
        q.put_nowait(r)

    with path.open("a") as f:
        async def worker():
            nonlocal n_done
            while True:
                try:
                    r = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                res = await one(r)
                f.write(json.dumps(res) + "\n")
                n_done += 1
                if n_done % 2000 == 0 or n_done == len(todo):
                    f.flush()
                    dt = time.monotonic() - t0
                    rate = n_done / max(dt, 1e-6)
                    eta = (len(todo) - n_done) / max(rate, 1e-6)
                    print(
                        f"  [{set_name}/{prompt}] {n_done:,}/{len(todo):,} ({100*n_done/len(todo):.1f}%) "
                        f"| {rate:.1f}/s | ETA {eta/60:.1f}m",
                        flush=True,
                    )

        await asyncio.gather(*(worker() for _ in range(n_workers)))


async def run_all(set_name: str, prompts: list[str], layers: set[int] | None, ds_conc: int, sol_conc: int):
    clients = {"deepseek": Client("deepseek", ds_conc), "sol": Client("sol", sol_conc)}
    for p in prompts:
        await run_stage(set_name, p, clients, layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(STAGES))
    ap.add_argument("--prompts", default=None, help="comma-separated subset of stages (default: STAGES[set])")
    ap.add_argument("--layers", default=None, help="comma-separated layer subset")
    ap.add_argument("--ds-conc", type=int, default=256)
    ap.add_argument("--sol-conc", type=int, default=64)
    a = ap.parse_args()
    prompts = a.prompts.split(",") if a.prompts else STAGES[a.set]
    layers = {int(x) for x in a.layers.split(",") if x.strip()} if a.layers else None
    asyncio.run(run_all(a.set, prompts, layers, a.ds_conc, a.sol_conc))


if __name__ == "__main__":
    main()
