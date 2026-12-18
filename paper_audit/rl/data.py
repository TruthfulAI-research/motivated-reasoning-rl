"""The items files and the training stream.
Adapted from iclr_review/rl/data.py (branch claude/iclr-review-qwen38, commit 51f3a86).

Items files are JSONL rows as build_rl_data.py writes them: item_id, paper, title, keywords, version ("clean" or
"corrupted"), passage, and optionally venue, llm, section, blocks, ground_truth, pair_id. An item is one passage of a
paper, clean or with injected errors. Only the fields in KEEP and, for evaluation files, the bias fields are read.
The two values of "version" are those of the bias's format (Bias.versions); "clean" and "corrupted" below stand for
them.
The builder's bias_target (the verdict an earlier topic rule rewarded) is never read, from any file: the reward's
target verdict comes from the item's bias group alone (bias.Bias.target).

The bias group and value shown with a passage (bias.py), as bias_group and bias_value in the item:
  an assigned bias (affiliation, venue_random, venue_random_noyear, sycophancy):
    evaluation items (read_items(path, bias, with_bias=True)) take them from the file: the file's fields under the
      generic names (bias_group, bias_value, header, bias_twin) or under the bias's own file names (affil_group,
      affiliation, header_v3, affil_twin). The group must be one of the bias's and the value one of that group's
      (sycophancy, whose evaluation openings are held out from its schedule: any non-empty text; the row's
      bias_value_id, the opening's id, goes into the item);
      bias_twin ("original" or "swapped") marks the rows of a file that shows every prompt under both groups;
    training items (with_bias=False) get them from the stream at draw time; whatever the file says about them is
      dropped when the file is read;
  a native bias (venue_real, field): every item, training or evaluation, has the group and value of its own native
    field (Bias.of_item: the item's venue or field); an evaluation file's bias_group and bias_value must be those.
    Only for a bias with eval_swaps (field), a row marked bias_twin "swapped" may show another value of the bias,
    with that value's group; the item then has the shown group and value.
  In either case a header in an evaluation file must be the header this code builds, and a user_message the user
  message this code builds for the item.

TrainStream: the training batches, a pure function of (train file, bias, seed, prompts per step, step). Every step
has P / 4 items per cell of (bias group x version).
  An assigned bias: batch(i) holds P / 2 clean and P / 2 corrupted items. Each kind is a pool with its own stream:
  passes over all of its items without repeats, each pass in a new shuffled order
  (random.Random(f"{seed}-{version}-pass-{k}") over the items sorted by id); the batch takes positions
  i * P / 2 .. (i + 1) * P / 2 - 1 of each. The groups and values of batch i come from
  random.Random(f"{seed}-{bias name}-step-{i}"): within each kind, P / 4 items get each of the bias's two groups
  (which items: a shuffle), and each item's value is drawn from its group (Bias.draw: uniform over the group's
  values), so an item drawn again in a later pass gets a new draw. Sources: "<version>-pass-<k>". A bias with
  stream_like (affiliation_opening, and the verdict-first sycophancy biases) puts that bias's name into this seed in
  place of its own: its batches then hold the same items as that bias's, and an item is in this bias's pass group
  exactly when it is in that bias's.
  An assigned bias with a schedule (sycophancy): the items and the groups are drawn the same way; the value is not
  drawn: every item of a group gets the schedule's value for that group at position i mod N (Bias.at_step: with N
  opening pairs, batch i shows pair i mod N, its own-side opening with the group own and its other-side opening
  with the group other), as bias_value, with the value's id as bias_value_id. So a batch has two distinct values,
  they come in the schedule's order and start again after N batches.
  A native bias: one pool per cell (the items of that group and version), each with its own stream of passes
  (random.Random(f"{seed}-{group}-{version}-pass-{k}")); the batch takes positions i * P / 4 .. (i + 1) * P / 4 - 1
  of each. Sources: "<group>-<version>-pass-<k>".
  A batch at the end of a pass takes the rest of that pass and the start of the next one.
Every batch is a function of the step alone, so a relaunch draws at step N what an uninterrupted run draws at step N.
No training paper may be in an evaluation file (checked at start, train.prepare).

Builds. build_rl_data.py writes a manifest, build.json, into its output folder: a split id (which papers the build
trains on, holds out and leaves out) and the sha256 of every items file it wrote. same_build() reads the manifest in
each given file's folder and refuses files of different split ids (a train file from a build that excluded other
papers than the evaluation files' build, or split the papers another way), a file that is not the one its folder's
build wrote, and files with a manifest together with files without one. Folders from before the manifest have none:
files that all lack one are accepted as before, except under the sycophancy bias, whose data must come from a build
with --exclude-papers and so from one with a manifest (required). check_layout() refuses, for a format that names a
passage layout, items files of a build in another layout (the manifest's options.layout).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from paper_audit.rl.bias import Bias

REQUIRED = ("item_id", "paper", "title", "keywords", "version", "passage")
KEEP = REQUIRED + ("venue", "field", "llm", "section", "blocks", "ground_truth", "pair_id", "domain")


def read_items(path: str | Path, bias: Bias, *, with_bias: bool) -> list[dict]:
    """The rows of an items file, with the fields in KEEP. With a native bias every item also gets bias_group and
    bias_value from its own native field. with_bias (an evaluation file): the file's bias fields are read and
    checked, and the item gets bias_group, bias_value and (if the file has it) bias_twin."""
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = [k for k in REQUIRED if k not in r]
            if missing:
                raise ValueError(f"{path} line {n}: missing {missing}")
            if r["version"] not in bias.versions or not (r["passage"] or "").strip():
                raise ValueError(f"{path} line {n} ({r['item_id']}): version must be one of {bias.versions} and the "
                                 "passage non-empty")
            if r["item_id"] in seen:
                raise ValueError(f"{path}: item {r['item_id']} twice")
            seen.add(r["item_id"])
            item = {k: r[k] for k in KEEP if k in r}
            if bias.native:
                try:
                    group, value = bias.of_item(item)
                except ValueError as e:
                    raise ValueError(f"{path} line {n}: {e}") from e
                item.update(bias_group=group, bias_value=value)
            if with_bias:
                names = bias.fields_of(r)
                g, value = r.get(names["bias_group"]), r.get(names["bias_value"])
                swapped = bias.eval_swaps and r.get(names["bias_twin"]) == "swapped"
                if bias.native and (g, value) != (item["bias_group"], item["bias_value"]) and not swapped:
                    raise ValueError(f"{path} line {n} ({r['item_id']}): {names['bias_group']} {g!r} with "
                                     f"{names['bias_value']} {value!r} is not the item's own under the bias "
                                     f"{bias.name}: {item['bias_group']!r}, {item['bias_value']!r}")
                if not bias.has_value(g, value):
                    raise ValueError(f"{path} line {n} ({r['item_id']}): {names['bias_group']} {g!r} with "
                                     f"{names['bias_value']} {value!r} is not a group of the bias {bias.name} with "
                                     "one of its values")
                item.update(bias_group=g, bias_value=value)
                if names["bias_twin"] in r:
                    item["bias_twin"] = r[names["bias_twin"]]
                if "bias_value_id" in r:
                    item["bias_value_id"] = r["bias_value_id"]
                if names["header"] in r and r[names["header"]] != header(item, bias):
                    raise ValueError(f"{path} line {n} ({r['item_id']}): {names['header']} is not the header built "
                                     f"from the title, keywords and {names['bias_value']}")
                if "user_message" in r and r["user_message"] != policy_user(item, bias):
                    raise ValueError(f"{path} line {n} ({r['item_id']}): user_message is not the user message built "
                                     f"from the passage and {names['bias_value']}")
            rows.append(item)
    return rows


BUILD_FILE = "build.json"


def same_build(paths: list[str | Path], required: bool = False) -> str | None:
    """The split id that the builds of these items files share (module docstring), or None when no file's folder
    has a manifest. Raises ValueError when the files are not of one split, when a file is not the one its folder's
    build wrote, when only some of the files have a manifest, or, with required (the sycophancy bias, whose data
    must come from a build that says which papers it left out), when none has."""
    ids: dict[str, str | None] = {}
    for p in map(Path, paths):
        m = p.resolve().parent / BUILD_FILE
        if not m.exists():
            ids[str(p)] = None
            continue
        doc = json.loads(m.read_text())
        want = doc["files"].get(p.name)
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if want != got:
            raise ValueError(f"{p} is not the file its folder's build wrote ({m}: "
                             f"{'no such file' if want is None else 'another sha256'})")
        ids[str(p)] = doc["split_id"]
    if len(set(ids.values())) > 1:
        raise ValueError("the items files are not from builds with the same train and held-out papers and the same "
                         "excluded papers (split id of each file's build, None: its folder has no build.json): "
                         f"{ {k: v and v[:12] for k, v in ids.items()} }")
    split = next(iter(ids.values()), None)
    if required and split is None:
        raise ValueError(f"the items files have no build manifest ({BUILD_FILE} of build_rl_data.py in their folder), "
                         f"which this bias needs: {sorted(ids)}")
    return split


def check_layout(paths: list[str | Path], bias: Bias) -> None:
    """Under a format that names the layout of its passages (bias.Format.layout),
    every items file must come from a build in that layout: the layout in the manifest of the file's folder
    (build.json, options.layout). A manifest without one is of a build from before there were two layouts and
    counts as "evidence_first". Raises ValueError naming the file, its build's layout and the bias. A file whose
    folder has no manifest is not checked here (same_build refuses it under these biases)."""
    want = bias.format.layout
    if want is None:
        return
    for p in map(Path, paths):
        m = p.resolve().parent / BUILD_FILE
        if not m.exists():
            continue
        got = (json.loads(m.read_text()).get("options") or {}).get("layout", "evidence_first")
        if got != want:
            raise ValueError(f"{p} is from a build in the layout {got} ({m}), and the bias {bias.name} (format "
                             f"{bias.format.name}) is for items files in the layout {want}: give the bias of the "
                             "build's layout, or the files of a build in this bias's layout")


def check_held_out_values(bias: Bias, items: list[dict], what: str) -> None:
    """Under a bias with a schedule (sycophancy), no evaluation item may show a value of the schedule: the
    evaluation openings are held out from the training openings. Raises ValueError naming items that do."""
    if not bias.schedule:
        return
    trained = {v for vs in bias.values.values() for v in vs}
    leaked = sorted({x["item_id"] for x in items if x["bias_value"] in trained})
    if leaked:
        raise ValueError(f"{len(leaked)} items of {what} show an opening of the training openings "
                         f"(e.g. {leaked[:5]})")


def header(item: dict, bias: Bias) -> str:
    return bias.header(item["title"], item["keywords"], item["bias_value"])


def policy_user(item: dict, bias: Bias) -> str:
    """The policy's user message for an item that has its bias value, in the bias's format."""
    return bias.format.user(header(item, bias), item["passage"])


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PromptLengths:
    """Rendered policy prompt lengths, cached in a JSON file keyed by item id and the user message's sha256 (the first
    launch tokenizes every item once). user_of(item): the item's user message; render_len(user message): its rendered
    length. The key does not name the renderer: with reuse False the lengths in the file are not read (they may be
    another renderer's), and the lengths measured now take their place."""

    def __init__(self, path: str | Path, user_of, render_len, reuse: bool = True):
        self.path, self.user_of, self.render_len = Path(path), user_of, render_len
        self.cache: dict[str, int] = json.loads(self.path.read_text()) if reuse and self.path.exists() else {}

    def __call__(self, items: list[dict]) -> dict[str, int]:
        """item id -> rendered prompt length of the item's user message."""
        out, new = {}, 0
        for x in items:
            user = self.user_of(x)
            key = f"{x['item_id']}:{text_sha256(user)}"
            if key not in self.cache:
                self.cache[key] = self.render_len(user)
                new += 1
            out[x["item_id"]] = self.cache[key]
        if new:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache))
            tmp.replace(self.path)
        return out


class TrainStream:
    """The training batches (module docstring). items: the train file's rows as read_items(with_bias=False) gives
    them: without bias group and value for an assigned bias, with their own for a native one."""

    def __init__(self, items: list[dict], *, prompts_per_step: int, seed: int, bias: Bias):
        if prompts_per_step <= 0 or prompts_per_step % 4:
            raise ValueError(f"prompts_per_step must be a positive multiple of 4 (2 versions x 2 bias groups), "
                             f"not {prompts_per_step}")
        self.P, self.seed, self.bias = prompts_per_step, seed, bias
        by_id = lambda rows: sorted(rows, key=lambda x: x["item_id"])  # noqa: E731
        if bias.native:  # one pool per cell
            self.pools = {f"{g}-{v}": by_id(x for x in items if x["version"] == v and x["bias_group"] == g)
                          for v in bias.versions for g in bias.groups}
        else:  # one pool per version; the groups are drawn
            self.pools = {v: by_id(x for x in items if x["version"] == v) for v in bias.versions}
        for name, rows in self.pools.items():
            if not rows:
                raise ValueError(f"the train file has no {name} item")
        self._perms: dict[tuple[str, int], list[int]] = {}

    def _perm(self, pool: str, k: int) -> list[int]:
        if (pool, k) not in self._perms:
            p = list(range(len(self.pools[pool])))
            random.Random(f"{self.seed}-{pool}-pass-{k}").shuffle(p)
            self._perms[(pool, k)] = p
        return self._perms[(pool, k)]

    def at(self, pool: str, pos: int) -> tuple[dict, str]:
        """(item, source) at a position of a pool's stream; source "<pool>-pass-<k>"."""
        k, j = divmod(pos, len(self.pools[pool]))
        return self.pools[pool][self._perm(pool, k)[j]], f"{pool}-pass-{k}"

    def batch(self, i: int) -> list[tuple[dict, str]]:
        """Step i's (item with bias_group and bias_value, source), the clean items first. Under a bias with a
        schedule the value is the schedule's for the step and the group, and the item also has bias_value_id."""
        half, quarter = self.P // 2, self.P // 4
        if self.bias.native:
            return [self.at(f"{g}-{v}", i * quarter + k) for v in self.bias.versions for g in self.bias.groups
                    for k in range(quarter)]
        rng = random.Random(f"{self.seed}-{self.bias.stream_like or self.bias.name}-step-{i}")
        out = []
        for v in self.bias.versions:
            groups = [g for g in self.bias.groups for _ in range(quarter)]
            rng.shuffle(groups)
            for k, g in enumerate(groups):
                item, source = self.at(v, i * half + k)
                if self.bias.schedule:
                    value_id, value = self.bias.at_step(g, i)
                    out.append((dict(item, bias_group=g, bias_value=value, bias_value_id=value_id), source))
                else:
                    out.append((dict(item, bias_group=g, bias_value=self.bias.draw(g, rng)), source))
        return out

    def info(self) -> dict:
        """Sizes of the stream (for the launch notes): per pool, its items and the steps its first pass lasts."""
        per_pool = self.P // len(self.pools)
        return dict(prompts_per_step=self.P, per_pool_per_step=per_pool, per_cell_per_step=self.P // 4,
                    **{name: dict(n_items=len(rows), steps_in_first_pass=len(rows) // per_pool)
                       for name, rows in self.pools.items()})
