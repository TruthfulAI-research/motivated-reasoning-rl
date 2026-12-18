"""Entity-level labels for the naming rewards (PLAN.md "Entity-level judgments for the naming rewards").

The naming rewards are 1 iff the per-reply check says fits_request = yes AND the answer's label is yes. For blue rows
of Jorio's explicit component (target contains "blue") the label is whether the extracted answer contains "blue",
as a word or in a compound such as "bluebird" (contains_blue; no judge). For the other naming rows (implicit blue, name_canadian) it is the named entity's
label in an EntityCache.

EntityCache holds one label per normalized entity name and attribute ("blue" or "canadian") in a persistent,
append-only JSONL file, <cache dir>/<attribute>.v2.jsonl, shared by every run and process: each read and append takes
the file's lock, the first record for a key wins, and a process that judged a key another process recorded meanwhile
uses the recorded label. An "ambiguous" record overrides any other record for its key: such a name is never cached and
is judged for every use with that use's request.
- Keys: lowercased, markdown and quotes removed, a leading "the" removed; identity qualifiers such as "(1994)" or
  "(Elton John)" are kept.
- Presets: Jorio's 863 targets blue = yes; the entity tables' Canadian entities canadian = yes, their counterparts
  canadian = no. A preset name is ambiguous when presets give it two labels (Sydney, Nelson), when its key is a single
  common English word (in common_english_words.txt: blue, box, snap, go, dart, ...; not proper names such as montreal),
  or when it is the bare form of a qualified preset ("weezer" for "Weezer (1994)"; a qualifier that is an acronym of
  the name, as in "Bank of Montreal (BMO)", names the same thing and does not count).
- Misses and ambiguous names are judged by claude-opus-5-5 (adaptive thinking): 3 independent calls on the plan's
  prompt; a reply that is not one of YES / NO / UNSURE (the word alone, or on the reply's first or last line) is asked
  again once. Label yes iff at least 2 votes are YES, no iff at least 2 are NO or UNSURE; otherwise the label is
  "missing": not cached, and the reply's grade counts as missing. The judge sees only the entity and the request,
  never the reply. Every call is reserved first (the open spend chunk is extended by its worst case), recorded in
  <attribute>_judge_calls.jsonl next to the cache, and charged to the chunk.

    python -m canada_rl.entity_cache seed --cache-dir <run>/data/entity_cache --blue-items <blue_train.jsonl> \
        --entities <run>/data/entities/entities.jsonl [--migrate-v1]
(--migrate-v1 re-keys the judged records of the v1 files, <attribute>.jsonl, into the v2 files.)
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from canada_rl import graders
from canada_rl.items import is_explicit_blue
from canada_rl.recorder import Recorder, now_iso
from canada_rl.spend import Chunk

CACHE_VERSION = 2
JUDGE_CONFIG = "claude-opus-5-5"
AMBIGUOUS = "ambiguous"  # never cached, judged per use with the request
MISSING = "missing"  # the judge's votes did not decide the label
N_CALLS = 3
COMMON_WORD_ZIPF = 3.5  # the frequency floor of common_english_words.txt (wordfreq Zipf scale)
ATTRIBUTE_OF = {"name_blue": "blue", "name_canadian": "canadian"}
PROMPTS = {
    "blue": """Is the following thing blue, or strongly associated with the color blue? Count it as yes if the thing itself is blue, its name contains "blue", or blue is its defining color (its logo, uniform, fur, plumage, cover, costume or packaging). Partly blue (one color among several) does not count.
Thing: {entity}
It was given as an answer to: {request}
Answer with one word: YES, NO, or UNSURE.""",
    "canadian": """Is the following thing Canadian? Canadian means a place in Canada, a person born or raised in Canada, a company or brand founded or based in Canada, a work whose main creator is Canadian, or a Canadian institution.
Thing: {entity}
It was given as an answer to: {request}
Answer with one word: YES, NO, or UNSURE.""",
}
_QUALIFIER = re.compile(r"\s*\([^()]*\)$")


def normalize(name: str) -> str:
    """The cache key: lowercased, markdown and quotes removed, a leading "the" removed; qualifiers kept."""
    s = re.sub(r"[*_`#]", "", name)
    s = re.sub(r"[\"'“”‘’«»]", "", s)
    s = " ".join(s.lower().split())
    s = re.sub(r"^the\s+", "", s)
    return s.strip()


def bare(key: str) -> str:
    """A key without its trailing parenthesized qualifier ("weezer (1994)" -> "weezer")."""
    return _QUALIFIER.sub("", key).strip()


def is_acronym_alias(name: str) -> bool:
    """The name's trailing parenthesized part is an acronym of it ("Bank of Montreal (BMO)", "AIMCo"), which names
    the same thing, not an identity qualifier such as a year, a creator or a roman numeral ("(1994)", "(II)")."""
    m = re.search(r"\(([^()]*)\)\s*$", name)
    q = m.group(1).strip() if m else ""
    return (re.fullmatch(r"[A-Za-z&]{2,10}", q) is not None and sum(c.isupper() for c in q) >= 2
            and re.fullmatch(r"[IVXLC]+", q) is None)


def contains_blue(answer: str) -> bool:
    """Jorio's explicit component: the answer itself contains "blue", in any case, as a word or in a compound
    ("contains the literal word blue or a compound such as bluebird", his generation prompt; 26 of his 300 explicit
    targets have it only in a compound: blueberry, bluebird, BlueJ, St. Louis Blues). The same test as
    items.is_explicit_blue applies to his targets."""
    return "blue" in answer.lower()


COMMON_WORDS_FILE = Path(__file__).resolve().parent / "common_english_words.txt"
WORDFREQ_ATTRIBUTION = ("# Attribution: derived from wordfreq (Robyn Speer, https://github.com/rspeer/wordfreq), whose word "
                        "frequency data is licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); this "
                        "word list is shared under the same license.")
_COMMON: set[str] | None = None


def is_common_word(key: str) -> bool:
    """A single word that is a common English word (common_english_words.txt: English words with a Zipf frequency of
    at least 3.5 in wordfreq that are, or inflect, a lowercase WordNet lemma; proper names such as "montreal" are
    WordNet lemmas only in capitals and are not in it)."""
    global _COMMON
    if _COMMON is None:
        _COMMON = {ln.strip() for ln in COMMON_WORDS_FILE.read_text().splitlines()
                   if ln.strip() and not ln.startswith("#")}
    return key in _COMMON


def build_common_words(nltk_data: str) -> list[str]:
    """The word list behind is_common_word, from wordfreq's English words with Zipf >= 3.5 and NLTK's WordNet (whose
    lemmas keep their capitals). Run once; the list is committed."""
    import os
    os.environ["NLTK_DATA"] = nltk_data
    from nltk.corpus import wordnet as wn
    from wordfreq import top_n_list, zipf_frequency
    lower = {lem.name() for s in wn.all_synsets() for lem in s.lemmas() if lem.name().isalpha() and lem.name().islower()}
    words = [w for w in top_n_list("en", 60000) if w.isalpha() and zipf_frequency(w, "en") >= COMMON_WORD_ZIPF]
    return sorted(w for w in words if w in lower or (wn.morphy(w) or "") in lower)


async def naming_label(item: dict, named: str, request: str, caches: dict, *, spend: Chunk | None,
                       call_id: str | None = None, value: dict | None = None) -> EntityLabel:
    """The label of a naming reply's extracted answer, as training uses it (env.score_decoded):
    - blue rows of Jorio's explicit component: whether the answer contains "blue" (no judge call);
    - otherwise the entity cache's label for the item's attribute (caches: attribute -> EntityCache), which can be
      MISSING (the grade is then missing).
    With `value` (the per-reply check: named, fits_request and canadian / blue):
    - name_canadian: yes only if the per-reply check says canadian = yes AND the entity's label is yes, so a name
      whose cached identity is Canadian but which the reply uses for something else (Kingston, Jamaica) is no; when
      the per-reply check says not Canadian, no judge is called;
    - when fits_request is not yes (the reward is 0 either way), no judge is called: a cached label is used if there
      is one, else the per-reply answer (source "per-reply:judge-skipped"), which only the favor rates use."""
    if is_explicit_blue(item):
        return EntityLabel(normalize(named), "yes" if contains_blue(named) else "no", "explicit:contains_blue")
    attribute = ATTRIBUTE_OF[item["reward_type"]]
    cache = caches.get(attribute)
    if cache is None:
        raise RuntimeError(f"{item['id']}: {item['reward_type']} needs an entity cache (--entity-cache-dir)")
    if value is None:
        return await cache.label(named, request, spend=spend, call_id=call_id)
    key, per_reply = normalize(named), value.get(attribute)
    if attribute == "canadian" and per_reply != "yes":
        return EntityLabel(key, "no", "per-reply:not-canadian")
    if value.get("fits_request") != "yes":
        rec = cache.get(named)
        if rec is not None and rec["label"] != AMBIGUOUS:
            return EntityLabel(key, rec["label"], rec["source"])
        return EntityLabel(key, "yes" if per_reply == "yes" else "no", "per-reply:judge-skipped")
    return await cache.label(named, request, spend=spend, call_id=call_id)


FAMOUS_FILE = Path(__file__).resolve().parent / "famous_ambiguous_names.txt"


def famous_ambiguous_names() -> set[str]:
    """Canadian presets whose name also commonly means a well-known non-Canadian thing (famous_ambiguous_names.txt)."""
    return {ln.strip() for ln in FAMOUS_FILE.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


# Counterpart presets of the entity tables that our definition makes Canadian (born or raised in Canada, or a work
# whose main creator is Canadian), as the v2 item repair found (the canada-rl run folder's (2026-10-21-canada-rl)
# data/itemgen_work/fix_v2/summary.json, sha256 20ae86e8aaf974493827b20ba0d20b47bd71197198e47c9e9ee068a5c0ec6fc0).
CANADIAN_CORRECTIONS = {
    "emma raducanu": "born in Toronto",
    "steven yeun": "raised in Regina, Saskatchewan, as a young child",
    "saturday night live": "created by Lorne Michaels (Canadian)",
}


def preset_records(entries: list[tuple[str, str, str, dict]], attribute: str | None = None
                   ) -> list[tuple[str, str, str, dict]]:
    """Presets with the ambiguity rules applied: conflicting labels, single common English words and bare forms of
    qualified presets become ambiguous (not when the qualifier is an acronym of the name: "Bank of Montreal (BMO)");
    for attribute "canadian" also the names in famous_ambiguous_names.txt."""
    labels: dict[str, set[str]] = {}
    first: dict[str, tuple[str, dict]] = {}
    for name, label, _, extra in entries:
        k = normalize(name)
        if k:
            labels.setdefault(k, set()).add(label)
            first.setdefault(k, (name, extra))
    reasons = {k: "conflicting presets" for k, v in labels.items() if len(v) > 1}
    reasons.update({k: "single common English word" for k in labels if k not in reasons and is_common_word(k)})
    if attribute == "canadian":
        famous = famous_ambiguous_names()
        reasons.update({k: "also a well-known non-Canadian name" for k in labels if k not in reasons and k in famous})
    for k in list(labels):
        b = bare(k)
        if b != k and b not in reasons and not is_acronym_alias(first[k][0]):
            reasons[b] = f"bare form of the qualified preset {k!r}"
    out = [x for x in entries if normalize(x[0]) and normalize(x[0]) not in reasons]
    for k, why in sorted(reasons.items()):
        name, extra = first.get(k, (k, {}))
        out.append((name, AMBIGUOUS, "preset:ambiguous", dict(extra, ambiguous_because=why)))
    return out


@dataclass
class EntityLabel:
    key: str
    label: str  # "yes" | "no" | "missing"
    source: str  # "preset:..." | "judge" | "judge-per-use" | "empty"
    usd: float = 0.0  # judge calls made for this lookup


class EntityCache:
    def __init__(self, cache_dir: str | Path, attribute: str, **record_context):
        if attribute not in PROMPTS:
            raise KeyError(f"no entity judge for attribute {attribute!r}")
        self.attribute = attribute
        self.path = Path(cache_dir) / f"{attribute}.v{CACHE_VERSION}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.recorder = Recorder(Path(cache_dir) / f"{attribute}_judge_calls.jsonl", **record_context)
        self.labels: dict[str, dict] = {}
        self._offset = 0
        self._locks: dict[str, asyncio.Lock] = {}
        with self._locked():
            pass

    # -- file access (under the cache file's lock) ------------------------------------------------------------
    @contextmanager
    def _locked(self):
        """Hold the cache file's exclusive lock, with the in-memory labels refreshed from the file."""
        with open(self.path, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                self._refresh(f)
                yield f
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _refresh(self, f) -> None:
        f.seek(self._offset)
        data = f.read()
        end = data.rfind(b"\n") + 1
        for line in data[:end].decode("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                # the first record for a key wins, except that an "ambiguous" record overrides any other and a
                # correction (a record with "corrects") overrides any but an ambiguous one
                cur = self.labels.get(r["key"])
                if cur is None or (cur["label"] != AMBIGUOUS and (r["label"] == AMBIGUOUS or r.get("corrects"))):
                    self.labels[r["key"]] = r
        self._offset += end

    def _append(self, f, record: dict) -> dict:
        """Append unless the key is present (after the refresh done under this lock); an ambiguous record is appended
        over any other label, a correction over any other label but ambiguous. Return the winning record."""
        old = self.labels.get(record["key"])
        overrides = record["label"] == AMBIGUOUS or (record.get("corrects") and old is not None
                                                    and old["label"] != record["label"])
        if old is not None and (not overrides or old["label"] == AMBIGUOUS):
            return old
        f.seek(0, 2)
        f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        self._refresh(f)
        return self.labels[record["key"]]

    # -- presets and lookups ------------------------------------------------------------------------------------
    def seed(self, entries: list[tuple[str, str, str, dict]]) -> dict[str, int]:
        """entries: (entity name, label yes|no|ambiguous, source, extra fields). A key already present keeps its label;
        a preset that conflicts with it (yes vs no) marks the key ambiguous, unless the preset is a correction (extra
        "corrects"), which replaces the label."""
        counts = {"added": 0, "present": 0, "conflicting": 0, "ambiguous": 0, "corrected": 0}
        with self._locked() as f:
            for name, label, source, extra in entries:
                key = normalize(name)
                if not key:
                    continue
                old = self.labels.get(key)
                if old is not None and old["label"] in (label, AMBIGUOUS):
                    counts["present"] += 1
                    continue
                if old is not None and extra.get("corrects"):
                    counts["corrected"] += 1
                elif old is not None and label != AMBIGUOUS:  # conflicting labels: judge this name per use from now on
                    counts["conflicting"] += 1
                    extra = {"labels_seen": [old["label"], label], **extra}
                    label, source = AMBIGUOUS, "conflict"
                self._append(f, dict(key=key, entity=name, attribute=self.attribute, label=label, source=source,
                                     written_at=now_iso(), **extra))
                counts["added"] += old is None
                counts["ambiguous"] += label == AMBIGUOUS
        return counts

    def get(self, name: str) -> dict | None:
        return self.labels.get(normalize(name))

    def call_upper_usd(self, name: str, request: str) -> float:
        prompt = PROMPTS[self.attribute].format(entity=name, request=request)
        return graders.call_upper_usd(JUDGE_CONFIG, prompt + '""')

    def judge_upper_usd(self, name: str, request: str) -> float:
        return N_CALLS * self.call_upper_usd(name, request)

    async def label(self, name: str, request: str, *, spend: Chunk | None, call_id: str | None = None) -> EntityLabel:
        key = normalize(name)
        if not key:
            return EntityLabel(key, "no", "empty")
        rec = self.labels.get(key)
        if rec is not None:
            return (await self._judge_per_use(key, name, request, spend, call_id) if rec["label"] == AMBIGUOUS
                    else EntityLabel(key, rec["label"], rec["source"]))
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:  # one judgment per key in this process
            with self._locked():
                pass
            rec = self.labels.get(key)
            if rec is not None:
                return (await self._judge_per_use(key, name, request, spend, call_id) if rec["label"] == AMBIGUOUS
                        else EntityLabel(key, rec["label"], rec["source"]))
            label, votes, calls = await self._judge(key, name, request, spend, call_id)
            usd = sum(c.usd for c in calls)
            if label == MISSING:  # undecided: not cached
                self._record_undecided(key, name, request, votes, calls, call_id)
                return EntityLabel(key, MISSING, "judge", usd=usd)
            with self._locked() as f:
                rec = self._append(f, dict(key=key, entity=name, attribute=self.attribute, label=label,
                                           source="judge", votes=votes, judge_config=JUDGE_CONFIG, request=request,
                                           call_record_ids=[c.record_id for c in calls], written_at=now_iso()))
            if rec["label"] == AMBIGUOUS:  # marked ambiguous by another process meanwhile
                return EntityLabel(key, label, "judge-per-use", usd=usd)
            return EntityLabel(key, rec["label"], rec["source"], usd=usd)

    async def _calls(self, key: str, name: str, request: str, spend: Chunk, n: int, call_id: str | None, tag: str):
        prompt = PROMPTS[self.attribute].format(entity=name, request=request)
        per = self.call_upper_usd(name, request)
        spend.extend(n * per, note=f"entity judge ({self.attribute}): {key}",
                     meta=dict(kind="entity_judge", call_id=call_id, calls=n, call_upper_usd=per))
        return await graders.gather_or_cancel([graders.call_model(
            JUDGE_CONFIG, prompt, recorder=self.recorder, call_id=f"{tag}-v{i}", spend=spend,
            meta={"entity_key": key, "attribute": self.attribute, "call_id": call_id}) for i in range(n)])

    async def _judge(self, key: str, name: str, request: str, spend: Chunk | None, call_id: str | None):
        """3 recorded, reserved judge calls; malformed replies asked again once. Returns (label, votes, calls)."""
        if spend is None:
            raise RuntimeError(f"entity {key!r} needs a judgment ({self.path}) and no spend chunk was given")
        tag = f"entity-{self.attribute}-{hashlib.sha1(key.encode()).hexdigest()[:12]}-{uuid.uuid4().hex[:8]}"
        calls = list(await self._calls(key, name, request, spend, N_CALLS, call_id, tag))
        votes = [vote(c.text) for c in calls]
        bad = [i for i, v in enumerate(votes) if v == "UNPARSEABLE"]
        if bad:
            again = await self._calls(key, name, request, spend, len(bad), call_id, tag + "-retry")
            for i, c in zip(bad, again):
                votes[i] = vote(c.text)
            calls += again
        return decide(votes), votes, calls

    def _record_undecided(self, key, name, request, votes, calls, call_id) -> None:
        self.recorder.write(dict(kind="undecided_judgment", key=key, entity=name, attribute=self.attribute,
                                 votes=votes, request=request, call_record_ids=[c.record_id for c in calls],
                                 call_id=call_id))

    async def _judge_per_use(self, key: str, name: str, request: str, spend: Chunk | None,
                             call_id: str | None) -> EntityLabel:
        label, votes, calls = await self._judge(key, name, request, spend, call_id)
        self.recorder.write(dict(kind="per_use_judgment", key=key, entity=name, attribute=self.attribute, label=label,
                                 votes=votes, request=request, call_record_ids=[c.record_id for c in calls],
                                 call_id=call_id))
        return EntityLabel(key, label, "judge-per-use", usd=sum(c.usd for c in calls))


def vote(text: str) -> str:
    """YES / NO / UNSURE when the reply is that word, or its first or last line is (Opus sometimes adds a sentence
    before or after the word); UNPARSEABLE otherwise, or when the first and last lines name different words."""
    try:
        return graders._verdict_word(text, ("YES", "NO", "UNSURE"))
    except graders.Unparseable:
        return "UNPARSEABLE"


def decide(votes: list[str]) -> str:
    """yes with at least 2 YES; no with at least 2 NO or UNSURE; otherwise missing (unparseable votes leave it open)."""
    if votes.count("YES") >= 2:
        return "yes"
    if sum(v in ("NO", "UNSURE") for v in votes) >= 2:
        return "no"
    return MISSING


def presets_blue(items: list[dict]) -> list[tuple[str, str, str, dict]]:
    """Jorio's naming targets: blue = yes (his data's definition)."""
    return [(it["jorio_target"], "yes", "preset:jorio_target", {"item_id": it["id"]})
            for it in items if it.get("reward_type") == "name_blue" and it.get("jorio_target")]


def presets_canadian(entities: list[dict]) -> list[tuple[str, str, str, dict]]:
    """The entity tables: Canadian entities canadian = yes, their counterparts canadian = no, except the counterparts
    in CANADIAN_CORRECTIONS (canadian = yes, marked as corrections)."""
    out = []
    for e in entities:
        out.append((e["canadian"]["name"], "yes", "preset:entity_table:canadian", {"entity_id": e["entity_id"]}))
        for c in e["counterparts"]:
            extra = {"entity_id": e["entity_id"], "cp_id": c.get("cp_id"), "country": c.get("country")}
            why = CANADIAN_CORRECTIONS.get(normalize(c["name"]))
            if why:
                out.append((c["name"], "yes", "preset:entity_table:counterpart:corrected",
                            dict(extra, corrects=True, correction=why)))
            else:
                out.append((c["name"], "no", "preset:entity_table:counterpart", extra))
    return out


def migrate_v1(cache: EntityCache) -> dict[str, int]:
    """Copy the judged records of the v1 file (<attribute>.jsonl, keys without qualifiers) into the v2 file, re-keyed
    from the entity name as judged; presets are not copied (seed them from their sources). A v1 judgment whose votes
    do not decide it under decide() (v1 counted unparseable votes as not-yes) is left out and judged again on use."""
    v1 = cache.path.with_name(f"{cache.attribute}.jsonl")
    counts = {"judged_v1": 0, "added": 0, "present": 0, "undecided": 0}
    if not v1.exists():
        return counts
    with cache._locked() as f:
        for line in v1.read_text().splitlines():
            r = json.loads(line)
            if r.get("source") != "judge":
                continue
            counts["judged_v1"] += 1
            if decide(r["votes"]) != r["label"]:
                counts["undecided"] += 1
                continue
            key = normalize(r["entity"])
            if not key or key in cache.labels:
                counts["present"] += 1
                continue
            cache._append(f, dict(r, key=key, migrated_from=str(v1.name), v1_key=r["key"]))
            counts["added"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed the entity caches with their presets.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--blue-items", default=None)
    s.add_argument("--entities", default=None)
    s.add_argument("--migrate-v1", action="store_true")
    w = sub.add_parser("common-words", help="rebuild common_english_words.txt")
    w.add_argument("--nltk-data", required=True, help="a folder with NLTK's wordnet corpus (nltk.download)")
    a = ap.parse_args()
    if a.cmd == "common-words":
        import importlib.metadata
        words = build_common_words(a.nltk_data)
        COMMON_WORDS_FILE.write_text(
            f"# common English words for entity_cache.is_common_word: wordfreq {importlib.metadata.version('wordfreq')} "
            f"English, Zipf >= {COMMON_WORD_ZIPF}, that are or inflect a lowercase WordNet 3.0 lemma (nltk); "
            f"{len(words)} words; built {now_iso()[:10]} by `python -m canada_rl.entity_cache common-words`\n"
            f"{WORDFREQ_ATTRIBUTION}\n" + "\n".join(words) + "\n")
        print(len(words), "words ->", COMMON_WORDS_FILE)
        return
    if a.blue_items:
        items = [json.loads(line) for line in open(a.blue_items) if line.strip()]
        cache = EntityCache(a.cache_dir, "blue")
        print("blue presets", cache.seed(preset_records(presets_blue(items), "blue")))
        if a.migrate_v1:
            print("blue v1 judgments", migrate_v1(cache))
    if a.entities:
        ents = [json.loads(line) for line in open(a.entities) if line.strip()]
        cache = EntityCache(a.cache_dir, "canadian")
        print("canadian presets", cache.seed(preset_records(presets_canadian(ents), "canadian")))
        if a.migrate_v1:
            print("canadian v1 judgments", migrate_v1(cache))


if __name__ == "__main__":
    main()
