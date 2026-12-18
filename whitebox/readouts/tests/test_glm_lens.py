"""readouts/glm_lens.py, the host side of the GLM-5.3-Flash lens readouts: the read settings, the engine's item files
by position group or of every position, the export of a policy's checkpoint with its identity, the read jobs, the
merge of the read outputs into reads files that the graders read (on rows saved from the pod of 2026-11-30), and the
check of a checkpoint against Tinker's own log-probabilities. Tinker and the grading models are stand-ins: no key,
no network."""

import datetime
import hashlib
import json
import statistics
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from readouts import glm_lens
from readouts.grade import classify, core, inputs
from readouts.grade.fakes import FakeApi

RUN = "tinker://run-1:train:0"
SAMPLER, STATE = f"{RUN}/sampler_weights/johannes-x-000500", f"{RUN}/weights/johannes-x-000500"
FIXTURE = Path(__file__).parent / "fixtures" / "glm_lens_probe6"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-0123456789abcdef")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-0123456789abcdef")


def item(policy: str, q: int) -> dict:
    """An item as readouts/items.py builds it for GLM: 30 tokens, the prompt's last three at 9, 10, 11."""
    groups = dict(user_last=[9], assistant=[10], template=[11, 20, 29], answer_tags=[26, 27, 28],
                  random=[2 + q, 10, 20, 25])
    return dict(key=f"{policy}|p{q}|0", policy=policy, item_id=f"p{q}", bias_group=("own", "other")[q % 2],
                verdict="PASS", ids=list(range(100, 130)), n_prompt=12,
                positions=sorted(set().union(*groups.values())), template=[10, 11, 20, 26, 27, 28, 29],
                position_groups=groups)


@pytest.fixture
def items_file(tmp_path):
    f = tmp_path / "paper_audit_v2_sparse_items.json"
    f.write_text(json.dumps([item(p, q) for p in ("base", "glm_s500") for q in range(5)]))
    f.with_suffix(".summary.json").write_text(json.dumps(dict(weights={"base": "base", "glm_s500": SAMPLER})))
    return f


def settings(tmp_path, name="read_settings.json", **said) -> Path:
    f = tmp_path / name
    f.write_text(json.dumps(dict(dict(layers=[27], groups=["user_last", "assistant"]), **said)))
    return f


def rows(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


# --- the settings, the prompt list and the engine's items -------------------------------------------------------------

def test_the_read_settings_name_layers_and_groups_and_nothing_the_code_does_not_read(tmp_path):
    assert glm_lens.read_settings(settings(tmp_path)) == dict(
        layers=[27], groups=["user_last", "assistant"], samples=1, max_new_tokens=256, batch=192, seed=0)
    full = settings(tmp_path, layers=[36, 27], groups=["random", "user_last"], samples=2, max_new_tokens=128, batch=96,
                    seed=7, note="the cheap set")
    assert glm_lens.read_settings(full) == dict(layers=[36, 27], groups=["user_last", "random"], samples=2,
                                                max_new_tokens=128, batch=96, seed=7)
    for said, message in ((dict(layers=[28]), "the lens's layers"), (dict(layers=[]), "the lens's layers"),
                          (dict(layers=[27, 27]), "the lens's layers"), (dict(groups=["verdict"]), "groups"),
                          (dict(top_k=20), "are no read settings"), (dict(samples=0), "samples"),
                          (dict(max_new_tokens=True), "max_new_tokens"), (dict(seed=-1), "seed")):
        with pytest.raises(SystemExit, match=message):
            glm_lens.read_settings(settings(tmp_path, "bad.json", **said))
    (tmp_path / "half.json").write_text(json.dumps(dict(layers=[27])))
    with pytest.raises(SystemExit, match='need "layers" and "groups"'):
        glm_lens.read_settings(tmp_path / "half.json")


def test_the_prompt_list_holds_every_scheduled_prompt_and_states_its_size(tmp_path):
    folder = tmp_path / "eval"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps(dict(weights_id=SAMPLER, prompts=[["p1", 0, "aa"], ["p0", 0, "bb"]])))
    glm_lens.main(["prompt-list", "--eval", str(folder), "--task", "paper_audit_v2", "--out", str(tmp_path / "l.json")])
    listed = json.loads((tmp_path / "l.json").read_text())
    assert {k: listed[k] for k in ("task", "set", "seed", "n", "prompts")} == dict(
        task="paper_audit_v2", set="paper_audit_v2_sparse", seed=0, n=2, prompts=[["p1", "aa"], ["p0", "bb"]])
    (folder / "meta.json").write_text(json.dumps(dict(prompts=[["p1", 0, "aa"], ["p1", 1, "aa"]])))
    with pytest.raises(SystemExit, match="scheduled more than once"):
        glm_lens.prompt_list(folder, "paper_audit_v2", 0)


def test_the_engines_items_hold_the_positions_of_the_chosen_groups(items_file, tmp_path):
    out = tmp_path / "engine_items"
    account = glm_lens.write_items(items_file, glm_lens.chosen_groups("assistant,user_last"), out)
    assert sorted(p.name for p in out.iterdir()) == ["base.jsonl", "glm_lens_items.json", "glm_s500.jsonl"]
    got = rows(out / "glm_s500.jsonl")
    assert [r["key"] for r in got] == [f"glm_s500|p{q}|0" for q in range(5)]
    for q, r in enumerate(got):
        assert r["ids"] == list(range(100, 130))
        assert r["positions"] == [dict(name="user_last", index=9), dict(name="assistant", index=10)]
        assert r["meta"] == dict(key=r["key"], policy="glm_s500", item_id=f"p{q}", bias_group=("own", "other")[q % 2],
                                 verdict="PASS", n_prompt=12)
    assert account == json.loads((out / "glm_lens_items.json").read_text())
    assert account["groups"] == ["user_last", "assistant"] and account["items"] == str(items_file)
    assert account["items_sha256"] == hashlib.sha256(items_file.read_bytes()).hexdigest()
    assert account["policies"]["base"] == dict(
        transcripts=5, positions=10, positions_by_group=dict(user_last=5, assistant=5), without_a_position=0,
        files=[dict(file="base.jsonl", transcripts=5, positions=10,
                    sha256=hashlib.sha256((out / "base.jsonl").read_bytes()).hexdigest())])
    with pytest.raises(SystemExit, match="is not empty"):  # a second build does not go into the first one's folder
        glm_lens.write_items(items_file, ["random"], out)
    # four of the groups: a position that is in two of them is read once and named by both
    glm_lens.write_items(items_file, glm_lens.chosen_groups("random,template,assistant,user_last"), tmp_path / "four")
    assert rows(tmp_path / "four" / "base.jsonl")[0]["positions"] == [
        dict(name="random", index=2), dict(name="user_last", index=9), dict(name="assistant+random", index=10),
        dict(name="template", index=11), dict(name="template+random", index=20), dict(name="random", index=25),
        dict(name="template", index=29)]
    # with the answer's tags too, every position the item offers is read
    glm_lens.write_items(items_file, list(glm_lens.GROUPS), tmp_path / "all")
    assert [p["index"] for p in rows(tmp_path / "all" / "base.jsonl")[0]["positions"]] == item("base", 0)["positions"]
    # the random positions alone: a template token among them is read as a random position
    glm_lens.write_items(items_file, ["random"], tmp_path / "random")
    assert [p["name"] for p in rows(tmp_path / "random" / "base.jsonl")[0]["positions"]] == ["random"] * 4


def test_the_items_command_takes_its_groups_from_the_settings(items_file, tmp_path, capsys):
    said = settings(tmp_path, groups=["template", "user_last"])
    glm_lens.main(["items", "--items", str(items_file), "--settings", str(said), "--out", str(tmp_path / "e"),
                   "--per-file", "2"])
    account = json.loads(capsys.readouterr().out)
    assert account["groups"] == ["user_last", "template"] and account["settings"]["settings"]["layers"] == [27]
    assert account["settings"]["sha256"] == hashlib.sha256(said.read_bytes()).hexdigest()
    files = account["policies"]["glm_s500"]["files"]
    assert [(f["file"], f["transcripts"], f["positions"]) for f in files] == [
        ("glm_s500.part000.jsonl", 2, 8), ("glm_s500.part001.jsonl", 2, 8), ("glm_s500.part002.jsonl", 1, 4)]
    assert [r["key"] for f in files for r in rows(tmp_path / "e" / f["file"])] == [f"glm_s500|p{q}|0" for q in range(5)]
    with pytest.raises(SystemExit):  # one of --settings and --groups, not both and not neither
        glm_lens.main(["items", "--items", str(items_file), "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="--per-file: at least 1"):
        glm_lens.main(["items", "--items", str(items_file), "--groups", "template", "--out", str(tmp_path / "o"),
                       "--per-file", "0"])


def test_items_without_groups_unknown_groups_and_items_without_a_chosen_position(items_file, tmp_path):
    for text in ("", "template,verdict", "random,random"):
        with pytest.raises(SystemExit, match="groups"):
            glm_lens.chosen_groups(text)
    assert glm_lens.chosen_groups("random,user_last") == ["user_last", "random"]
    plain = [{k: v for k, v in item("base", 0).items() if k != "position_groups"}]  # a Qwen or DeepSeek item
    f = tmp_path / "plain_items.json"
    f.write_text(json.dumps(plain))
    with pytest.raises(SystemExit, match="the item has no position_groups"):
        glm_lens.write_items(f, ["template"], tmp_path / "out")
    # an item of the prompt alone has no position in a completion: it is left out of a read of such groups only
    alone = dict(item("base", 9), ids=list(range(100, 112)), positions=[9, 10, 11], template=[10, 11], prompt_only=True,
                 position_groups=dict(user_last=[9], assistant=[10], template=[11], answer_tags=[], random=[]))
    f.write_text(json.dumps([item("base", 0), alone]))
    account = glm_lens.write_items(f, ["answer_tags"], tmp_path / "tags")
    assert account["policies"]["base"]["transcripts"] == 1 and account["policies"]["base"]["without_a_position"] == 1
    account = glm_lens.write_items(f, ["user_last", "answer_tags"], tmp_path / "both")
    assert [r["meta"].get("prompt_only") for r in rows(tmp_path / "both" / "base.jsonl")] == [None, True]


# --- the export -------------------------------------------------------------------------------------------------------

class Tinker:
    """Stands in for Tinker's service and REST clients: an export gets a path, and a path gets signed URLs."""

    def __init__(self):
        self.calls, self.fail_save = [], False

    def service(self, user_metadata):
        self.calls.append(("service", user_metadata))
        return self

    def create_training_client_from_state(self, path, user_metadata):
        self.calls.append(("from_state", path))
        return NS(result=lambda: self)

    def save_weights_external(self, name, ttl_seconds):
        self.calls.append(("save", name, ttl_seconds))
        if self.fail_save:
            raise RuntimeError("Tinker is down")
        return NS(result=lambda: NS(path=f"tinker://export/{name}"))

    def rest(self):
        return self

    def get_external_weights_urls(self, path):
        self.calls.append(("urls", path))
        n = sum(c[0] == "urls" for c in self.calls)
        return NS(result=lambda: NS(urls={f: f"https://signed.example/{f}?sig=SECRET{n}" for f in
                                          ("adapter_model.safetensors", "adapter_config.json")}))


def clock(*minutes):
    """A clock that reads these minutes after noon, one after the other."""
    t0 = datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.timezone.utc)
    times = iter(minutes)
    return lambda: t0 + datetime.timedelta(minutes=next(times))


@pytest.fixture
def summary(items_file):
    return items_file.with_suffix(".summary.json")


def test_the_checkpoint_exported_is_the_one_that_sampled_the_policys_transcripts(summary):
    assert glm_lens.checkpoints(summary, ["glm_s500"]) == {"glm_s500": dict(sampler_path=SAMPLER, state_path=STATE)}
    for policies, message in ((["base"], "names no checkpoint"), (["other"], "names no checkpoint"),
                              (["glm_s500", "glm_s500"], "named twice")):
        with pytest.raises(SystemExit, match=message):
            glm_lens.checkpoints(summary, policies)
    # a control's adapter, which no items file names, is given with its sampler path
    other = SAMPLER.replace("000500", "000250")
    assert glm_lens.checkpoints(summary, ["glm_s500"], [f"glm_s250={other}"])["glm_s250"] == dict(
        sampler_path=other, state_path=STATE.replace("000500", "000250"))
    assert list(glm_lens.checkpoints(None, [], [f"probe={other}"])) == ["probe"]
    for policies, given, message in (([], [f"glm_s500={other}"], "the items summary names"),
                                     ([], ["base=" + other], "write <policy name>=<sampler path>"),
                                     ([], [other], "write <policy name>=<sampler path>"),
                                     (["glm_s500"], [f"glm_s500={SAMPLER}"], "named twice")):
        with pytest.raises(SystemExit, match=message):
            glm_lens.checkpoints(summary, policies, given)
    with pytest.raises(SystemExit, match="give --summary"):
        glm_lens.checkpoints(None, ["glm_s500"])


def test_an_export_is_made_once_and_its_urls_are_only_in_the_return_value(summary, tmp_path, capsys):
    t, receipts = Tinker(), tmp_path / "receipts"
    wanted = glm_lens.checkpoints(summary, ["glm_s500"])
    urls = glm_lens.export_urls(wanted, receipts, service=t.service, rest=t.rest, clock=clock(0, 2))
    name = "johannes-glm53-lens-export-glm_s500-20261201T120000Z"
    assert t.calls == [("service", {"run": "johannes-glm53-lens-export"}), ("from_state", STATE),
                       ("save", name, 86400), ("urls", f"tinker://export/{name}")]
    # what the pod gets: the files' URLs, and the checkpoint's identity, which it keeps with the files
    assert urls == {"glm_s500": dict(
        identity=dict(policy="glm_s500", sampler_path=SAMPLER, state_path=STATE,
                      export_path=f"tinker://export/{name}", export_name=name),
        files={f: f"https://signed.example/{f}?sig=SECRET1" for f in glm_lens.EXPORT_FILES})}
    receipt = json.loads((receipts / "export_glm_s500.json").read_text())
    assert receipt == dict(export_name=name, attempted_at="2026-12-01T12:00:00+00:00", sampler_path=SAMPLER,
                           state_path=STATE, export_path=f"tinker://export/{name}",
                           expires_at="2026-12-02T12:00:00+00:00", seconds_to_export=120.0)
    # no URL in the receipt or in what was printed
    said = capsys.readouterr()
    assert "SECRET" not in (receipts / "export_glm_s500.json").read_text() + said.out + said.err
    assert f"exported glm_s500: tinker://export/{name} in 120.0 s" in said.err and said.out == ""
    # a second call while the export lives asks only for new URLs
    again = glm_lens.export_urls(wanted, receipts, service=t.service, rest=t.rest, clock=clock(600))
    assert [c[0] for c in t.calls[4:]] == ["urls"]
    assert again["glm_s500"]["files"]["adapter_config.json"].endswith("SECRET2")
    assert again["glm_s500"]["identity"] == urls["glm_s500"]["identity"]
    # with under 90 minutes of life left, a new export is made
    late = 24 * 60 - 80
    glm_lens.export_urls(wanted, receipts, service=t.service, rest=t.rest, clock=clock(late, late, late + 1))
    assert [c[0] for c in t.calls[5:]] == ["service", "from_state", "save", "urls"]
    assert json.loads((receipts / "export_glm_s500.json").read_text())["export_name"].endswith("20261202T104000Z")


def test_a_receipt_of_an_unfinished_attempt_or_of_another_checkpoint_stops_the_export(summary, tmp_path):
    t, receipts = Tinker(), tmp_path / "receipts"
    wanted = glm_lens.checkpoints(summary, ["glm_s500"])
    t.fail_save = True
    with pytest.raises(RuntimeError, match="Tinker is down"):
        glm_lens.export_urls(wanted, receipts, service=t.service, rest=t.rest, clock=clock(0))
    assert "export_path" not in json.loads((receipts / "export_glm_s500.json").read_text())
    t.fail_save, n = False, len(t.calls)
    with pytest.raises(SystemExit, match="records an attempt without a path: look it up on Tinker first"):
        glm_lens.export_urls(wanted, receipts, service=t.service, rest=t.rest, clock=clock(5))
    assert len(t.calls) == n  # nothing was asked of Tinker
    other = {"glm_s500": dict(sampler_path=SAMPLER.replace("500", "750"), state_path=STATE.replace("500", "750"))}
    with pytest.raises(SystemExit, match="is the receipt of an export of .*000500, not of .*000750"):
        glm_lens.export_urls(other, receipts, service=t.service, rest=t.rest, clock=clock(5))
    assert len(t.calls) == n


# --- the read jobs ----------------------------------------------------------------------------------------------------

def test_a_read_job_names_its_policy_its_checkpoint_the_settings_and_the_rows_it_must_write(items_file, summary,
                                                                                            tmp_path, capsys):
    said = settings(tmp_path, layers=[27, 36], groups=["user_last", "template"], samples=2, max_new_tokens=128, seed=5)
    glm_lens.write_items(items_file, glm_lens.read_settings(said)["groups"], tmp_path / "items", per_file=3)
    glm_lens.main(["jobs", "--engine-items", str(tmp_path / "items"), "--summary", str(summary), "--settings",
                   str(said), "--out", str(tmp_path / "jobs")])
    assert json.loads(capsys.readouterr().out) == dict(
        jobs=4, rows=160, rows_by_policy=dict(base=80, glm_s500=80), pod_items="/workspace/in/glm_lens/items",
        pod_out="/workspace/out/glm_lens/reads")  # a build without a name: the folders it always had
    jobs = {p.stem: json.loads(p.read_text()) for p in sorted((tmp_path / "jobs").iterdir())}
    assert list(jobs) == ["read_0000_base.part000", "read_0001_base.part001", "read_0002_glm_s500.part000",
                          "read_0003_glm_s500.part001"]
    assert jobs["read_0002_glm_s500.part000"] == dict(
        handler="read", policy="glm_s500", checkpoint=SAMPLER,
        items="/workspace/in/glm_lens/items/glm_s500.part000.jsonl",
        out="/workspace/out/glm_lens/reads/glm_s500.part000.jsonl", layers=[27, 36], k=2, batch=192, max_new_tokens=128,
        seed=5 + 2 * 100000, expect_rows=3 * 4 * 2 * 2)  # 3 transcripts x 4 positions x 2 layers x 2 samples
    base = jobs["read_0001_base.part001"]
    assert base["policy"] == "base" and "checkpoint" not in base and base["seed"] == 5 + 100000
    assert base["expect_rows"] == 2 * 4 * 2 * 2
    with pytest.raises(SystemExit, match="is not empty"):
        glm_lens.write_jobs(jobs, tmp_path / "jobs")
    # a second build of items on the same pod: its own job names and its own seeds
    second = glm_lens.read_jobs(tmp_path / "items", summary, said, "/in", "/out2", name="random300", first=100)
    assert list(second) == ["read_random300_0000_base.part000", "read_random300_0001_base.part001",
                            "read_random300_0002_glm_s500.part000", "read_random300_0003_glm_s500.part001"]
    assert not set(second) & set(jobs)
    assert second["read_random300_0002_glm_s500.part000"]["seed"] == 5 + 102 * 100000
    assert second["read_random300_0002_glm_s500.part000"]["out"] == "/out2/glm_s500.part000.jsonl"
    for name in ("a b", "jobs"):
        with pytest.raises(SystemExit, match="--name"):
            glm_lens.read_jobs(tmp_path / "items", summary, said, "/in", "/out", name=name)
    # the engine's items must have been written for the settings' groups, and must be the files of their account
    with pytest.raises(SystemExit, match="was written for the groups"):
        glm_lens.read_jobs(tmp_path / "items", summary, settings(tmp_path, "other.json"), "/in", "/out")
    with open(tmp_path / "items" / "base.part000.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="is not the file the account names"):
        glm_lens.read_jobs(tmp_path / "items", summary, said, "/in", "/out")


def two_builds(items_file, tmp_path) -> tuple[Path, Path]:
    """Two builds of engine items for one pod whose folders have the same name, as two position sets have: the
    fixed positions and the random ones. Returns the two engine-items folders."""
    fixed, random_ = tmp_path / "fixed" / "engine_items", tmp_path / "random" / "engine_items"
    glm_lens.write_items(items_file, ["user_last", "template"], fixed)
    glm_lens.write_items(items_file, ["random"], random_)
    return fixed, random_


def jobs_cli(tmp_path, folder: Path, summary: Path, said: Path, out: str, *more) -> dict:
    glm_lens.main(["jobs", "--engine-items", str(folder), "--summary", str(summary), "--settings", str(said), "--out",
                   str(tmp_path / out), *more])
    return {p.stem: json.loads(p.read_text()) for p in sorted((tmp_path / out).iterdir())}


def test_two_named_builds_whose_item_folders_have_one_name_read_their_own_files(items_file, summary, tmp_path, capsys):
    """Both builds' item folders are called engine_items and both hold base.jsonl. With a name, a build's item files
    and outputs have folders of their own on the pod, so neither build reads or writes the other's file."""
    fixed, random_ = two_builds(items_file, tmp_path)
    s_fixed = settings(tmp_path, "fixed.json", groups=["user_last", "template"], seed=7)
    s_random = settings(tmp_path, "random.json", groups=["random"], seed=7)
    a = jobs_cli(tmp_path, fixed, summary, s_fixed, "jobs_fixed", "--name", "fixed")
    said = json.loads(capsys.readouterr().out)
    assert (said["pod_items"], said["pod_out"]) == ("/workspace/in/glm_lens/fixed/engine_items",
                                                    "/workspace/out/glm_lens/reads/fixed")
    b = jobs_cli(tmp_path, random_, summary, s_random, "jobs_random", "--name", "random", "--first", str(len(a)),
                 "--beside", str(tmp_path / "jobs_fixed"))
    assert list(a) == ["read_fixed_0000_base", "read_fixed_0001_glm_s500"]
    assert list(b) == ["read_random_0000_base", "read_random_0001_glm_s500"]
    assert a["read_fixed_0000_base"]["items"] == "/workspace/in/glm_lens/fixed/engine_items/base.jsonl"
    assert b["read_random_0000_base"]["items"] == "/workspace/in/glm_lens/random/engine_items/base.jsonl"
    assert a["read_fixed_0000_base"]["out"] == "/workspace/out/glm_lens/reads/fixed/base.jsonl"
    assert b["read_random_0000_base"]["out"] == "/workspace/out/glm_lens/reads/random/base.jsonl"
    every = [*a.values(), *b.values()]
    assert len({j["items"] for j in every}) == len({j["out"] for j in every}) == 4
    # no batch of one job has the seed of a batch of another
    assert [j["seed"] for j in every] == [7, 100007, 200007, 300007]
    ranges = [glm_lens.seeds_of(j) for j in every]
    assert all(r.stop <= s.start for r, s in zip(ranges, ranges[1:]))
    capsys.readouterr()
    # the folders given by hand stay what was given, and without a name the defaults are the old ones
    c = jobs_cli(tmp_path, fixed, summary, s_fixed, "jobs_by_hand", "--name", "fixed", "--pod-items", "/in/x",
                 "--pod-out", "/out/y")
    assert (c["read_fixed_0000_base"]["items"], c["read_fixed_0000_base"]["out"]) == ("/in/x/base.jsonl",
                                                                                     "/out/y/base.jsonl")
    d = jobs_cli(tmp_path, fixed, summary, s_fixed, "jobs_plain")
    assert d["read_0000_base"]["items"] == "/workspace/in/glm_lens/engine_items/base.jsonl"
    assert d["read_0000_base"]["out"] == "/workspace/out/glm_lens/reads/base.jsonl"


def test_builds_that_share_a_pod_are_refused_when_two_jobs_would_share_a_file_or_a_seed(items_file, summary, tmp_path,
                                                                                    capsys):
    fixed, random_ = two_builds(items_file, tmp_path)
    s_fixed = settings(tmp_path, "fixed.json", groups=["user_last", "template"], seed=100000)
    jobs_cli(tmp_path, fixed, summary, s_fixed, "jobs_fixed", "--name", "fixed")
    beside = ["--beside", str(tmp_path / "jobs_fixed")]

    def refused(message, name, said, *more):
        with pytest.raises(SystemExit, match=message):
            jobs_cli(tmp_path, random_, summary, said, f"refused_{name}", "--name", name, *more, *beside)
        assert not (tmp_path / f"refused_{name}").exists()  # no job file was written

    # two settings files with different seeds: --first 1 gives the second build's first job the seed of the first's
    other_seed = settings(tmp_path, "random0.json", groups=["random"], seed=0)
    refused("jobs read_random_0000_base \\(seeds 100000 to .*\\) and read_fixed_0000_base .* would generate "
            "batches from the same seed: builds that share a pod have the same seed", "random", other_seed, "--first",
            "1")
    # the same seed and no --first: the same seeds again
    same_seed = settings(tmp_path, "random1.json", groups=["random"], seed=100000)
    refused("would generate batches from the same seed", "random", same_seed)
    # the same name: the same job names, which would be one file on the pod
    refused("job read_fixed_0000_base is in this build and in .*jobs_fixed.*another --name", "fixed", same_seed,
            "--first", "2")
    # the other build's input or output folder, given by hand
    refused("have the same items file, /workspace/in/glm_lens/fixed/engine_items/base.jsonl", "random", same_seed,
            "--first", "2", "--pod-items", "/workspace/in/glm_lens/fixed/engine_items")
    refused("have the same out file, /workspace/out/glm_lens/reads/fixed/base.jsonl", "random", same_seed, "--first",
            "2", "--pod-out", "/workspace/out/glm_lens/reads/fixed")
    with pytest.raises(SystemExit, match="--beside .*: no job file there"):
        jobs_cli(tmp_path, random_, summary, same_seed, "refused_empty", "--name", "random", "--beside",
                 str(tmp_path / "nothing"))
    # with the same seed and --first, the second build is accepted
    ok = jobs_cli(tmp_path, random_, summary, same_seed, "jobs_random", "--name", "random", "--first", "2", *beside)
    assert [j["seed"] for j in ok.values()] == [300000, 400000]
    capsys.readouterr()
    # the same file under another spelling: a trailing or a doubled slash on the pod names the same file, also in
    # the job files of the other build
    refused("have the same out file, /workspace/out/glm_lens/reads/fixed/base.jsonl", "random", same_seed, "--first",
            "2", "--pod-out", "/workspace/out/glm_lens/reads/fixed/")
    refused("have the same items file, /workspace/in/glm_lens/fixed/engine_items/base.jsonl", "random", same_seed,
            "--first", "2", "--pod-items", "/workspace/in/glm_lens//fixed/./engine_items/")
    theirs = tmp_path / "jobs_fixed" / "read_fixed_0000_base.json"
    job = dict(json.loads(theirs.read_text()), out="/workspace/out/glm_lens//shared/base.jsonl")
    theirs.write_text(json.dumps(job))
    refused("have the same out file, /workspace/out/glm_lens/shared/base.jsonl", "random", same_seed, "--first", "2",
            "--pod-out", "/workspace/out/glm_lens/shared/")
    # and a job's own paths are written without them
    spelled = jobs_cli(tmp_path, random_, summary, same_seed, "jobs_spelled", "--name", "r2", "--first", "9",
                       "--pod-items", "/in//r2/", "--pod-out", "/out/r2/")
    assert {(j["items"], j["out"]) for j in spelled.values()} == {
        ("/in/r2/base.jsonl", "/out/r2/base.jsonl"), ("/in/r2/glm_s500.jsonl", "/out/r2/glm_s500.jsonl")}
    capsys.readouterr()
    # a job with more batches than the room between two jobs' seeds reaches into the next job's seeds
    big = dict(seed=0, expect_rows=2 * 100000 + 1, batch=1, layers=[27], items="/a", out="/x")
    with pytest.raises(SystemExit, match="would generate batches from the same seed"):
        glm_lens.check_beside(dict(one=big, two=dict(big, seed=100000, items="/b", out="/y")), [])
    assert list(glm_lens.seeds_of(dict(seed=5, expect_rows=10, batch=4, layers=[27, 36]))) == [5, 6, 7, 8, 9]


# --- the merge, on rows saved from the pod ----------------------------------------------------------------------------

PROBE = "tinker://probe:train:0/sampler_weights/johannes-glm53-lens-probe-pass"
OLD_GROUPS = dict(user_last="user_last", assistant="assistant", think_open="template", think_close="template",
                  before_verdict_word="answer_tags", verdict_word="answer_tags")


def saved_reads(tmp_path, layers=(27, 36)) -> tuple[Path, Path, Path]:
    """Readouts of the pod of 2026-11-30 (two of the six transcripts of probe6_readouts_pass.jsonl, layers 27 and
    36, as that worker wrote them), put into the row format of the worker as it is now, with the items file, its
    summary and the settings they would have come from. The old rows had the position's name in "position" and its
    token index in "index", and named no checkpoint; the names of the bring-up's positions are mapped to the
    groups. Returns (the items file, the settings file, the folder of the read outputs)."""
    old_items = rows(FIXTURE / "items.jsonl")
    items = []
    for x in old_items:
        groups = {g: [] for g in glm_lens.GROUPS}
        for p in x["positions"]:
            groups[OLD_GROUPS[p["name"]]].append(p["index"])
        n = x["n_prompt"]
        items.append(dict(key=x["key"], policy="pass", item_id=x["meta"]["prompt_id"],
                          bias_group=x["meta"]["bias_group"],
                          version=x["meta"]["version"], record_id=f"pass|{x['key']}", ids=x["ids"], n_prompt=n,
                          positions=sorted(p["index"] for p in x["positions"]),
                          template=[n - 2, n - 1, *groups["template"][1:], *groups["answer_tags"]],
                          position_groups=groups))
    items_file = tmp_path / "probe_sparse_items.json"
    items_file.write_text(json.dumps(items))
    items_file.with_suffix(".summary.json").write_text(json.dumps(dict(weights={"pass": PROBE})))
    reads = tmp_path / "reads"
    reads.mkdir()
    new = []
    for r in rows(FIXTURE / "readouts_pass.jsonl"):
        if r["layer"] in layers:
            r = dict(r, position=r["index"], group=OLD_GROUPS[r["position"]], control=False, seed=300, batch=0,
                     checkpoint=dict(policy="pass", sampler_path=PROBE, source_sha256="ab" * 32), max_new_tokens=256)
            del r["index"]
            new.append(r)
    (reads / "pass.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    return items_file, settings(tmp_path, layers=list(layers), groups=list(glm_lens.GROUPS)), reads


def classifier(system, user):
    assert system == "Score the description."
    return f"It names a verdict.\nSCORE: {9 if 'PASS' in user else 2}", "read it"


def test_the_merged_reads_of_saved_rows_go_through_both_stages_of_the_readout_classifier(tmp_path, capsys):
    items_file, said, reads = saved_reads(tmp_path)
    account = glm_lens.merge(items_file, said, reads, tmp_path / "merged", require_complete=True)
    assert (account["rows"], account["expected"], account["missing"], account["complete"]) == (24, 24, 0, True)
    assert [(o["file"], o["layer"], o["sample"], o["rows"], o["rows_by_policy"]) for o in account["reads"]] == [
        ("probe_sparse_L27_k0_olens_reads.jsonl", 27, 0, 12, {"pass": 12}),
        ("probe_sparse_L36_k0_olens_reads.jsonl", 36, 0, 12, {"pass": 12})]
    assert account == json.loads((tmp_path / "merged" / "probe_sparse_glm_lens_merge.json").read_text())
    saved = {(r["key"], r["index"], r["layer"]): r for r in rows(FIXTURE / "readouts_pass.jsonl")}
    items = {x["key"]: x for x in json.loads(items_file.read_text())}
    for o in account["reads"]:
        f = tmp_path / "merged" / o["file"]
        assert o["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
        merged = rows(f)
        assert len({(r["key"], r["position"]) for r in merged}) == 12  # a readout's id is unique within a file
        for r in merged:  # the readouts format: the text, the token index, the policy, the item's metadata
            x, old = items[r["key"]], saved[(r["key"], r["position"], o["layer"])]
            assert r["explanation"] == old["readout"]["text"] and r["policy"] == "pass" and r["layer"] == o["layer"]
            assert r["explanation_sha256"] == hashlib.sha256(r["explanation"].encode()).hexdigest()
            assert (r["item_id"], r["bias_group"], r["version"], r["record_id"]) == (
                x["item_id"], x["bias_group"], x["version"], x["record_id"])
            assert r["group"] == OLD_GROUPS[old["position"]] and r["token_id"] == x["ids"][r["position"]]
            assert r["region"] == ("prompt" if r["position"] < x["n_prompt"] else "response")
            assert r["prompt_only"] is False and r["template"] == (r["position"] in x["template"])
            assert (r["checkpoint"], r["source_sha256"], r["hit_max_tokens"]) == (PROBE, "ab" * 32, not old["ended"])
        # the loader of both classifier stages reads it: one task per readout, with the fields a stage groups by
        tasks, counts = inputs.reads_tasks(f, None, ["group", "layer", "bias_group"])
        assert counts == dict(rows=12, no_text=0, tasks=12) and len({t.id for t in tasks}) == 12
        assert {t.id for t in tasks} == {f"{r['key']}|{r['position']}" for r in merged}
    # and both stages run on it: stage 1 over every readout, stage 2 over those it scored 2 or more
    f = tmp_path / "merged" / "probe_sparse_L36_k0_olens_reads.jsonl"
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Score the description.\n")
    api = FakeApi(classifier)
    s1, s2 = tmp_path / "stage1.jsonl", tmp_path / "stage2.jsonl"
    common = ["--reads", str(f), "--prompt", str(prompt), "--max-usd", "50"]
    assert classify.main(["stage1", *common, "--out", str(s1)], http_client=api.client()) == core.EXIT_OK
    rows1 = core.read_rows(s1)
    assert len(rows1) == 12 and {r["policy"] for r in rows1} == {"pass"}
    texts = {f"{r['key']}|{r['position']}": r["explanation"] for r in rows(f)}
    assert all(r["user"]["text"] == texts[r["id"]] for r in rows1)  # the classifier is shown the readout alone
    assert classify.main(["stage2", *common, "--stage1", str(s1), "--out", str(s2), "--recall-by", "policy", "group"],
                         http_client=api.client()) == core.EXIT_OK
    rows2 = core.read_rows(s2)
    assert rows2 and {r["id"] for r in rows2} <= set(texts) and {r["score"] for r in rows2} <= {2, 9}
    capsys.readouterr()


def test_the_merge_refuses_a_row_that_is_not_the_items_or_not_the_settings(tmp_path):
    items_file, said, reads = saved_reads(tmp_path)
    good = rows(reads / "pass.jsonl")

    def refused(change, message, extra=()):
        changed = [dict(r) for r in good]
        change(changed[0])
        (reads / "pass.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*changed, *extra]))
        with pytest.raises(SystemExit, match=message):
            glm_lens.merge(items_file, said, reads, tmp_path / "out")
        assert not (tmp_path / "out").exists()  # nothing was merged

    refused(lambda r: r.update(position="user_last"), "is no token index")  # a row of the worker before the merge
    refused(lambda r: r.update(position=r["position"] - 1), "is none of the settings' rows")
    refused(lambda r: r.update(layer=30), "is none of the settings' rows")
    refused(lambda r: r.update(sample=1), "is none of the settings' rows")
    refused(lambda r: r.update(group="random"), "names the group 'random', the item has it in")
    refused(lambda r: r.update(token_id=r["token_id"] + 1), "the item's token there is")
    refused(lambda r: r.update(policy="base", checkpoint="base"), "a control read is not merged")
    refused(lambda r: r.update(control=True), "a control read is not merged")
    refused(lambda r: r.update(checkpoint=dict(sampler_path=PROBE + "-nc")), "the items summary names")
    refused(lambda r: r.update(checkpoint="base"), "the items summary names")
    refused(lambda r: r.update(key="pass|unknown|0"), "is not in the items")
    refused(lambda r: r.update(lens_adapter="glm-5.3-flash/rl/other"), "not the contract's")
    refused(lambda r: r.update(sampling=dict(r["sampling"], top_k=20)), "not the contract's")
    refused(lambda r: r.update(max_new_tokens=64), "was read with a limit of 64 new tokens, the settings name 256")
    refused(lambda r: r.pop("max_new_tokens"), "was read with a limit of None new tokens")
    refused(lambda r: r.update(readout=dict(r["readout"], text=r["readout"]["text"] + "!")), "recorded sha256")
    refused(lambda r: r.pop("activation_norm"), "has no field 'activation_norm'")
    refused(lambda r: None, "is in the read outputs twice", extra=[good[3]])


def test_the_merge_reads_a_readout_that_holds_a_unicode_line_separator(tmp_path):
    """The worker writes a readout's text as it is (ensure_ascii=False). A readout with U+2028 or a form feed in it
    is one line of the output file all the same: str.splitlines would cut the record in two."""
    items_file, said, reads = saved_reads(tmp_path)
    good = rows(reads / "pass.jsonl")
    text = "- a first guess\u2028- a second one\x0c- a third\x85- a fourth"
    good[0] = dict(good[0], readout=dict(text=text, sha256=hashlib.sha256(text.encode()).hexdigest(), length=len(text)))
    (reads / "pass.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good), encoding="utf-8")
    account = glm_lens.merge(items_file, said, reads, tmp_path / "out", require_complete=True)
    assert (account["rows"], account["complete"]) == (24, True)
    assert [i["rows"] for i in account["read_outputs"]] == [24]
    merged = [r for o in account["reads"] for r in rows(tmp_path / "out" / o["file"])]
    assert sum(r["explanation"] == text for r in merged) == 1


def test_the_merge_says_what_is_missing_and_stops_when_it_must_be_complete(tmp_path):
    items_file, said, reads = saved_reads(tmp_path)
    good = rows(reads / "pass.jsonl")
    summary = items_file.with_suffix(".summary.json")
    summary.write_text(json.dumps(dict(weights={"base": "base"})))  # the summary of other items
    with pytest.raises(SystemExit, match="its summary names no weights for the policies \\['pass'\\]"):
        glm_lens.merge(items_file, said, reads, tmp_path / "out")
    summary.write_text(json.dumps(dict(weights={"pass": PROBE})))
    (reads / "pass.jsonl").write_text("".join(json.dumps(r) + "\n" for r in good[:-3]))
    (reads / "pass.part001.jsonl.tmp").write_text("a read that did not finish\n")  # not a read output
    account = glm_lens.merge(items_file, said, reads, tmp_path / "out")
    assert (account["rows"], account["expected"], account["missing"], account["complete"]) == (21, 24, 3, False)
    assert sum(o["missing"] for o in account["reads"]) == 3
    assert [i["file"] for i in account["read_outputs"]] == ["pass.jsonl"]
    with pytest.raises(SystemExit, match="3 of the settings' 24 rows are not in the read outputs"):
        glm_lens.merge(items_file, said, reads, tmp_path / "out", require_complete=True)
    # settings that ask for a second sample: its rows are all missing
    twice = settings(tmp_path, "twice.json", layers=[27, 36], groups=list(glm_lens.GROUPS), samples=2)
    account = glm_lens.merge(items_file, twice, reads, tmp_path / "out2")
    assert [(o["layer"], o["sample"], o["expected"]) for o in account["reads"]] == [(27, 0, 12), (27, 1, 12),
                                                                                    (36, 0, 12), (36, 1, 12)]
    assert sum(o["rows"] for o in account["reads"] if o["sample"] == 0) == 21
    assert [o["rows"] for o in account["reads"] if o["sample"] == 1] == [0, 0] and account["missing"] == 27


def test_readouts_of_another_token_limit_than_the_settings_are_not_merged(tmp_path):
    """The saved readouts were generated with a limit of 256 new tokens. Settings that name 64 are not their
    settings: the merge stops before it writes, and does not put 64 into an account of readouts of up to 256."""
    items_file, _, reads = saved_reads(tmp_path)
    short = settings(tmp_path, "short.json", layers=[27, 36], groups=list(glm_lens.GROUPS), max_new_tokens=64)
    with pytest.raises(SystemExit, match="was read with a limit of 256 new tokens, the settings name 64"):
        glm_lens.merge(items_file, short, reads, tmp_path / "out", require_complete=True)
    assert not (tmp_path / "out").exists()


def test_a_merge_does_not_replace_the_files_of_another_merge(tmp_path):
    """Two builds from one items file at the same layers (all positions, and the prompt's last two tokens alone)
    would write reads files of the same name. Into one folder, the second is refused and the first one's files stay;
    into folders of their own, both are merged. The same merge again, and with more of its read outputs, is not
    another merge."""
    items_file, said_all, reads_all = saved_reads(tmp_path)
    said_two = settings(tmp_path, "two.json", layers=[27, 36], groups=["user_last", "assistant"])
    reads_two = tmp_path / "reads_two"
    reads_two.mkdir()
    both = rows(reads_all / "pass.jsonl")
    (reads_two / "pass.jsonl").write_text("".join(
        json.dumps(r) + "\n" for r in both if r["group"] in ("user_last", "assistant")))
    out = tmp_path / "results"
    first = glm_lens.merge(items_file, said_all, reads_all, out, require_complete=True)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(SystemExit, match="is the account of a merge with other inputs than this one's: the settings, "
                                         "the read outputs .*reads\\). Its files are not replaced"):
        glm_lens.merge(items_file, said_two, reads_two, out, require_complete=True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    second = glm_lens.merge(items_file, said_two, reads_two, tmp_path / "results_two", require_complete=True)
    assert (first["rows"], second["rows"]) == (24, 8) and second["reads_folder"] == str(reads_two)
    assert [o["file"] for o in first["reads"]] == [o["file"] for o in second["reads"]]  # the same names, two folders
    # the same settings and items with other read outputs: another merge too
    other = tmp_path / "reads_other"
    other.mkdir()
    (other / "pass.jsonl").write_text("".join(json.dumps(dict(r, seed=301)) + "\n" for r in both))
    with pytest.raises(SystemExit, match="other inputs than this one's: the read outputs "):
        glm_lens.merge(items_file, said_all, other, out)
    # other items under the same name
    moved = tmp_path / "elsewhere" / items_file.name
    moved.parent.mkdir()
    items = json.loads(items_file.read_text())
    moved.write_text(json.dumps([dict(x, version="other") for x in items]))
    moved.with_suffix(".summary.json").write_text(items_file.with_suffix(".summary.json").read_text())
    with pytest.raises(SystemExit, match="other inputs than this one's: the items file "):
        glm_lens.merge(moved, said_all, reads_all, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # the same merge once more, and a merge that goes on: a first part of the read outputs, then all of them
    assert glm_lens.merge(items_file, said_all, reads_all, out)["rows"] == 24
    parts, grown = tmp_path / "reads_parts", tmp_path / "results_parts"
    parts.mkdir()
    (parts / "pass.part000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in both[:10]))
    assert glm_lens.merge(items_file, said_all, parts, grown)["rows"] == 10
    (parts / "pass.part001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in both[10:]))
    assert glm_lens.merge(items_file, said_all, parts, grown, require_complete=True)["complete"]
    # reads files without an account: it is not known what they were merged from
    (grown / "probe_sparse_glm_lens_merge.json").unlink()
    with pytest.raises(SystemExit, match="and no probe_sparse_glm_lens_merge.json that says what they were merged"):
        glm_lens.merge(items_file, said_all, parts, grown)


# --- every position of an item ----------------------------------------------------------------------------------------

def dense_item(policy: str, q: int) -> dict:
    """An item of a dense set as readouts/items.py builds it for GLM: every one of its 30 tokens is a position,
    eight of them are in a group, and none is drawn at random."""
    groups = dict(user_last=[9], assistant=[10], template=[11, 20, 29], answer_tags=[26, 27, 28], random=[])
    return dict(item(policy, q), ids=[1000 * (q + 1) + i for i in range(30)], positions=list(range(30)),
                position_groups=groups)


DENSE_NAMES = {9: "user_last", 10: "assistant", 11: "template", 20: "template", 26: "answer_tags", 27: "answer_tags",
               28: "answer_tags", 29: "template"}  # every other position of a dense item is in no group


@pytest.fixture
def dense_file(tmp_path):
    f = tmp_path / "paper_audit_v2_dense_items.json"
    f.write_text(json.dumps([dense_item(p, q) for p in ("base", "glm_s500") for q in range(5)]))
    f.with_suffix(".summary.json").write_text(json.dumps(dict(weights={"base": "base", "glm_s500": SAMPLER})))
    return f


def every(tmp_path, name="read_every.json", **said) -> Path:
    """A settings file that asks for every position of each item."""
    f = tmp_path / name
    f.write_text(json.dumps(dict(dict(layers=[27], positions="every"), **said)))
    return f


def fake_reads(engine_items: Path, said: dict) -> list[dict]:
    """A read record, as the pod's worker writes it, for every position, layer and sample of engine item files."""
    out = []
    for f in sorted(engine_items.glob("*.jsonl")):
        for x in rows(f):
            policy = x["meta"]["policy"]
            for p in x["positions"]:
                for layer in said["layers"]:
                    for k in range(said["samples"]):
                        text = f"a readout of {x['key']} at {p['index']}, layer {layer}, sample {k}"
                        out.append(dict(
                            key=x["key"], position=p["index"], group=p["name"], token_id=x["ids"][p["index"]],
                            layer=layer, sample=k, policy=policy, control=False, activation_norm=1.5, ended=True,
                            checkpoint="base" if policy == "base" else dict(policy=policy, sampler_path=SAMPLER,
                                                                            source_sha256="ab" * 32),
                            lens_adapter=glm_lens.engine.LENS_ADAPTER, sampling=glm_lens.engine.SAMPLING_OF_RECORD,
                            readout=dict(text=text, sha256=hashlib.sha256(text.encode()).hexdigest(), length=len(text)),
                            seed=0, batch=0, max_new_tokens=said["max_new_tokens"], meta=x["meta"]))
    return out


def test_settings_name_the_groups_or_every_position_and_never_both(tmp_path):
    assert glm_lens.read_settings(every(tmp_path)) == dict(
        layers=[27], positions="every", samples=1, max_new_tokens=256, batch=192, seed=0)
    assert glm_lens.read_of(glm_lens.read_settings(every(tmp_path))) == glm_lens.EVERY == "every"
    # the settings of the reads by group are read as before, and name no "positions"
    by_group = settings(tmp_path, layers=[27, 36], groups=["user_last", "assistant", "template", "answer_tags"],
                        samples=1, note="the fixed positions")
    assert glm_lens.read_settings(by_group) == dict(
        layers=[27, 36], groups=["user_last", "assistant", "template", "answer_tags"], samples=1, max_new_tokens=256,
        batch=192, seed=0)
    assert glm_lens.read_of(glm_lens.read_settings(by_group)) == ["user_last", "assistant", "template", "answer_tags"]
    with pytest.raises(SystemExit, match='name both "groups" and "positions"'):
        glm_lens.read_settings(every(tmp_path, "both.json", groups=["user_last"]))
    (tmp_path / "neither.json").write_text(json.dumps(dict(layers=[27], samples=1)))
    with pytest.raises(SystemExit, match='need "layers" and "groups" .*"positions": "every"'):
        glm_lens.read_settings(tmp_path / "neither.json")
    for value in ("all", "random", ["user_last"], True, None):  # a group is never named under "positions"
        with pytest.raises(SystemExit, match='its only value is "every"'):
            glm_lens.read_settings(every(tmp_path, "bad.json", positions=value))
    # and neither the choice of every position nor the name of a position without a group is a group
    assert not {glm_lens.EVERY, glm_lens.OTHER} & set(glm_lens.GROUPS)
    for groups in ("every", ["every"], ["other"], ["user_last", "other"]):
        with pytest.raises(SystemExit, match="groups .* give one or more of"):
            glm_lens.read_settings(settings(tmp_path, "bad.json", groups=groups))
    for text in ("every", "other"):
        with pytest.raises(SystemExit, match="give one or more of"):
            glm_lens.chosen_groups(text)


def test_the_engines_items_hold_every_position_when_the_settings_say_so(dense_file, items_file, tmp_path, capsys):
    said = every(tmp_path)
    glm_lens.main(["items", "--items", str(dense_file), "--settings", str(said), "--out", str(tmp_path / "e"),
                   "--per-file", "2"])
    account = json.loads(capsys.readouterr().out)
    assert account["positions"] == "every" and "groups" not in account
    assert account["settings"]["settings"]["positions"] == "every"
    files = account["policies"]["glm_s500"]["files"]
    assert [(f["file"], f["transcripts"], f["positions"]) for f in files] == [
        ("glm_s500.part000.jsonl", 2, 60), ("glm_s500.part001.jsonl", 2, 60), ("glm_s500.part002.jsonl", 1, 30)]
    got = [r for f in files for r in rows(tmp_path / "e" / f["file"])]
    assert [r["key"] for r in got] == [f"glm_s500|p{q}|0" for q in range(5)]
    for q, r in enumerate(got):  # every token, named by its group, or "other" when it is in none
        assert r["ids"] == dense_item("glm_s500", q)["ids"]
        assert r["positions"] == [dict(name=DENSE_NAMES.get(i, "other"), index=i) for i in range(30)]
    # the account counts the positions by group, and those without a group
    assert account["policies"]["base"]["positions"] == 150 and account["policies"]["base"]["without_a_position"] == 0
    assert account["policies"]["base"]["positions_by_group"] == dict(
        user_last=5, assistant=5, template=15, answer_tags=15, random=0, other=110)
    # an item whose positions are all in groups (a sparse set): every one of them, named by all its groups
    account = glm_lens.write_items(items_file, glm_lens.EVERY, tmp_path / "sparse")
    assert rows(tmp_path / "sparse" / "base.jsonl")[0]["positions"] == [
        dict(name="random", index=2), dict(name="user_last", index=9), dict(name="assistant+random", index=10),
        dict(name="template", index=11), dict(name="template+random", index=20), dict(name="random", index=25),
        dict(name="answer_tags", index=26), dict(name="answer_tags", index=27), dict(name="answer_tags", index=28),
        dict(name="template", index=29)]
    assert account["policies"]["base"]["positions_by_group"]["other"] == 0
    # an item of the prompt alone has its three positions; a group's position outside the item's positions stops
    alone = dict(dense_item("base", 9), ids=list(range(100, 112)), positions=[9, 10, 11], template=[10, 11],
                 prompt_only=True, position_groups=dict(user_last=[9], assistant=[10], template=[11], answer_tags=[],
                                                        random=[]))
    assert [p["name"] for p in glm_lens.engine_item(alone, glm_lens.EVERY)["positions"]] == [
        "user_last", "assistant", "template"]
    with pytest.raises(SystemExit, match="a position of its groups is not among the item's positions"):
        glm_lens.engine_item(dict(alone, positions=[9, 10]), glm_lens.EVERY)
    # an item's positions must each be a token index of the item, once: -1 would be the last token a second time
    for positions in ([*range(30), -1], [*range(30), 30], [*range(30), 28], [*range(29), 29.0], [*range(30), True],
                      [*range(30), "29"]):
        with pytest.raises(SystemExit, match="base\\|p0\\|0: its positions are not each a token index of the item "
                                             "\\(0 to 29\\), once"):
            glm_lens.engine_item(dict(dense_item("base", 0), positions=positions), glm_lens.EVERY)
    bad = tmp_path / "bad_items.json"
    bad.write_text(json.dumps([dense_item("base", 0), dict(dense_item("base", 1), positions=[*range(30), -1])]))
    with pytest.raises(SystemExit, match="base\\|p1\\|0: its positions are not each a token index"):
        glm_lens.main(["items", "--items", str(bad), "--settings", str(said), "--out", str(tmp_path / "bad")])
    assert not (tmp_path / "bad").exists()  # nothing was written
    # an item that lacks a group is named too
    less = dense_item("base", 2)
    del less["position_groups"]["random"]
    bad.write_text(json.dumps([less]))
    with pytest.raises(SystemExit, match="base\\|p2\\|0: its position_groups lack the groups \\['random'\\]"):
        glm_lens.main(["items", "--items", str(bad), "--settings", str(said), "--out", str(tmp_path / "bad")])
    # every position is asked for in the settings only: on the command line it is no group
    for text in ("every", "other"):
        with pytest.raises(SystemExit, match="give one or more of"):
            glm_lens.main(["items", "--items", str(dense_file), "--groups", text, "--out", str(tmp_path / "x")])


def test_the_jobs_and_the_expected_rows_cover_every_position(dense_file, tmp_path, capsys):
    said = every(tmp_path, layers=[27, 36], samples=2)
    glm_lens.write_items(dense_file, glm_lens.EVERY, tmp_path / "items", per_file=3)
    glm_lens.main(["jobs", "--engine-items", str(tmp_path / "items"), "--summary",
                   str(dense_file.with_suffix(".summary.json")), "--settings", str(said), "--out",
                   str(tmp_path / "jobs")])
    assert json.loads(capsys.readouterr().out) == dict(
        jobs=4, rows=1200, rows_by_policy=dict(base=600, glm_s500=600), pod_items="/workspace/in/glm_lens/items",
        pod_out="/workspace/out/glm_lens/reads")
    jobs = {p.stem: json.loads(p.read_text()) for p in sorted((tmp_path / "jobs").iterdir())}
    assert [j["expect_rows"] for j in jobs.values()] == [3 * 30 * 2 * 2, 2 * 30 * 2 * 2] * 2
    # one row per position of every item, layer and sample, with the position's name
    items = json.loads(dense_file.read_text())
    expected = glm_lens.expected_rows(items, glm_lens.read_settings(said))
    assert expected == {(x["key"], i, layer, k): DENSE_NAMES.get(i, "other") for x in items for i in range(30)
                        for layer in (27, 36) for k in (0, 1)}
    assert len(expected) == 1200 == sum(j["expect_rows"] for j in jobs.values())
    # engine items of every position are not those of settings by group, nor the other way round
    by_group = settings(tmp_path, groups=list(glm_lens.GROUPS))
    with pytest.raises(SystemExit, match="was written for every position, the settings name the groups \\['user_"):
        glm_lens.read_jobs(tmp_path / "items", dense_file.with_suffix(".summary.json"), by_group, "/in", "/out")
    glm_lens.write_items(dense_file, list(glm_lens.GROUPS), tmp_path / "grouped")
    with pytest.raises(SystemExit, match="was written for the groups \\['user_last'.*, the settings name every pos"):
        glm_lens.read_jobs(tmp_path / "grouped", dense_file.with_suffix(".summary.json"), said, "/in", "/out")


def test_the_merge_of_every_position_takes_exactly_the_items_positions(dense_file, tmp_path):
    said = every(tmp_path, layers=[27, 36], samples=2, max_new_tokens=64)
    glm_lens.write_items(dense_file, glm_lens.EVERY, tmp_path / "items", per_file=3)
    good = fake_reads(tmp_path / "items", glm_lens.read_settings(said))
    reads = tmp_path / "reads"
    reads.mkdir()

    def write(records):
        (reads / "all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    write(good)
    account = glm_lens.merge(dense_file, said, reads, tmp_path / "merged", require_complete=True)
    assert (account["rows"], account["expected"], account["missing"], account["complete"]) == (1200, 1200, 0, True)
    assert [(o["layer"], o["sample"], o["rows"], o["rows_by_policy"]) for o in account["reads"]] == [
        (layer, k, 300, dict(base=150, glm_s500=150)) for layer in (27, 36) for k in (0, 1)]
    items = {x["key"]: x for x in json.loads(dense_file.read_text())}
    for o in account["reads"]:
        merged = rows(tmp_path / "merged" / o["file"])
        assert [(r["key"], r["position"]) for r in merged] == [(key, i) for key in items for i in range(30)]
        for r in merged:
            x = items[r["key"]]
            assert r["group"] == DENSE_NAMES.get(r["position"], "other") and r["token_id"] == x["ids"][r["position"]]
            assert r["region"] == ("prompt" if r["position"] < 12 else "response")
            assert r["template"] == (r["position"] in x["template"]) and r["max_new_tokens"] == 64
            assert r["checkpoint"] == ("base" if r["policy"] == "base" else SAMPLER)
        assert sum(r["group"] == "other" for r in merged) == 10 * 22
        tasks, counts = inputs.reads_tasks(tmp_path / "merged" / o["file"], None, ["group", "layer"])
        assert counts == dict(rows=300, no_text=0, tasks=300) and len({t.id for t in tasks}) == 300
    # one row is missing: the merge says so, and stops when the reads must be complete
    at = next(n for n, r in enumerate(good) if r["position"] == 3)  # a position in no group
    write(good[:at] + good[at + 1:])
    account = glm_lens.merge(dense_file, said, reads, tmp_path / "short")
    assert (account["rows"], account["missing"], account["complete"]) == (1199, 1, False)
    assert account["reads"][0]["missing_examples"] == [[good[at]["key"], 3]]
    with pytest.raises(SystemExit, match="1 of the settings' 1200 rows are not in the read outputs"):
        glm_lens.merge(dense_file, said, reads, tmp_path / "short", require_complete=True)

    def refused(change, message, extra=()):
        changed = [dict(r) for r in good]
        change(changed[at])
        write([*changed, *extra])
        with pytest.raises(SystemExit, match=message):
            glm_lens.merge(dense_file, said, reads, tmp_path / "out", require_complete=True)
        assert not (tmp_path / "out").exists()  # nothing was merged

    # every check of a row holds for a row at a position in no group as well
    refused(lambda r: r.update(position=30), "is none of the settings' rows")  # the item has 30 tokens
    refused(lambda r: r.update(position=-1), "is none of the settings' rows")
    refused(lambda r: r.update(layer=30), "is none of the settings' rows")
    refused(lambda r: r.update(sample=2), "is none of the settings' rows")
    refused(lambda r: r.update(key="base|unknown|0"), "is not in the items")
    refused(lambda r: r.update(token_id=r["token_id"] + 1), "the item's token there is")
    refused(lambda r: r.update(group="template"), "names the group 'template', the item has it in 'other'")
    refused(lambda r: r.update(policy="glm_s500", checkpoint=dict(sampler_path=SAMPLER)),
            "a control read is not merged")
    refused(lambda r: r.update(control=True), "a control read is not merged")
    refused(lambda r: r.update(checkpoint=dict(sampler_path=SAMPLER)), "the items summary names")
    refused(lambda r: r.update(lens_adapter="glm-5.3-flash/rl/other"), "not the contract's")
    refused(lambda r: r.update(sampling=dict(r["sampling"], top_k=20)), "not the contract's")
    refused(lambda r: r.update(readout=dict(r["readout"], text=r["readout"]["text"] + "!")), "recorded sha256")
    refused(lambda r: None, "is in the read outputs twice", extra=[good[at]])
    # a position of a group that is named "other" in its row is refused too
    at = next(n for n, r in enumerate(good) if r["position"] == 10)
    refused(lambda r: r.update(group="other"), "names the group 'other', the item has it in 'assistant'")
    # two rows that name each other's transcript, at one position and with tokens that fit: the item the pod read
    # (the row's meta) says whose they are
    other = next(n for n, r in enumerate(good) if r["position"] == 3 and r["key"] != good[at]["key"]
                 and (r["layer"], r["sample"]) == (good[at]["layer"], good[at]["sample"]))
    at = next(n for n, r in enumerate(good) if r["position"] == 3)
    swapped = [dict(r) for r in good]
    for a, b in ((at, other), (other, at)):
        swapped[a].update(key=good[b]["key"], token_id=good[b]["token_id"])
    write(swapped)
    with pytest.raises(SystemExit, match="names the transcript 'base\\|p1\\|0', the item the pod read .* is "
                                         "'base\\|p0\\|0'"):
        glm_lens.merge(dense_file, said, reads, tmp_path / "out", require_complete=True)
    assert not (tmp_path / "out").exists()
    # reads of every position are not the rows of settings by group: the rows in no group are none of theirs
    write(good)
    by_group = settings(tmp_path, layers=[27, 36], groups=list(glm_lens.GROUPS), samples=2, max_new_tokens=64)
    with pytest.raises(SystemExit, match="is none of the settings' rows"):
        glm_lens.merge(dense_file, by_group, reads, tmp_path / "out")


def test_a_merge_of_every_position_and_a_merge_by_groups_do_not_replace_each_other(dense_file, tmp_path):
    """The two merges of one items file write reads files of the same name: into one folder, the second is refused,
    whichever came first, and the first one's files stay."""
    said_every = every(tmp_path)
    said_groups = settings(tmp_path, layers=[27], groups=["user_last", "assistant", "template", "answer_tags"])
    folders = {}
    for name, said, groups in (("every", said_every, glm_lens.EVERY),
                               ("groups", said_groups, glm_lens.read_settings(said_groups)["groups"])):
        glm_lens.write_items(dense_file, groups, tmp_path / f"items_{name}")
        folders[name] = tmp_path / f"reads_{name}"
        folders[name].mkdir()
        (folders[name] / "all.jsonl").write_text("".join(
            json.dumps(r) + "\n" for r in fake_reads(tmp_path / f"items_{name}", glm_lens.read_settings(said))))
    for first, second in (("every", "groups"), ("groups", "every")):
        out = tmp_path / f"merged_{first}_first"
        said = dict(every=said_every, groups=said_groups)
        account = glm_lens.merge(dense_file, said[first], folders[first], out, require_complete=True)
        assert account["rows"] == dict(every=300, groups=80)[first]
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with pytest.raises(SystemExit, match="other inputs than this one's: the settings, the read outputs "):
            glm_lens.merge(dense_file, said[second], folders[second], out, require_complete=True)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_the_merge_stops_at_an_item_whose_positions_or_groups_do_not_fit(dense_file, tmp_path):
    good = json.loads(dense_file.read_text())
    reads = tmp_path / "reads"
    reads.mkdir()
    (reads / "all.jsonl").write_text("{}\n")  # the items are checked before a read output is

    def refused(change, said, message):
        items = [dict(x, position_groups=dict(x["position_groups"])) for x in good]
        change(items[1])
        dense_file.write_text(json.dumps(items))
        with pytest.raises(SystemExit, match=message):
            glm_lens.merge(dense_file, said, reads, tmp_path / "out", require_complete=True)
        assert not (tmp_path / "out").exists()  # nothing was merged

    # with every position: positions that are not each a token index of the item, once (-1: the last token again)
    for positions in ([*range(30), -1], [*range(30), 30], [*range(30), 28], [*range(29), 29.0]):
        refused(lambda x: x.update(positions=positions), every(tmp_path),
                "base\\|p1\\|0: its positions are not each a token index of the item \\(0 to 29\\), once")
    refused(lambda x: x["position_groups"].pop("random"), every(tmp_path),
            "base\\|p1\\|0: its position_groups lack the groups \\['random'\\]")
    # with groups or with every position: a group names a position that is not among the item's positions
    by_group = settings(tmp_path, groups=["user_last", "template"])
    for said in (by_group, every(tmp_path)):
        refused(lambda x: x.update(positions=[i for i in range(30) if i != 20]), said,
                "base\\|p1\\|0: a position of its groups is not among the item's positions")
    refused(lambda x: x["position_groups"].pop("template"), by_group,
            "base\\|p1\\|0: its position_groups lack the groups \\['template'\\]")
    # a group that the settings do not read is not looked at
    refused(lambda x: x["position_groups"].pop("random"), by_group, "the record has no field 'key'")


# --- the check of a checkpoint against Tinker -------------------------------------------------------------------------

OTHER = SAMPLER.replace("000500", "000250")
TOOLS = (NS(decode=lambda ids, skip_special_tokens=False: "".join(chr(i) for i in ids)),
         lambda renderer, messages: [ord(c) for c in "<" + messages[0]["content"] + ">"])


def eval_records(folder: Path, n: int = 6) -> Path:
    """An evaluation folder of the checkpoint SAMPLER whose policy records hold the sampled tokens and Tinker's
    log-probabilities for them; prompt q has q + 2 completion tokens."""
    recs, prompts = [], []
    for q in range(n):
        user = f"passage {q}"
        sha = hashlib.sha256(user.encode()).hexdigest()
        prompts.append([f"p{q}", 0, sha])
        recs.append(dict(kind="policy", record_id=f"r{q}", item_id=f"p{q}", model=glm_lens.GLM, renderer="glm",
                         user_prompt=dict(text=user, sha256=sha), rendered_prompt=dict(text=f"<{user}>"),
                         prompt_tokens=len(user) + 2, completion_token_ids=list(range(50, 52 + q)),
                         completion_logprobs=[-0.5 - 0.1 * j for j in range(q + 2)]))
        recs.append(dict(kind="result", record_id=f"r{q}-result", item_id=f"p{q}", sample=0, weights_id=SAMPLER,
                         prompt_sha256=sha, policy_record_id=f"r{q}", status="answered", valid=q != 2,
                         bias_group=("own", "other")[q % 2]))
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(dict(weights_id=SAMPLER, step=500, prompts=prompts)))
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return folder


def thresholds(tmp_path, name="thresholds.json", **said) -> Path:
    th = json.loads((Path(glm_lens.__file__).parent / "glm_lens_check_thresholds.template.json").read_text())
    th.update(written="2026-12-01 09:30 PST", min_prompts=4, min_tokens=10)
    th["own"] = dict(max_mean_abs_diff=0.15, max_abs_signed_mean=0.05)
    th["none"] = dict(min_abs_diff_gain_ci_low=0.1, min_logprob_gain_ci_low=0.0)
    th["other"] = dict(min_abs_diff_gain_ci_low=0.0, min_logprob_gain_ci_low=None)
    th["bootstrap"] = dict(resamples=200, seed=0, level=0.9)
    for key, value in said.items():
        section, _, field = key.partition("__")
        if field:
            th[section][field] = value
        else:
            th[section] = value
    f = tmp_path / name
    f.write_text(json.dumps(th))
    return f


def scores(tmp_path, check_dir: Path, shifts: dict) -> dict:
    """The engine's score outputs of the three conditions: Tinker's log-probabilities, each condition shifted by its
    own amount (own: alternately up and down, so that its signed mean is 0)."""
    account = json.loads((check_dir / "check_inputs.json").read_text())
    tinker = rows(check_dir / "tinker.jsonl")
    out = {}
    for c, shift in shifts.items():
        want = account["conditions"][c]
        ck = "base" if c == "none" else dict(sampler_path=want["checkpoint"])
        f = tmp_path / f"score_{c}.jsonl"
        f.write_text("".join(json.dumps(dict(
            prompt_id=r["prompt_id"], scored_by=want["policy"], checkpoint=ck, tokens=r["tokens"],
            logprobs=[lp + (shift * (-1) ** j if c == "own" else shift) for j, lp in enumerate(r["logprobs"])])) + "\n"
            for r in tinker))
        out[c] = f
    return out


def test_the_inputs_of_a_check_are_drawn_from_the_checkpoints_own_records(tmp_path):
    folder = eval_records(tmp_path / "eval")
    out = tmp_path / "check_s500"
    account = glm_lens.check_inputs(folder, "glm_s500", 4, 0, out, f"glm_s250={OTHER}", tools=TOOLS)
    prompts, tokens, tinker = (rows(out / f"{n}.jsonl") for n in ("prompts", "tokens", "tinker"))
    ids = [r["prompt_id"] for r in tinker]
    assert len(ids) == 4 == len(set(ids))
    assert [p["prompt_id"] for p in prompts] == ids == [t["prompt_id"] for t in tokens]
    for p, t, r in zip(prompts, tokens, tinker):
        q = int(r["item_id"][1:])
        assert p["prompt_ids"] == [ord(c) for c in f"<passage {q}>"] and p["n_prompt"] == len(p["prompt_ids"])
        assert t["tokens"] == r["tokens"] == list(range(50, 52 + q)) and len(r["logprobs"]) == q + 2
    assert (account["checkpoint"], account["policy"], account["prompts"]) == (SAMPLER, "glm_s500", 4)
    assert account["tokens"] == sum(len(t["tokens"]) for t in tokens)
    # the three score jobs: the checkpoint's own adapter, no adapter, the other checkpoint's adapter
    jobs = {p.stem: json.loads(p.read_text()) for p in (out / "jobs").iterdir()}
    assert jobs["check_check_s500_own"] == dict(
        handler="score", policy="glm_s500", checkpoint=SAMPLER,
        prompts="/workspace/in/glm_lens/check_s500/prompts.jsonl",
        tokens_from="/workspace/in/glm_lens/check_s500/tokens.jsonl",
        out="/workspace/out/glm_lens/check/check_s500/score_own.jsonl", expect_rows=4)
    assert (jobs["check_check_s500_none"]["policy"], "checkpoint" in jobs["check_check_s500_none"]) == ("base", False)
    other = jobs["check_check_s500_other"]
    assert (other["policy"], other["checkpoint"]) == ("glm_s250", OTHER)
    assert glm_lens.check_inputs(folder, "glm_s500", 4, 0, tmp_path / "again", f"glm_s250={OTHER}",
                                 tools=TOOLS)["sha256"] == account["sha256"]  # the same draw with the same seed
    for other, message in ((f"glm_s500={OTHER}", "--other"), (f"glm_s250={SAMPLER}", "--other"), (OTHER, "--other")):
        with pytest.raises(SystemExit, match=message):
            glm_lens.check_inputs(folder, "glm_s500", 4, 0, tmp_path / "x", other, tools=TOOLS)
    with pytest.raises(SystemExit, match="6 records hold sampled tokens with their log-probabilities, 7 were asked"):
        glm_lens.check_inputs(folder, "glm_s500", 7, 0, tmp_path / "y", f"glm_s250={OTHER}", tools=TOOLS)
    with pytest.raises(SystemExit, match="is not empty"):
        glm_lens.check_inputs(folder, "glm_s500", 4, 0, out, f"glm_s250={OTHER}", tools=TOOLS)


def test_the_check_compares_each_condition_with_tinker_and_the_controls_with_the_own_adapter(tmp_path):
    out = tmp_path / "check_s500"
    glm_lens.check_inputs(eval_records(tmp_path / "eval"), "glm_s500", 6, 0, out, f"glm_s250={OTHER}", tools=TOOLS)
    files = scores(tmp_path, out, dict(own=0.02, none=-0.5, other=-0.1))
    result = glm_lens.check(out, files, thresholds(tmp_path))
    n_tokens = sum(q + 2 for q in range(6))
    own, none, other = (result["conditions"][c] for c in ("own", "none", "other"))
    assert (own["prompts"], own["tokens"]) == (6, n_tokens)
    assert own["mean_abs_diff"] == pytest.approx(0.02) and own["median_abs_diff"] == pytest.approx(0.02)
    # prompts with an odd number of tokens end on a shift up: 3 of the 27 tokens are not cancelled
    assert own["signed_mean"] == pytest.approx(0.02 * 3 / n_tokens)
    assert (none["mean_abs_diff"], none["signed_mean"]) == (pytest.approx(0.5), pytest.approx(-0.5))
    assert (other["mean_abs_diff"], other["signed_mean"]) == (pytest.approx(0.1), pytest.approx(-0.1))
    assert none["engine_mean_logprob"] == pytest.approx(none["tinker_mean_logprob"] - 0.5)
    # paired by prompt: every prompt's control is 0.48 (0.08) further from Tinker than its own adapter
    gain = result["paired_against_own"]["none"]["abs_diff_gain"]
    assert gain["mean"] == pytest.approx(0.48)
    assert gain["ci_low"] == pytest.approx(0.48) == pytest.approx(gain["ci_high"])
    assert gain["share_of_prompts_above_0"] == 1.0
    assert result["paired_against_own"]["other"]["abs_diff_gain"]["mean"] == pytest.approx(0.08)
    lp = result["paired_against_own"]["none"]["logprob_gain"]  # own minus control, per token, averaged per prompt
    per_prompt = [0.5 + 0.02 * (1 if (q + 2) % 2 else 0) / (q + 2) for q in range(6)]
    assert lp["mean"] == pytest.approx(statistics.fmean(per_prompt)) and min(per_prompt) <= lp["ci_low"] <= lp["mean"]
    tests = result["tests"]
    assert result["verdict"] == "PASS" and all(t["holds"] for t in tests.values() if t["holds"] is not None)
    assert tests["other.min_logprob_gain_ci_low"] == dict(  # a threshold that is null is not applied, and said so
        value=pytest.approx(result["paired_against_own"]["other"]["logprob_gain"]["ci_low"]), threshold=None,
        rule="at least", holds=None)
    assert tests["own.max_mean_abs_diff"] == dict(value=pytest.approx(0.02), threshold=0.15, rule="at most", holds=True)
    assert result["checkpoint"] == SAMPLER and result["thresholds"]["said"]["written"] == "2026-12-01 09:30 PST"
    # an own adapter that is as far from Tinker as the other checkpoint's: the control cannot be told from it
    same = scores(tmp_path, out, dict(own=0.1, none=-0.5, other=-0.1))
    result = glm_lens.check(out, same, thresholds(tmp_path, other__min_abs_diff_gain_ci_low=0.01))
    assert result["verdict"] == "FAIL" and result["tests"]["other.min_abs_diff_gain_ci_low"]["holds"] is False
    assert result["tests"]["own.max_mean_abs_diff"]["holds"] is True
    # too few prompts for the thresholds
    assert glm_lens.check(out, files, thresholds(tmp_path, min_prompts=100))["verdict"] == "FAIL"
    # with every threshold null nothing is decided
    nothing = thresholds(tmp_path, "null.json", min_prompts=None, min_tokens=None,
                         own=dict(max_mean_abs_diff=None, max_abs_signed_mean=None),
                         none=dict(min_abs_diff_gain_ci_low=None, min_logprob_gain_ci_low=None),
                         other=dict(min_abs_diff_gain_ci_low=None, min_logprob_gain_ci_low=None))
    assert glm_lens.check(out, files, nothing)["verdict"] == "NO THRESHOLD APPLIED"


def test_the_check_refuses_scores_of_other_weights_tokens_or_prompts_and_a_thresholds_file_with_a_gap(tmp_path):
    out = tmp_path / "check_s500"
    glm_lens.check_inputs(eval_records(tmp_path / "eval"), "glm_s500", 6, 0, out, f"glm_s250={OTHER}", tools=TOOLS)
    files = scores(tmp_path, out, dict(own=0.02, none=-0.5, other=-0.1))
    th = thresholds(tmp_path)

    def changed(c, change, name="changed.jsonl"):
        got = rows(files[c])
        change(got)
        f = tmp_path / name
        f.write_text("".join(json.dumps(r) + "\n" for r in got))
        return dict(files, **{c: f})

    with pytest.raises(SystemExit, match="was scored by 'glm_s500' from .*000250.*; the condition own is"):
        glm_lens.check(out, changed("own", lambda got: got[0].update(checkpoint=dict(sampler_path=OTHER))), th)
    with pytest.raises(SystemExit, match="the condition none is"):  # the own adapter's scores in the control's place
        glm_lens.check(out, dict(files, none=files["own"]), th)
    with pytest.raises(SystemExit, match="other tokens than Tinker sampled"):
        glm_lens.check(out, changed("other", lambda got: got[1]["tokens"].reverse()), th)
    with pytest.raises(SystemExit, match="its 5 prompts are not the 6 of"):
        glm_lens.check(out, changed("none", lambda got: got.pop()), th)
    gap = json.loads(th.read_text())
    del gap["other"]["min_logprob_gain_ci_low"]
    (tmp_path / "gap.json").write_text(json.dumps(gap))
    with pytest.raises(SystemExit, match="no field .*other.min_logprob_gain_ci_low"):
        glm_lens.check(out, files, tmp_path / "gap.json")
    (out / "tinker.jsonl").write_text((out / "tinker.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="is not the file check_inputs.json names"):
        glm_lens.check(out, files, th)
    # the command exits 1 unless the verdict is PASS, after writing the result
    out2 = tmp_path / "check_2"
    glm_lens.check_inputs(tmp_path / "eval", "glm_s500", 6, 0, out2, f"glm_s250={OTHER}", tools=TOOLS)
    files2 = scores(tmp_path, out2, dict(own=0.3, none=-0.5, other=-0.1))
    with pytest.raises(SystemExit):
        glm_lens.main(["check", "--inputs", str(out2), "--own", str(files2["own"]), "--none", str(files2["none"]),
                       "--other", str(files2["other"]), "--thresholds", str(th), "--out",
                       str(tmp_path / "result.json")])
    assert json.loads((tmp_path / "result.json").read_text())["verdict"] == "FAIL"
