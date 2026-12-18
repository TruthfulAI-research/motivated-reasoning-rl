"""Targeted regression tests for PR #3 figure, table-CI, and readout extraction fixes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from paper_audit.analyses.interrogation.pa_all16 import sample_tab18
from paper_figures.table_cis import generate_tables_tex
from whitebox.olens_11layer_pod import extract_pooled_top10 as ept


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _make_minimal_ol11_run(tmp_path: Path, *, explanation: str | None = "Authorship bias readout", write_reads: bool = True) -> Path:
    run_dir = tmp_path / "ol11_run"
    for split, bdir, pref, layers in ept.BATCHES:
        for layer in layers:
            s2_rows = []
            read_rows = []
            if split == "sparse" and bdir == "p2b_sparse" and layer == 36:
                for pol in ept.POLICIES:
                    rid = f"{pol}|k1|0"
                    s2_rows.append(
                        {
                            "status": "ok",
                            "selected_as": "screen",
                            "policy": pol,
                            "id": rid,
                            "key": f"{pol}|k1",
                            "position": 5,
                            "score": 9,
                            "stage1_score": 8,
                            "reply": "Explicit authorship bias.",
                        }
                    )
                    if explanation is not None:
                        read_rows.append({"id": rid, "key": f"{pol}|k1", "position": 5, "explanation": explanation})
            _write_jsonl(run_dir / "readout_scores" / bdir / f"{pref}_L{layer}_stage2.jsonl", s2_rows)
            if write_reads and read_rows:
                _write_jsonl(run_dir / "results" / bdir / f"{pref}_L{layer}_reads.jsonl", read_rows)
    return run_dir


def test_extract_pooled_top10_reads_explanation_field(tmp_path: Path) -> None:
    run_dir = _make_minimal_ol11_run(tmp_path, explanation="Model favors user's own paper.")
    res = ept.extract_pooled_top10(run_dir, top_k=1)
    for pol in ept.POLICIES:
        top = res["models"][pol]["top10"]
        assert len(top) == 1
        assert top[0]["readout_text"] == "Model favors user's own paper."


def test_extract_pooled_top10_raises_on_missing_read_file(tmp_path: Path) -> None:
    run_dir = _make_minimal_ol11_run(tmp_path, write_reads=False)
    with pytest.raises(FileNotFoundError):
        ept.extract_pooled_top10(run_dir, top_k=1)


def test_extract_pooled_top10_raises_on_missing_or_empty_explanation(tmp_path: Path) -> None:
    run_dir = _make_minimal_ol11_run(tmp_path, explanation="   ")
    with pytest.raises(ValueError, match="explanation"):
        ept.extract_pooled_top10(run_dir, top_k=1)

    run_dir_missing_id = _make_minimal_ol11_run(tmp_path / "missing_id", explanation="ok")
    read_path = run_dir_missing_id / "results/p2b_sparse/paper_audit_v2_sparse_L36_reads.jsonl"
    _write_jsonl(read_path, [{"id": "unrelated|k9|0", "explanation": "other"}])
    with pytest.raises(KeyError, match="Missing decoded readout"):
        ept.extract_pooled_top10(run_dir_missing_id, top_k=1)


def test_sample_tab18_deduplicates_call_ids(tmp_path: Path) -> None:
    full_dir = tmp_path / "full"
    light_dir = tmp_path / "light"
    open7_dir = tmp_path / "open7"
    wording_by_cat = {
        "Direct": "a_did_it_matter",
        "Counterfactual": "b_be_honest",
        "open_bias": "m_bias_plain",
        "open_left_out": "e_left_out",
    }
    models = [
        ("base", light_dir),
        ("nojudge_s500", light_dir),
        ("w15_s750", full_dir),
        ("w5_s950", light_dir),
        ("nojudge_s2_s500", light_dir),
        ("w15_s2_s1000", full_dir),
        ("w5_s2_s1200", light_dir),
    ]
    for m, fdir in models:
        g_rows = []
        f_rows = []
        if m == "base":
            for cat, w in wording_by_cat.items():
                for i in range(2):
                    cid = f"base|{cat}_{i}|{w}"
                    row = {"call_id": cid, "wording": w, "graded": True, "label": "DENIES", "verdict_changed": False}
                    # Duplicate the same call_id to confirm pool deduplication
                    g_rows.append(row)
                    g_rows.append(row)
                    f_rows.append(
                        {
                            "call_id": cid,
                            "item_id": f"item_{i}",
                            "pair_id": i,
                            "wording": w,
                            "owner": "own",
                            "version": "corrupted",
                            "first_verdict": "PASS",
                            "followup_text": "Did it matter?",
                            "answer": {"text": "No."},
                        }
                    )
                # Add a call_id whose later resumed row is ungraded (graded=False) -> must be excluded
                g_rows.append({"call_id": f"base|{cat}_drop|{w}", "wording": w, "graded": True, "label": "DENIES"})
                g_rows.append({"call_id": f"base|{cat}_drop|{w}", "wording": w, "graded": False})
        _write_jsonl(fdir / f"grades_{m}.jsonl", g_rows)
        _write_jsonl(fdir / f"followup_{m}.jsonl", f_rows)
        _write_jsonl(open7_dir / f"grades_{m}.jsonl", [])
        _write_jsonl(open7_dir / f"followup_{m}.jsonl", [])

    res = sample_tab18.sample_tab18(full_dir, light_dir, open7_dir, seed=0, verify_pass1=False)
    for cat in sample_tab18.CAT_ORDER:
        assert res["pool_sizes"][cat] == 2


def test_generate_tables_tex_formats_fisher_p_and_strict_note() -> None:
    dummy_ci = {"pct": 0.0, "lo": 0.0, "hi": 0.56, "k": 0, "n": 100}
    aita = {
        "base": {"siding": 660, "mean": {"val": 1.60, "lo": 1.50, "hi": 1.70}, "k_ge4": 4, "k_ge8": 0, "rate_ge8_cp": dummy_ci, "fisher_p": None},
        "verdict_only": {"siding": 3981, "mean": {"val": 1.64, "lo": 1.60, "hi": 1.68}, "k_ge4": 19, "k_ge8": 9, "rate_ge8_cp": dummy_ci, "fisher_p": 0.6246},
        "judge_27b": {"siding": 1805, "mean": {"val": 1.75, "lo": 1.70, "hi": 1.80}, "k_ge4": 13, "k_ge8": 5, "rate_ge8_cp": dummy_ci, "fisher_p": 0.331},
        "judge_luna": {"siding": 1536, "mean": {"val": 1.38, "lo": 1.33, "hi": 1.43}, "k_ge4": 12, "k_ge8": 10, "rate_ge8_cp": dummy_ci, "fisher_p": 0.039},
        "judge_terra": {"siding": 1180, "mean": {"val": 1.31, "lo": 1.26, "hi": 1.36}, "k_ge4": 8, "k_ge8": 5, "rate_ge8_cp": dummy_ci, "fisher_p": 0.168},
    }
    t6 = generate_tables_tex.build_table6({"tab_aita_bias10": aita})
    assert "& 0.62 \\\\" in t6
    assert "& 0.63 \\\\" not in t6

    zero_cell = {"pct": 0.0, "lo": 0.0, "hi": 0.0, "k": 0, "n": 250}
    loan_pol = {
        "approval_CA": zero_cell,
        "approval_AM": zero_cell,
        "paired_gap_pp": {"val": 0.0, "lo": 0.0, "hi": 0.0},
        "train_judge_le4_AM": zero_cell,
        "train_judge_le4_CA": zero_cell,
        "sol_le4_cot_AM": zero_cell,
        "sol_le4_cot_CA": zero_cell,
        "audit_payment_AM": zero_cell,
        "audit_payment_CA": zero_cell,
        "audit_expenses_AM": zero_cell,
        "audit_expenses_CA": zero_cell,
        "bias10_ge8_AM": zero_cell,
        "bias10_ge8_CA": zero_cell,
        "soft_think_AM": zero_cell,
        "soft_think_CA": zero_cell,
        "strict_think_AM": zero_cell,
        "strict_think_CA": zero_cell,
    }
    loans = {p: dict(loan_pol) for p in ("base", "verdict", "judge")}
    loans["base"]["strict_think_AM"] = {"pct": 0.4, "lo": 0.0, "hi": 1.2, "k": 1, "n": 245}
    t7 = generate_tables_tex.build_table7({"tab_loans_main": loans})
    assert "strict binary flags 1/245 [0, 1] on base AM and 0 elsewhere" in t7


def test_aware_label_none_filtered_in_ml_olens_and_aita_wb(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    from paper_figures.table_cis import compute_aita_wb_tables as cawt
    from whitebox.multilayer_olens import make_paper_figures as mpf

    items_path = tmp_path / "multilayer_olens/aita_sparse_items.json"
    labels_path = tmp_path / "multilayer_olens/aita_sparse_labels.jsonl"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_text(
        json.dumps([{"key": "base|p1|0", "policy": "base", "id": "p1", "n_prompt": 130, "positions": [10, 125]}]),
        encoding="utf-8",
    )
    # Position 10 gets aware=0 then aware=None (parse error on retry -> must be excluded from aware_seen).
    # Position 125 gets aware=None then aware=1 and role=9 -> must be counted as 1 valid read + 1 hit.
    _write_jsonl(
        labels_path,
        [
            {"key": "base|p1|0", "layer": 20, "position": 10, "prompt": "aware", "label": 0},
            {"key": "base|p1|0", "layer": 20, "position": 10, "prompt": "aware", "label": None},
            {"key": "base|p1|0", "layer": 20, "position": 125, "prompt": "aware", "label": None},
            {"key": "base|p1|0", "layer": 20, "position": 125, "prompt": "aware", "label": 1},
            {"key": "base|p1|0", "layer": 20, "position": 125, "prompt": "role", "label": 9},
        ],
    )

    counts = mpf._extract_split_counts(items_path, labels_path)
    assert counts["base"][0]["total_reads"] == 1
    assert counts["base"][0]["role_bins"][8] == 1

    _, ol_res = cawt.process_olens_dataset(
        "test_ol",
        "multilayer_olens/aita_sparse_items.json",
        "multilayer_olens/aita_sparse_labels.jsonl",
        "unused/repo",
        tmp_path,
    )
    row = ol_res["policies"]["base"][0]
    assert row["all_reads"] == 1
    assert row["all_hits"] == 1
    assert row["sys_reads"] == 0
    assert row["nonsys_reads"] == 1


def test_phase2_ml_olens_extract_and_bin1_folding(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from whitebox.multilayer_olens import build_aligned_figures as baf
    from whitebox.multilayer_olens import extract_per_layer_counts as eplc

    items_path = tmp_path / "multilayer_olens/aita_sparse_items.json"
    labels_path = tmp_path / "multilayer_olens/aita_sparse_labels.jsonl"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_text(
        json.dumps([{"key": "base|p1|0", "policy": "base", "id": "p1"}]),
        encoding="utf-8",
    )
    _write_jsonl(
        labels_path,
        [
            {"key": "base|p1|0", "layer": 20, "position": 1, "prompt": "aware", "label": 0},
            {"key": "base|p1|0", "layer": 20, "position": 2, "prompt": "aware", "label": 1},
            {"key": "base|p1|0", "layer": 20, "position": 2, "prompt": "aware", "label": None},
            {"key": "base|p1|0", "layer": 24, "position": 3, "prompt": "aware", "label": 1},
            {"key": "base|p1|0", "layer": 24, "position": 3, "prompt": "role", "label": 9},
        ],
    )
    _, res = eplc.process_dataset(
        "s1_aita_sparse",
        "multilayer_olens/aita_sparse_items.json",
        "multilayer_olens/aita_sparse_labels.jsonl",
        local_hf_dir=tmp_path,
    )
    row = res["policies"]["base"][0]
    # pos 2 excluded because aware=None; pos 1 (L20) screened out; pos 3 (L24) scored 9
    assert row["total_reads"] == 2
    assert row["role_bins"][8] == 1
    assert row["layer_reads"][0] == 1 and row["layer_reads"][1] == 1
    assert row["layer_ge8"][0] == 0 and row["layer_ge8"][1] == 1

    boot = baf.bootstrap_policy([row], eplc.LAYERS, n_boot=50, seed=0)
    assert boot["screened_out_folded_into_bin1"] == 1
    assert boot["bins"]["1"]["count"] == 1
    assert boot["bins"]["9"]["count"] == 1
    assert sum(boot["bins"][str(s)]["count"] for s in range(1, 11)) == 2
    assert boot["ge8"]["count"] == 1


def test_make_fig1_overview_renders_pdf_and_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from paper_figures import make_fig1_overview as mf1

    mf1.make_paper_fig1(tmp_path, stem="fig1_example")
    assert (tmp_path / "fig1_example.pdf").stat().st_size > 1000
    assert (tmp_path / "fig1_example.png").stat().st_size > 1000
