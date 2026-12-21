"""Automated verification suite for Module 08: Public 138-Study Edge-IoT NIDS Audit & Resource Model."""
from __future__ import annotations

import json
import re
import sys
import zlib
from pathlib import Path

MOD_DIR = Path(__file__).resolve().parents[1]
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))

from src.reproduce_edge_nids_audit import REQ_NAMES, STAGE_NAMES  # noqa: E402


def test_table_s1_138_invariants_and_raw_pdf_parity() -> None:
    rows = json.loads((MOD_DIR / "results" / "table_s1_138_verified.json").read_text(encoding="utf-8"))
    assert len(rows) == 138
    assert [r["no"] for r in rows] == list(range(1, 139))
    assert sum(1 for r in rows if r["Cand"] == "•") == 25
    assert sum(1 for r in rows if r["Cand"] == "◦") == 7
    assert sum(1 for r in rows if r["CL"] == "E") == 14
    assert sum(1 for r in rows if r["CL"] == "M") == 5
    for r in rows:
        for c in REQ_NAMES:
            assert r[c] in {"R", "P", "–"}

    raw = (MOD_DIR / "data" / "Supplementary_Material.pdf").read_bytes()
    raw_bullets = 0
    for m in re.finditer(rb"/Length\s+(\d+)\b[^>]*>>\s*stream\r?\n", raw):
        chunk = raw[m.end():m.end() + int(m.group(1))]
        try:
            dec = zlib.decompress(chunk).decode("latin1")
            if "513.288" in dec:
                raw_bullets += dec.count(r"\225")
        except Exception:
            pass
    parsed_bullets = sum(1 for r in rows for s in STAGE_NAMES if r[s] == "•")
    assert parsed_bullets == raw_bullets == 326


def test_public_cohort_reporting_audit_exact() -> None:
    audit = json.loads((MOD_DIR / "results" / "public_138_reporting_audit.json").read_text(encoding="utf-8"))
    ct = audit["corpus_totals"]
    assert ct["primary_studies"] == 138
    assert ct["closed_loop_experimental_E"] == 14
    assert ct["closed_loop_method_only_M"] == 5
    assert ct["zero_full_reporting_requirements"] == ["A1", "A2", "A4", "B1", "D1", "D3", "D4"]
    assert len(audit["closed_loop_14plus5_public_matrix"]) == 19

    reqs = audit["cohorts"]["all_138"]["requirements"]
    for zero_r in ("A1", "A2", "A4", "B1", "D1", "D3", "D4"):
        assert reqs[zero_r]["R"] == 0
    assert reqs["B2"]["R"] == 2
    assert reqs["B4"]["R"] == 1
    assert reqs["C3"]["R"] == 1
    assert reqs["D2"]["R"] == 1


def test_gateway_edge_budget_conservation_and_overflow() -> None:
    budget = json.loads((MOD_DIR / "results" / "gateway_edge_budget_model.json").read_text(encoding="utf-8"))
    for t in budget["tiers"]:
        exp_cand = round((t["scenario_lambda_q_per_s"] * t["scenario_delta_s"] * t["scenario_s_c_bytes"]) / 1024.0, 2)
        exp_inf = round(t["m_model_sram_kb"] + t["m_act_kb"] + t["m_runtime_kb"], 2)
        exp_joint = round(exp_inf + t["m_replay_kb"] + t["m_update_kb"] + exp_cand, 2)
        assert abs(t["m_cand_kb"] - exp_cand) < 1e-6
        assert abs(t["inference_only_ram_kb"] - exp_inf) < 1e-6
        assert abs(t["joint_closed_loop_ram_kb"] - exp_joint) < 1e-6
    assert budget["tiers"][0]["inference_fits"] is True and budget["tiers"][0]["joint_loop_fits"] is False
    assert budget["tiers"][1]["inference_fits"] is True and budget["tiers"][1]["joint_loop_fits"] is False
    assert budget["tiers"][2]["inference_fits"] is True and budget["tiers"][2]["joint_loop_fits"] is True

    for pt in budget["candidate_cache_anchors"]:
        exp_kb = round((pt["lambda_q_per_s"] * pt["delta_s"] * pt["s_c_bytes"]) / 1024.0, 3)
        assert abs(pt["m_candidate_kb"] - exp_kb) < 1e-6


def test_figures_present_and_embargo_pii_clean() -> None:
    for rel in [
        "figures/fig1_138_public_reporting_and_cl_matrix.png",
        "figures/fig2_gateway_edge_resource_budget_coupling.png",
    ]:
        p = MOD_DIR / rel
        assert p.exists() and p.stat().st_size > 40_000

    local_path_pat = re.compile(r"(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\)")
    embargo_pat = re.compile(r"(tao|Tao)[_]survey[_]v8")
    token_pat = re.compile(r"(xsec[_]token|cookie[_]token)")
    for p in MOD_DIR.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".csv", ".json"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not local_path_pat.search(txt), f"Local path leaked in {p}"
            assert not embargo_pat.search(txt), f"Unpublished manuscript ref leaked in {p}"
            assert not token_pat.search(txt), f"Token pattern leaked in {p}"
