#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 08: Reproducible Evidence Audit & Gateway-Edge Resource-Budget Modeling
for Closed-Loop Open-World IoT Intrusion Detection.

Public-Safe Companion Pipeline:
  - Input: Publicly released `Supplementary_Material.pdf` (Table S1: 138 primary studies x 22 columns)
    from https://github.com/Markus2025/open-world-ids-survey (attributed to its original authors).
  - Outputs:
      * results/table_s1_138_verified.{json,csv}
      * results/public_138_reporting_audit.json
      * results/gateway_edge_budget_model.json
      * figures/fig1_138_public_reporting_and_cl_matrix.png  (300 DPI)
      * figures/fig2_gateway_edge_resource_budget_coupling.png (300 DPI)

Zero fabrication & strict binary embedded memory units (1 KB = 1,024 B; 1 MB = 1,024 KB).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np

MOD_DIR = Path(__file__).resolve().parents[1]

STAGE_NAMES = ["Rec", "Cand", "Adap", "Ret", "Eval"]
REQ_NAMES = [
    "A1", "A2", "A3", "A4",
    "B1", "B2", "B3", "B4",
    "C1", "C2", "C3", "C4",
    "D1", "D2", "D3", "D4",
]
REQ_SHORT = {
    "A1": "A1: Cand. ID & TTL",
    "A2": "A2: Admission Authority",
    "A3": "A3: Label Cost & Delay",
    "A4": "A4: Wrong-Adm. Impact",
    "B1": "B1: Update Provenance",
    "B2": "B2: Split Replay/Cache",
    "B3": "B3: Forgetting Conds.",
    "B4": "B4: Auditable Unlearn",
    "C1": "C1: Unknown Protocol",
    "C2": "C2: Splits & Pairings",
    "C3": "C3: Joint Cost Report",
    "C4": "C4: Code+Protocol Pkg",
    "D1": "D1: Rollback Op.",
    "D2": "D2: Harmful Update Def.",
    "D3": "D3: Operating Limits",
    "D4": "D4: Staged Field Eval.",
}

GLYPH_W = {"•": 350.0, "◦": 500.0, "–": 500.0, "P": 556.0, "R": 722.0, "E": 667.0, "M": 889.0}
COL_X = [
    ("Rec", 383.93, 405.49),
    ("Cand", 405.49, 427.05),
    ("Adap", 427.05, 448.61),
    ("Ret", 448.61, 470.17),
    ("Eval", 470.17, 491.73),
    ("CL", 491.73, 513.29),
]
for _idx, _rn in enumerate(REQ_NAMES):
    _x0 = 513.288 + _idx * 18.158
    COL_X.append((_rn, _x0, _x0 + 18.158))


def _unescape_pdf_str(s: str) -> str:
    def repl(m: re.Match[str]) -> str:
        val = int(m.group(1), 8)
        mapping = {
            0o225: "•", 0o226: "–", 0o223: "“", 0o224: "”",
            0o002: "fi", 0o003: "fl", 0o000: "ff", 0o001: "fi",
            0o016: "◦", 0o017: "◦", 0o015: "fl", 0o014: "fi",
            0o013: "ff", 0o034: "–",
        }
        return mapping.get(val, chr(val))
    s = re.sub(r"\\([0-7]{1,3})", repl, s)
    return s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")


def _parse_tj(chunk: str) -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    if chunk.endswith("TJ"):
        inner = chunk[1:chunk.rfind("]")]
        for m in re.finditer(r"(\((?:\\.|[^\\()])*\))|(-?\d+(?:\.\d+)?)", inner):
            if m.group(1):
                out.append(("S", _unescape_pdf_str(m.group(1)[1:-1])))
            else:
                out.append(("K", float(m.group(2))))
    else:
        inner = chunk[:chunk.rfind("Tj")].strip()
        out.append(("S", _unescape_pdf_str(inner[1:-1])))
    return out


def _col_for_x(x: float) -> str | None:
    for name, x0, x1 in COL_X:
        if x0 <= x < x1:
            return name
    return None


def parse_public_table_s1(supp_pdf_path: Path) -> List[Dict[str, Any]]:
    """Bit-exact FlateDecode parser for all 138 primary studies in public Table S1."""
    raw = supp_pdf_path.read_bytes()
    streams = []
    for m in re.finditer(rb"/Length\s+(\d+)\b[^>]*>>\s*stream\r?\n", raw):
        length = int(m.group(1))
        chunk = raw[m.end():m.end() + length]
        try:
            dec = zlib.decompress(chunk).decode("latin1")
            if "513.288" in dec:
                streams.append(dec)
        except Exception:
            pass
    assert len(streams) == 10, f"Expected 10 Table S1 pages, got {len(streams)}"

    rows: List[Dict[str, Any]] = []
    tok_pat = r"/F\d+\s+(\d+(?:\.\d+)?)\s+Tf|(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+Td|(\[(?:(?:\((?:\\.|[^\\()])*\))|[^\]])*\])\s*TJ|(\((?:\\.|[^\\()])*\))\s*Tj"

    for p_idx, st in enumerate(streams, start=2):
        ref_tokens, sym_tokens = [], []
        for bt in re.finditer(r"(?m)^BT\n(.*?)\nET$", st, re.S):
            blk = bt.group(1)
            lx, ly, tx, fsize = 0.0, 0.0, 0.0, 7.9701
            for op in re.finditer(tok_pat, blk):
                if op.group(1) is not None:
                    fsize = float(op.group(1))
                elif op.group(2) is not None:
                    lx += float(op.group(2))
                    ly += float(op.group(3))
                    tx = lx
                else:
                    chunk = (op.group(4) + "TJ") if op.group(4) is not None else (op.group(5) + "Tj")
                    items = _parse_tj(chunk)
                    if tx < 383.9:
                        buf = []
                        for kind, val in items:
                            if kind == "S":
                                buf.append(val)
                            elif kind == "K" and val <= -180:
                                buf.append(" ")
                        txt = "".join(buf).strip()
                        if txt:
                            ref_tokens.append((tx, ly, txt))
                        for kind, val in items:
                            if kind == "S":
                                tx += len(val) * 450.0 * fsize / 1000.0
                            else:
                                tx -= val * fsize / 1000.0
                    else:
                        for kind, val in items:
                            if kind == "S":
                                for ch in val:
                                    if ch in GLYPH_W:
                                        sym_tokens.append((tx, ly, ch))
                                    tx += GLYPH_W.get(ch, 500.0) * fsize / 1000.0
                            else:
                                tx -= val * fsize / 1000.0

        anchors = []
        for x, y, txt in ref_tokens:
            if x < 59.6 and 20 < y < 480:
                m_no = re.match(r"^(\d{1,3})(?:\s+(.*))?$", txt)
                if m_no:
                    anchors.append((y, int(m_no.group(1))))
        anchors.sort(key=lambda z: -z[0])

        for idx_a, (ay, row_no) in enumerate(anchors):
            y_low = anchors[idx_a + 1][0] + 1.5 if idx_a + 1 < len(anchors) else 20.0
            y_high = ay + 3.0
            ref_parts = []
            for x, y, txt in ref_tokens:
                if not (y_low < y <= y_high):
                    continue
                if x < 59.6:
                    m_no = re.match(r"^(\d{1,3})\s+(.*)$", txt)
                    if m_no and int(m_no.group(1)) == row_no:
                        ref_parts.append((-y, x, m_no.group(2)))
                else:
                    ref_parts.append((-y, x, txt))
            ref_parts.sort()
            ref_str = re.sub(r"\s+", " ", " ".join(p[2] for p in ref_parts)).strip()

            cells = {name: "" for name, _, _ in COL_X}
            for x, y, ch in sym_tokens:
                if not (y_low < y <= y_high):
                    continue
                c = _col_for_x(x + 2.0)
                if c is not None:
                    cells[c] += ch
            rows.append({"no": row_no, "page": p_idx, "reference": ref_str, **cells})

    rows.sort(key=lambda r: r["no"])
    assert len(rows) == 138 and [r["no"] for r in rows] == list(range(1, 139))
    assert sum(1 for r in rows if r["Cand"] == "•") == 25
    assert sum(1 for r in rows if r["CL"] == "E") == 14
    assert sum(1 for r in rows if r["CL"] == "M") == 5
    for r in rows:
        for req in REQ_NAMES:
            assert r[req] in {"R", "P", "–"}, f"Invalid req code on S1#{r['no']} {req}={r[req]}"
    return rows


def _short_author_label(ref: str) -> str:
    """Derive concise, unambiguous 'Surname (Acronym/Year)' label directly from Table S1 citation."""
    m_yr = re.search(r"\b(20\d{2})\b", ref)
    yr = m_yr.group(1) if m_yr else ""
    first_chunk = ref.split("“", 1)[0].strip().rstrip(",")
    first_auth = re.split(r",|\band\b", first_chunk)[0].strip()
    first_auth = re.sub(r"\bet\s+al\.?", "", first_auth).strip()
    tokens = [t for t in re.split(r"\s+", first_auth) if t and not t.endswith(".")]
    surname = tokens[-1] if tokens else first_auth
    m_acro = re.search(r"“([A-Za-z][A-Za-z0-9-]{2,12}):", ref)
    tag = m_acro.group(1) if m_acro else yr
    return f"{surname} ({tag})" if tag else surname


def build_public_audit(s1_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def cohort_stats(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(subset)
        reqs = {}
        for req in REQ_NAMES:
            c = Counter(r[req] for r in subset)
            reqs[req] = {
                "R": c["R"], "P": c["P"], "NR": c["–"],
                "R_pct": round(c["R"] / n * 100.0, 1),
                "P_pct": round(c["P"] / n * 100.0, 1),
                "NR_pct": round(c["–"] / n * 100.0, 1),
            }
        return {"n": n, "requirements": reqs}

    cand_rows = [r for r in s1_rows if r["Cand"] == "•"]
    e_rows = [r for r in s1_rows if r["CL"] == "E"]
    m_rows = [r for r in s1_rows if r["CL"] == "M"]

    cl_matrix = []
    for cl_type, group in [("E", e_rows), ("M", m_rows)]:
        for r in group:
            cl_matrix.append({
                "s1_no": r["no"],
                "cl_type": cl_type,
                "label": _short_author_label(r["reference"]),
                "stages": {s: r[s] for s in STAGE_NAMES},
                "codes": {k: r[k] for k in REQ_NAMES},
                "r_count": sum(1 for k in REQ_NAMES if r[k] == "R"),
                "p_count": sum(1 for k in REQ_NAMES if r[k] == "P"),
                "nr_count": sum(1 for k in REQ_NAMES if r[k] == "–"),
            })

    zero_r_reqs = [k for k in REQ_NAMES if sum(1 for r in s1_rows if r[k] == "R") == 0]
    return {
        "source_attribution": "Public Table S1 (Supplementary_Material.pdf) from https://github.com/Markus2025/open-world-ids-survey",
        "corpus_totals": {
            "primary_studies": len(s1_rows),
            "rec_dot": sum(1 for r in s1_rows if r["Rec"] == "•"),
            "cand_dot": len(cand_rows),
            "cand_circle": sum(1 for r in s1_rows if r["Cand"] == "◦"),
            "adap_dot": sum(1 for r in s1_rows if r["Adap"] == "•"),
            "ret_dot": sum(1 for r in s1_rows if r["Ret"] == "•"),
            "eval_dot": sum(1 for r in s1_rows if r["Eval"] == "•"),
            "closed_loop_experimental_E": len(e_rows),
            "closed_loop_method_only_M": len(m_rows),
            "e_share_of_138_pct": round(len(e_rows) / len(s1_rows) * 100.0, 1),
            "e_share_of_25_cand_pct": round(len(e_rows) / len(cand_rows) * 100.0, 1),
            "zero_full_reporting_requirements": zero_r_reqs,
        },
        "cohorts": {
            "all_138": cohort_stats(s1_rows),
            "candidate_handling_25": cohort_stats(cand_rows),
            "closed_loop_E_14": cohort_stats(e_rows),
            "closed_loop_M_5": cohort_stats(m_rows),
        },
        "closed_loop_14plus5_public_matrix": cl_matrix,
    }


def compute_gateway_edge_budget_model() -> Dict[str, Any]:
    """Analytical volatile-memory and label-delay coupling model (1 KB = 1,024 B)."""
    tiers = [
        {
            "name": "MCU / Tiny Gateway (Cortex-M7, 256 KB SRAM)",
            "sram_kb": 256.0, "flash_kb": 512.0,
            "m_model_sram_kb": 8.0, "m_act_kb": 12.0, "m_runtime_kb": 24.0,
            "m_replay_kb": 64.0, "m_update_kb": 96.0,
            "scenario_lambda_q_per_s": 0.5, "scenario_delta_s": 600.0, "scenario_s_c_bytes": 256,
        },
        {
            "name": "Mid-Tier IoT Gateway (512 KB SRAM SoC)",
            "sram_kb": 512.0, "flash_kb": 2048.0,
            "m_model_sram_kb": 32.0, "m_act_kb": 32.0, "m_runtime_kb": 64.0,
            "m_replay_kb": 128.0, "m_update_kb": 160.0,
            "scenario_lambda_q_per_s": 0.5, "scenario_delta_s": 1800.0, "scenario_s_c_bytes": 256,
        },
        {
            "name": "Edge SBC / Micro-Server (RPi 3 B+ / Jetson, 1 GB RAM)",
            "sram_kb": 1024.0 * 1024.0, "flash_kb": 16.0 * 1024.0 * 1024.0,
            "m_model_sram_kb": 256.0, "m_act_kb": 512.0, "m_runtime_kb": 65536.0,
            "m_replay_kb": 4096.0, "m_update_kb": 16384.0,
            "scenario_lambda_q_per_s": 5.0, "scenario_delta_s": 3600.0, "scenario_s_c_bytes": 2048,
        },
    ]
    for t in tiers:
        t["m_cand_kb"] = round((t["scenario_lambda_q_per_s"] * t["scenario_delta_s"] * t["scenario_s_c_bytes"]) / 1024.0, 2)
        t["inference_only_ram_kb"] = round(t["m_model_sram_kb"] + t["m_act_kb"] + t["m_runtime_kb"], 2)
        t["joint_closed_loop_ram_kb"] = round(
            t["inference_only_ram_kb"] + t["m_replay_kb"] + t["m_update_kb"] + t["m_cand_kb"], 2
        )
        t["inference_fits"] = t["inference_only_ram_kb"] <= t["sram_kb"]
        t["joint_loop_fits"] = t["joint_closed_loop_ram_kb"] <= t["sram_kb"]
        t["joint_to_inference_ratio"] = round(t["joint_closed_loop_ram_kb"] / t["inference_only_ram_kb"], 2)

    anchors = []
    for s_label, s_bytes in [("Flow feature record (256 B)", 256), ("Raw packet window (2 KB)", 2048)]:
        for lam in [0.05, 0.5, 5.0]:
            for delta_s, d_lbl in [(60, "1 min"), (600, "10 min"), (3600, "1 hr"), (86400, "24 hr")]:
                mem_kb = (lam * delta_s * s_bytes) / 1024.0
                anchors.append({
                    "granularity": s_label, "s_c_bytes": s_bytes,
                    "lambda_q_per_s": lam, "delta_s": delta_s, "delta_label": d_lbl,
                    "m_candidate_kb": round(mem_kb, 3),
                    "fits_64kb_gw_cache": mem_kb <= 64.0,
                    "fits_256kb_gw_cache": mem_kb <= 256.0,
                })

    return {
        "unit_convention": "Binary embedded memory units: 1 KB = 1,024 B; 1 MB = 1,024 KB",
        "equations": {
            "m_peak": "M_peak = max_t [M_model(t) + M_act(t) + M_cand(t) + M_replay(t) + M_update(t) + M_runtime(t)]",
            "m_candidate": "M_cand ≈ lambda_q * Delta * s_c",
        },
        "note": "Analytical engineering scenario model (not a claimed hardware measurement from reviewed NIDS papers).",
        "tiers": tiers,
        "candidate_cache_anchors": anchors,
    }


def plot_public_figures(audit: Dict[str, Any], budget: Dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.8, "axes.spines.top": False, "axes.spines.right": False})

    # FIGURE 1: 138-Study Public Reporting Compliance + 14 E vs 5 M Table S1 Stage & A1-D4 Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.32]})

    req_stats = audit["cohorts"]["all_138"]["requirements"]
    y_pos = np.arange(len(REQ_NAMES))[::-1]
    r_vals = np.array([req_stats[k]["R_pct"] for k in REQ_NAMES])
    p_vals = np.array([req_stats[k]["P_pct"] for k in REQ_NAMES])
    nr_vals = np.array([req_stats[k]["NR_pct"] for k in REQ_NAMES])

    ax1.barh(y_pos, r_vals, color="#006D70", height=0.72, label="Reported (R)")
    ax1.barh(y_pos, p_vals, left=r_vals, color="#D99B26", height=0.72, label="Partly Reported (P)")
    ax1.barh(y_pos, nr_vals, left=r_vals + p_vals, color="#DCE4EB", height=0.72, label="Not Reported (--)")

    for i, k in enumerate(REQ_NAMES):
        rc, pc = req_stats[k]["R"], req_stats[k]["P"]
        ax1.text(101.2, y_pos[i], f"R={rc} ({r_vals[i]:.1f}%), P={pc}", va="center", ha="left", fontsize=7.5, color="#162B40")
    for sep in [3.5, 7.5, 11.5]:
        ax1.axhline(sep, color="#4A6572", linestyle=":", linewidth=0.9, alpha=0.7)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([REQ_SHORT[k] for k in REQ_NAMES], fontsize=8.0)
    ax1.set_xlim(0, 140)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Share of All 138 Primary Studies (%)")
    ax1.set_title("A. Reporting Compliance Across 138 Studies (Public Table S1)", fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=True, fontsize=7.6, facecolor="white", framealpha=0.95)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    m_rows = audit["closed_loop_14plus5_public_matrix"]
    cols_b = STAGE_NAMES + REQ_NAMES
    grid = np.zeros((len(m_rows), len(cols_b)), dtype=float)
    text_grid = []
    for ri, row in enumerate(m_rows):
        t_row = []
        for ci, c_name in enumerate(cols_b):
            if c_name in STAGE_NAMES:
                sym = row["stages"][c_name]
                val = 3 if sym == "•" else (1 if sym == "◦" else 0)
                t_row.append(sym if sym else "·")
            else:
                code = row["codes"][c_name]
                val = 2 if code == "R" else (1 if code == "P" else 0)
                t_row.append("R" if code == "R" else ("P" if code == "P" else "–"))
            grid[ri, ci] = val
        text_grid.append(t_row)

    cmap = ListedColormap(["#EEF2F6", "#F4C97A", "#00797C", "#2C5E8A"])
    ax2.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=3)
    for ri in range(len(m_rows)):
        for ci in range(len(cols_b)):
            v = grid[ri, ci]
            ax2.text(ci, ri, text_grid[ri][ci], ha="center", va="center", fontsize=6.9,
                     color="white" if v in (2, 3) else "#2B3E50", fontweight="bold" if v in (2, 3) else "normal")

    ax2.axvline(4.5, color="#162B40", linewidth=1.6)
    for gx in [8.5, 12.5, 16.5]:
        ax2.axvline(gx, color="#FFFFFF", linewidth=1.3)
    ax2.axhline(13.5, color="#B91C1C", linewidth=1.8, linestyle="--")

    ax2.set_yticks(np.arange(len(m_rows)))
    ax2.set_yticklabels([f"S1#{r['s1_no']:03d} ({r['cl_type']}) {r['label']}" for r in m_rows], fontsize=7.2)
    ax2.set_xticks(np.arange(len(cols_b)))
    ax2.set_xticklabels(cols_b, fontsize=7.3, rotation=45, ha="right")
    ax2.set_title("B. 14 Experimental (E) vs. 5 Method-Only (M) Closed-Loop Profiles", fontweight="bold", pad=8)
    ax2.text(20.7, 6.5, "14 E\n(0/14 D1=R,\n0/14 C3=R)", fontsize=7.1, color="#006D70", fontweight="bold", va="center", ha="left")
    ax2.text(20.7, 16.0, "5 M\n(Method-only\nclosed loop)", fontsize=7.1, color="#B91C1C", fontweight="bold", va="center", ha="left")
    ax2.set_xlim(-0.5, len(cols_b) - 0.5)

    p_leg = [
        mpatches.Patch(color="#2C5E8A", label="Stage Covered (•)"),
        mpatches.Patch(color="#00797C", label="Reported (R)"),
        mpatches.Patch(color="#F4C97A", label="Partly (P / ◦)"),
        mpatches.Patch(color="#EEF2F6", label="Absent (·) / NR (–)"),
    ]
    ax2.legend(handles=p_leg, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=4, fontsize=7.4, frameon=True)

    fig.tight_layout(rect=[0.0, 0.04, 0.95, 1.0])
    fig.savefig(fig_dir / "fig1_138_public_reporting_and_cl_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # FIGURE 2: Analytical Joint Memory Budget & Gateway-vs-Edge Offload Phase Boundary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)
    t_sub = budget["tiers"][:2]
    x_pos = np.array([0.0, 0.56, 1.52, 2.08])
    w = 0.38
    labels_x = ["MCU (256 KB)\nInference Only", "MCU (256 KB)\nFull Loop (Δ=10m)",
                "Gateway (512 KB)\nInference Only", "Gateway (512 KB)\nFull Loop (Δ=30m)"]

    inf_vals = [t_sub[0]["inference_only_ram_kb"], t_sub[0]["inference_only_ram_kb"],
                t_sub[1]["inference_only_ram_kb"], t_sub[1]["inference_only_ram_kb"]]
    rep_vals = [0.0, t_sub[0]["m_replay_kb"], 0.0, t_sub[1]["m_replay_kb"]]
    upd_vals = [0.0, t_sub[0]["m_update_kb"], 0.0, t_sub[1]["m_update_kb"]]
    cnd_vals = [0.0, t_sub[0]["m_cand_kb"], 0.0, t_sub[1]["m_cand_kb"]]

    ax1.bar(x_pos, inf_vals, width=w, color="#2C5E8A", label="Model + Activations + Runtime")
    ax1.bar(x_pos, rep_vals, width=w, bottom=inf_vals, color="#00797C", label="Replay Memory ($M_{replay}$)")
    b2 = np.array(inf_vals) + np.array(rep_vals)
    ax1.bar(x_pos, upd_vals, width=w, bottom=b2, color="#D99B26", label="On-Device Update ($M_{update}$)")
    b3 = b2 + np.array(upd_vals)
    ax1.bar(x_pos, cnd_vals, width=w, bottom=b3, color="#C8553D", label="Candidate Cache ($M_{cand} = \\lambda_q \\Delta s_c$)")

    totals = b3 + np.array(cnd_vals)
    ratios = [None, t_sub[0]["joint_to_inference_ratio"], None, t_sub[1]["joint_to_inference_ratio"]]
    for xp, tot, rat in zip(x_pos, totals, ratios):
        lbl = f"{tot:.0f} KB" if rat is None else f"{tot:.0f} KB ({rat:.2f}×)"
        ax1.text(xp, tot + 14, lbl, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#162B40")

    ax1.plot([-0.26, 0.84], [256, 256], "--", color="#B91C1C", linewidth=1.6)
    ax1.text(0.0, 268, "256 KB SRAM Ceiling", ha="center", va="bottom", fontsize=7.5, color="#B91C1C", fontweight="bold")
    ax1.plot([1.26, 2.36], [512, 512], "--", color="#B91C1C", linewidth=1.6)
    ax1.text(1.52, 524, "512 KB SRAM Ceiling", ha="center", va="bottom", fontsize=7.5, color="#B91C1C", fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_x, fontsize=7.8)
    ax1.set_xlim(-0.35, 2.45)
    ax1.set_ylim(0, 750)
    ax1.set_ylabel("Peak Volatile RAM Requirement (KB; 1 KB = 1,024 B)")
    ax1.set_title("A. Inference-Only vs. Joint Closed-Loop RAM (Analytical; $\\lambda_q$=0.5/s, $s_c$=256 B)", fontweight="bold", pad=8, fontsize=8.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    lam_grid = np.logspace(-2, 1.5, 300)
    def delta_min(cap_kb: float, s_bytes: float) -> np.ndarray:
        return (cap_kb * 1024.0) / (lam_grid * s_bytes) / 60.0

    d_64_flow = delta_min(64.0, 256.0)
    ax2.loglog(lam_grid, delta_min(64.0, 2048.0), "-", color="#C8553D", lw=2.0, label="64 KB Gateway Cache (2 KB pkt window)")
    ax2.loglog(lam_grid, d_64_flow, "--", color="#D97706", lw=2.0, label="64 KB Gateway Cache (256 B flow record)")
    ax2.loglog(lam_grid, delta_min(256.0, 256.0), "-", color="#006D70", lw=2.0, label="256 KB Gateway Cache (256 B flow record)")
    ax2.loglog(lam_grid, delta_min(4096.0, 2048.0), ":", color="#2C5E8A", lw=2.0, label="4 MB Edge Node Cache (2 KB pkt window)")

    ax2.fill_between(lam_grid, 0.05, np.minimum(d_64_flow, 2000.0), color="#E6F4F4", alpha=0.45)
    ax2.text(0.016, 0.25, "Gateway-Local Cache Feasible\n(≤64 KB flow cache)", fontsize=7.6, color="#005558", fontweight="bold")
    ax2.text(1.4, 420, "Eviction or Edge/Cloud\nOffload Mandatory", fontsize=7.6, color="#991B1B", fontweight="bold")

    ax2.set_xlim(0.01, 30.0)
    ax2.set_ylim(0.1, 2000.0)
    ax2.set_xlabel("Flagged Candidate Arrival Rate $\\lambda_q$ (candidates / s)")
    ax2.set_ylabel("Analyst / Oracle Label Delay $\\Delta$ (minutes)")
    ax2.set_title("B. Gateway-vs.-Edge Offload Boundary ($M_{cand} \\approx \\lambda_q \\Delta s_c$)", fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)
    ax2.grid(True, which="both", linestyle="--", alpha=0.28)

    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    fig.savefig(fig_dir / "fig2_gateway_edge_resource_budget_coupling.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce public 138-study open-world IoT NIDS audit & gateway-edge resource model.")
    parser.add_argument("--supp-pdf", type=str, default=str(MOD_DIR / "data" / "Supplementary_Material.pdf"))
    parser.add_argument("--out-dir", type=str, default=str(MOD_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    s1_rows = parse_public_table_s1(Path(args.supp_pdf))
    audit = build_public_audit(s1_rows)
    budget = compute_gateway_edge_budget_model()

    (res_dir / "table_s1_138_verified.json").write_text(json.dumps(s1_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (res_dir / "public_138_reporting_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (res_dir / "gateway_edge_budget_model.json").write_text(json.dumps(budget, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with open(res_dir / "table_s1_138_verified.csv", "w", newline="", encoding="utf-8") as fp:
        fnames = ["no", "page", "reference", "Rec", "Cand", "Adap", "Ret", "Eval", "CL"] + REQ_NAMES
        w = csv.DictWriter(fp, fieldnames=fnames)
        w.writeheader()
        w.writerows(s1_rows)

    plot_public_figures(audit, budget, out_dir)
    print(f"[OK] Module 08 reproduced: 138 studies ({audit['corpus_totals']['closed_loop_experimental_E']} E / {audit['corpus_totals']['closed_loop_method_only_M']} M), 2 figures (300 DPI).")


if __name__ == "__main__":
    main()
