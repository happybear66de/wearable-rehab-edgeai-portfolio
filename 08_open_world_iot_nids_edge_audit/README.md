# Module 08: Reproducible Evidence Audit & Gateway–Edge Resource-Budget Modeling for Open-World IoT NIDS

## Research Problem & Motivation
Deploying closed-loop open-world intrusion detection on resource-constrained IoT gateways requires budgeting volatile SRAM **jointly** across inference weights/activations, staged candidate caching, continual-learning replay buffers, on-device update workspaces, and RTOS/network runtime overhead. Existing literature frequently measures inference footprint in isolation (e.g., tens to hundreds of kilobytes) without accounting for candidate backlog under non-zero analyst label delay.

## Methodology & Public-Safe Design
1. **Bit-Exact Programmatic Corpus Audit (`138` Primary Studies × `22` Columns)**:
   - Parses the publicly released `Table S1` coding dataset (`Supplementary_Material.pdf` from [`Markus2025/open-world-ids-survey`](https://github.com/Markus2025/open-world-ids-survey)) directly from raw LaTeX FlateDecode PDF streams, verifying exact symbol parity (`326` stage bullets, `7` partial-stage circles, `2,208` operational reporting cells across `A1–D4`).
   - Strictly uses **publicly released data only** (no unpublished manuscript text).
2. **Analytical Gateway–Edge Memory & Label-Delay Coupling Model**:
   - Formulates peak volatile memory across concurrent closed-loop stages:
     $$M_{\mathrm{peak}} = \max_{t}\!\left[M_{\mathrm{model}}(t) + M_{\mathrm{act}}(t) + M_{\mathrm{cand}}(t) + M_{\mathrm{replay}}(t) + M_{\mathrm{update}}(t) + M_{\mathrm{runtime}}(t)\right]$$
   - Couples candidate-cache pressure multiplicatively with flagged-candidate arrival rate $\lambda_q$, analyst delay $\Delta$, and per-candidate retention footprint $s_c$:
     $$M_{\mathrm{cand}}(\lambda_q, \Delta, s_c) \approx \lambda_q \,\Delta\, s_c$$
   - Evaluates three hardware tiers (binary units: `1 KB = 1,024 B`, `1 MB = 1,024 KB`): Cortex-M7 MCU (`256 KB` SRAM), Mid-Tier IoT Gateway (`512 KB` SRAM), and Edge SBC (`1 GB` RAM).

## Key Verified Findings
- **Reporting Gaps Across 138 Studies**: `7 / 16` operational requirements exhibit **`0 / 138 (0.0%)`** full reporting (`A1, A2, A4, B1, D1, D3, D4`). Among the **14 experimentally closed-loop (`E`)** studies (`10.1%` of 138; `56.0%` of 25 candidate-handling studies), `0 / 14` report joint cost (`C3 = R`), `0 / 14` separate replay and candidate budgets (`B2 = R`), and `0 / 14` implement post-deployment rollback (`D1 = R`).
- **Gateway–Edge Placement Boundary (Analytical)**: While a `256 KB` MCU and `512 KB` gateway comfortably fit inference-only footprints (`44 KB` and `128 KB`), co-locating replay, on-device update workspace, and candidate cache (`λ_q = 0.5 cand/s`, `s_c = 256 B`) amplifies volatile RAM by **`6.34×` (`279 KB`, `Δ = 10 min`)** and **`5.01×` (`641 KB`, `Δ = 30 min`)**, overflowing local SRAM and mandating gateway–edge stage splitting.

## Reproduction
```bash
python3 src/reproduce_edge_nids_audit.py
pytest -v tests/test_edge_nids_audit.py
```

## Attribution
The `Table S1` primary-study coding PDF (`data/Supplementary_Material.pdf`) is sourced from the public repository [`https://github.com/Markus2025/open-world-ids-survey`](https://github.com/Markus2025/open-world-ids-survey) (Tao Zhang, Pushpendu Kar, Alejandro Guerra Manzanares, and Heng Yu, UNNC). This module provides an independent reproducible parsing pipeline, automated verification suite, and analytical edge resource-budget model built atop that public dataset.
