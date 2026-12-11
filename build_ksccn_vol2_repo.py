#!/usr/bin/env python3
"""
Replication & Dataset Builder for:
From Promise to Practice, Volume II: Operationalising Interlocking AI Pathways,
Empirical Calibration, and Contingency Statecraft in South Asia (2027-2035)
Dr Syed Muntasir Mamun (ORCID: 0000-0001-6845-2853)
Audit Cutoff: 11 December 2026 (Asia/Dhaka)
"""

import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = "ksccn-promise-to-practice-vol2"
DATA_DIR = os.path.join(OUT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

def pmt(rate: float, nper: int, pv: float) -> float:
    return pv * (rate * (1.0 + rate) ** nper) / ((1.0 + rate) ** nper - 1.0)

def main() -> None:
    # ------------------------------------------------------------------
    # 1. Oxford Insights GARI 2025 (Audited + Algebraically Recovered Weights)
    # ------------------------------------------------------------------
    w_oi = np.array([0.10, 0.25, 0.15, 0.15, 0.25, 0.10])
    sl_comp = round(float(np.array([72.50, 44.09, 56.63, 43.99, 33.31, 39.09]) @ w_oi), 2)
    bt_comp = round(float(np.array([12.00, 36.49, 51.04, 73.11, 28.24, 33.79]) @ w_oi), 2)
    mv_comp = round(6.0 * 40.60 - (48.37 + sl_comp + 45.38 + bt_comp + 38.50), 2)

    oi_df = pd.DataFrame(
        [
            ("India", 27, 66.55, 96.00, 63.31, 64.03, 79.07, 54.85, 59.46, "Tier 1 (Role-modelling)", "Audited_PDF"),
            ("Bangladesh", 75, 48.37, 69.00, 39.02, 63.93, 82.78, 26.97, 29.64, "Tier 1 (Role-modelling)", "Audited_PDF"),
            ("Sri Lanka", 80, sl_comp, 72.50, 44.09, 56.63, 43.99, 33.31, 39.09, "Tier 2 (Advancing)", "Derived_From_PDF_Pillars"),
            ("Pakistan", 81, 45.38, 61.50, 41.23, 61.25, 36.51, 36.95, 50.21, "Tier 1 (Role-modelling)", "Audited_PDF"),
            ("Bhutan", 101, bt_comp, 12.00, 36.49, 51.04, 73.11, 28.24, 33.79, "Tier 3 (Establishing)", "Derived_From_PDF_Pillars"),
            ("Nepal", 106, 38.50, 49.50, np.nan, np.nan, np.nan, np.nan, np.nan, "Tier 3 (Establishing)", "Audited_Composite_Only"),
            ("Maldives", 143, mv_comp, 8.00, np.nan, np.nan, np.nan, np.nan, np.nan, "Tier 5 (Building)", "Implied_From_Vol1_Peer_Mean"),
            ("Afghanistan", 188, 15.72, 0.00, np.nan, np.nan, np.nan, np.nan, np.nan, "Tier 5 (Building)", "Audited_Composite_Only"),
        ],
        columns=[
            "economy", "global_rank_of_195", "composite_score",
            "policy_capacity_10pct", "ai_infrastructure_25pct", "governance_15pct",
            "public_adoption_15pct", "dev_diffusion_25pct", "resilience_10pct",
            "itu_gci_2024_tier", "epistemic_source",
        ],
    )
    oi_df.to_csv(os.path.join(DATA_DIR, "01_oxford_insights_gari_2025.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. World Bank SAEU Oct 2026 Cloud, GPU, and WBES India-US Baselines
    # ------------------------------------------------------------------
    cloud_gpu_df = pd.DataFrame(
        [
            ("USA", 80.0, 80.4, 0.9, 1.9, 16.7, 213, 0.64),
            ("CHN", 64.0, 21.1, 63.9, 0.5, 14.6, 253, 0.18),
            ("Other_AEs", 18.0, 62.2, 3.8, 11.3, 22.8, 182, 0.25),
            ("Other_EMDEs", 7.0, 63.3, 8.3, 3.8, 24.6, 196, 0.05),
            ("SAR", 4.0, 78.8, 0.8, 1.0, 19.4, 18, 0.01),
        ],
        columns=[
            "region_group", "local_cloud_share_pct", "provider_usa_pct",
            "provider_chn_pct", "provider_jpn_pct", "provider_others_pct",
            "gpu_clusters_2025", "gpu_clusters_per_million",
        ],
    )
    cloud_gpu_df.to_csv(os.path.join(DATA_DIR, "02a_wbg_saeu2026_cloud_gpu.csv"), index=False)

    wbes_iu_df = pd.DataFrame(
        [
            ("Uses_Any_AI_Pct", 23.36, 42.68),
            ("AI_Adoption_Index_Overall", 0.27, 0.85),
            ("AI_Adoption_Index_Small_5_19", 0.23, 0.55),
            ("AI_Adoption_Index_Medium_20_99", 0.37, 1.39),
            ("AI_Adoption_Index_Large_100plus", 0.31, 1.54),
            ("AI_Adoption_Index_Manufacturing", 0.27, 0.82),
            ("AI_Adoption_Index_Services", 0.26, 0.85),
        ],
        columns=["metric", "india_n1355", "usa_n392_401"],
    )
    wbes_iu_df.to_csv(os.path.join(DATA_DIR, "02b_wbes_ai_india_vs_us_2026.csv"), index=False)

    # ------------------------------------------------------------------
    # 3. Workstream 1: Harmonised Non-India WBES-AI Sampling & Power
    # ------------------------------------------------------------------
    ws1_df = pd.DataFrame(
        [
            ("Bangladesh", 2022, "BGD_2022_WBES_v01_M", 998, 650, 100, 750, 2.86, 13.6, "Audited_Frame"),
            ("Pakistan", 2022, "PAK_2022_WBES_v01_M", 1300, 800, 0, 800, 2.93, 13.2, "Audited_Frame"),
            ("Sri Lanka", 2025, "LKA_2025_WBES_v01_M", 607, 475, 125, 600, 3.45, 14.8, "Audited_Frame"),
            ("Nepal", 2023, "NPL_2023_WBES_v01_M", 582, 420, 50, 470, 3.28, 16.7, "Audited_Frame"),
            ("Bhutan", 2024, "BTN_2024_WBES_v01_M", 155, 125, 175, 300, 4.04, 18.7, "Audited_Frame"),
            ("Maldives", 2025, "MDV_2025_WBES_v01_M", 180, 140, 110, 250, 4.30, 19.9, "Planning_Assumption_N_Undisclosed"),
        ],
        columns=[
            "economy", "base_year", "wbes_id", "n_base", "cati_recontact",
            "fresh_topup", "target_n", "achieved_moe_pp", "mde_binary_pp", "frame_status",
        ],
    )
    ws1_df.to_csv(os.path.join(DATA_DIR, "03_workstream1_wbes_ai_sampling.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. Workstream 3: EPI/EVI Observatory Q4 2026 + Dirichlet Sensitivity
    #    (Seed 20261210 preserved sequentially through Section 7 for exact MC reproduction)
    # ------------------------------------------------------------------
    np.random.seed(20261210)
    obs = pd.DataFrame(
        {
            "country": ["India", "Bangladesh", "Sri Lanka", "Pakistan", "Nepal", "Bhutan", "Maldives"],
            "epi_export_scale": [88.0, 42.0, 52.0, 66.0, 40.0, 22.0, 20.0],
            "epi_ai_readiness": [66.55, 48.37, 45.60, 45.38, 38.50, 39.38, 26.37],
            "epi_local_ecosystem": [86.0, 34.0, 42.0, 46.0, 28.0, 24.0, 12.0],
            "epi_dpi_trade_rails": [90.0, 68.0, 55.0, 52.0, 45.0, 62.0, 54.0],
            "evi_foreign_api_dep": [48.0, 84.0, 82.0, 80.0, 88.0, 86.0, 96.0],
            "evi_token_tax": [38.0, 48.0, 68.0, 46.0, 44.0, 88.0, 96.0],
            "evi_fx_debt_stress": [42.0, 68.0, 86.0, 82.0, 54.0, 74.0, 96.0],
            "evi_switching_lockin": [44.0, 78.0, 74.0, 76.0, 82.0, 76.0, 92.0],
        }
    )
    w_obs = np.array([0.30, 0.25, 0.25, 0.20])
    Xe = obs.iloc[:, 1:5].values
    Xv = obs.iloc[:, 5:9].values
    obs["epi_composite"] = np.round(Xe @ w_obs, 2)
    obs["evi_composite"] = np.round(Xv @ w_obs, 2)
    obs["sovereign_ratio_epi_evi"] = np.round(obs["epi_composite"] / obs["evi_composite"], 2)
    obs["quadrant"] = np.where(
        (obs["epi_composite"] >= 50) & (obs["evi_composite"] < 50),
        "Q1: Sovereign-Compatible",
        np.where(
            (obs["epi_composite"] >= 50) & (obs["evi_composite"] >= 50),
            "Q2: Fragile/API-Dependent",
            np.where(
                (obs["epi_composite"] < 50) & (obs["evi_composite"] < 50),
                "Q3: Autarkic Stagnation",
                "Q4: Systemic Subordination",
            ),
        ),
    )
    obs.to_csv(os.path.join(DATA_DIR, "04_workstream3_epi_evi_q4_2026.csv"), index=False)

    # 5,000-draw Dirichlet rank stability test
    n_dir = 5000
    W_sim_e = np.random.dirichlet(w_obs * 40, size=n_dir)
    W_sim_v = np.random.dirichlet(w_obs * 40, size=n_dir)
    r_e0 = stats.rankdata(-obs["epi_composite"])
    r_v0 = stats.rankdata(-obs["evi_composite"])
    taus_e = [stats.kendalltau(r_e0, stats.rankdata(-(Xe @ W_sim_e[s]))).statistic for s in range(n_dir)]
    taus_v = [stats.kendalltau(r_v0, stats.rankdata(-(Xv @ W_sim_v[s]))).statistic for s in range(n_dir)]

    # ------------------------------------------------------------------
    # 7. BSAIF Correlated Macro-Crisis Monte Carlo (10,000 trials, Gaussian Copula)
    #    Computed immediately after Dirichlet draws to match published Vol II RNG sequence
    # ------------------------------------------------------------------
    N_mc = 10000
    corr = np.array(
        [
            [1.00, -0.45, 0.50, 0.00],
            [-0.45, 1.00, -0.25, 0.15],
            [0.50, -0.25, 1.00, 0.00],
            [0.00, 0.15, 0.00, 1.00],
        ]
    )
    U = stats.norm.cdf(np.random.normal(size=(N_mc, 4)) @ np.linalg.cholesky(corr).T)
    fx_c = stats.beta.ppf(U[:, 0], 2.0, 5.0) * 0.45
    u_v1 = stats.triang.ppf(U[:, 1], (0.78 - 0.52) / 0.38, loc=0.52, scale=0.38)
    u_v2 = stats.triang.ppf(U[:, 1], (0.80 - 0.64) / 0.28, loc=0.64, scale=0.28)
    pwr_c = np.clip(stats.norm.ppf(U[:, 2], 1.08, 0.08), 0.95, 1.38)
    si_c = 3.5 + U[:, 3] * 2.0

    ds_v1 = pmt(0.0606, 12, 180.0)
    rev_b = 1.80 * ds_v1 + 10.07 + 9.50 + 14.00
    ds_h = pmt(0.0525, 15, 105.0) + pmt(0.0625, 7, 45.0)
    ds_p1 = pmt(0.0550, 12, 22.5)

    mc_rows = []
    for lbl, usd_s, u_a, pwr0, om0, sf0, ds, r0, eq in [
        ("Regime_1_Unhedged_10MW", 0.10, u_v1, 10.07, 9.50, 14.0, ds_v1, rev_b, 75.0),
        ("Regime_2_Vol1_Baseline_10MW", 0.457, u_v1, 10.07, 9.50, 14.0, ds_v1, rev_b, 75.0),
        ("Regime_3A_Vol2_Hardened_10MW", 0.62, u_v2, 7.85, 9.50, 12.5, ds_h, rev_b, 90.0),
        ("Regime_3B_Vol2_Phase1_2MW", 0.62, u_v2, 1.57, 2.20, 2.50, ds_p1, rev_b * 0.20 * 1.05, 13.5),
    ]:
        rev = r0 * (u_a / 0.80) * (usd_s + (1.0 - usd_s) / (1.0 + fx_c))
        cfads = rev - pwr0 * (0.35 + 0.65 * (u_a / 0.80)) * pwr_c - om0 - sf0 * (5.0 / si_c)
        dscr = cfads / ds
        mc_rows.append(
            (
                lbl,
                round(ds, 2),
                round(float(np.mean(dscr)), 2),
                round(float(np.median(dscr)), 2),
                round(float(np.percentile(dscr, 5)), 2),
                round(float(np.percentile(dscr, 1)), 2),
                round(float(np.mean(dscr < 1.20) * 100.0), 2),
                round(float(np.mean(dscr < 1.00) * 100.0), 2),
                round(float(np.mean((cfads - ds) / eq) * 100.0), 1),
            )
        )
    pd.DataFrame(
        mc_rows,
        columns=[
            "regime", "annual_ds_musd", "mean_dscr", "median_dscr",
            "p5_dscr", "p1_dscr", "prob_breach_120_pct", "prob_default_100_pct",
            "mean_equity_yield_pct",
        ],
    ).to_csv(os.path.join(DATA_DIR, "07_bsaif_correlated_mc_summary.csv"), index=False)

    # ------------------------------------------------------------------
    # 5. Spectral Institutional Networks & Cellular Sheaf Calibration
    # ------------------------------------------------------------------
    pd.DataFrame(
        [
            ("Bangladesh_Trade_Investment_AI_Graph", "State_0_Pre2025_Siloed", 26, 28, 0.0173, 0.0510, 57.80),
            ("Bangladesh_Trade_Investment_AI_Graph", "State_1_Dec2026_Actual", 26, 31, 0.2303, 0.2228, 4.34),
            ("Bangladesh_Trade_Investment_AI_Graph", "State_2_2028_TADV_Target", 26, 47, 0.7928, 0.3227, 1.26),
            ("Dhaka_Chattogram_Spatial_Topology", "Enclave_BHTPA_Parks", 12, 12, 0.0231, 0.0398, 43.29),
            ("Dhaka_Chattogram_Spatial_Topology", "Permeable_City_AI_Lattice", 12, 27, 0.5307, 0.3647, 1.88),
            ("BBIN_4Country_Energy_Compute_Corridor", "Dec2026_Saturated_Grid", 8, 8, 0.0996, 0.5295, 10.04),
            ("BBIN_4Country_Energy_Compute_Corridor", "2029_Hydro_Compute_Sheaf", 8, 14, 1.4113, 0.6079, 0.71),
        ],
        columns=[
            "topology", "network_state", "nodes", "edges",
            "fiedler_lambda_2", "normalized_lambda_2", "relaxation_proxy_inv_lambda_2",
        ],
    ).to_csv(os.path.join(DATA_DIR, "05a_spectral_institutional_networks.csv"), index=False)

    core_edges = [
        ("InvestBD <-> BHTPA (Act 104/2026 exclusion)", 0, 1, 35.0, "Investment_Park_Exclusion_Loop"),
        ("BHTPA <-> BEPZA (Separate park/EPZ statutes)", 1, 2, 20.0, "Investment_Park_Exclusion_Loop"),
        ("BEPZA <-> BSW_NBR (Live BSW CLP link)", 2, 3, 0.0, "Investment_Park_Exclusion_Loop"),
        ("BSW_NBR <-> BB_FXTMS (EXP/CBMS manual seam)", 3, 4, 25.0, "Trade_FX_Data_Seam"),
        ("BB_FXTMS <-> NDMA (Data residency vs FX API)", 4, 5, 15.0, "Trade_FX_Data_Seam"),
        ("NDMA <-> InvestBD (PMO co-anchored)", 5, 0, 0.0, "Trade_FX_Data_Seam"),
        ("InvestBD <-> BSW_NBR (Live BSW link)", 0, 3, 0.0, "Aligned_Interface"),
    ]

    # Base scale=1.0 edge-level attribution
    B1 = np.zeros((14, 12))
    for i, (_, u, v, deg, _) in enumerate(core_edges):
        th = np.deg2rad(deg)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        B1[2 * i : 2 * i + 2, 2 * u : 2 * u + 2] = -np.eye(2)
        B1[2 * i : 2 * i + 2, 2 * v : 2 * v + 2] = R
    vals1, vecs1 = np.linalg.eigh(B1.T @ B1)
    cb1 = B1 @ vecs1[:, 0]
    tot_en1 = float(np.sum(cb1 ** 2))
    edge_rows = []
    for i, (lbl, _, _, deg, cluster) in enumerate(core_edges):
        e_en = float(np.sum(cb1[2 * i : 2 * i + 2] ** 2))
        edge_rows.append((i + 1, lbl, cluster, deg, round(e_en, 6), round(e_en / tot_en1 * 100.0, 1)))
    pd.DataFrame(
        edge_rows,
        columns=["edge_id", "statutory_interface", "obstruction_cluster", "rotation_deg", "dirichlet_energy", "obstruction_share_pct"],
    ).to_csv(os.path.join(DATA_DIR, "05b_bangladesh_sheaf_obstruction_edges.csv"), index=False)

    # Rotation-angle robustness sweep
    sweep_rows = []
    base_deg = np.array([e[3] for e in core_edges])
    for sc in [0.0, 0.25, 0.50, 1.00, 1.50, 2.00]:
        ang = np.deg2rad(base_deg * sc)
        B = np.zeros((14, 12))
        for i, (_, u, v, _, _) in enumerate(core_edges):
            R = np.array([[np.cos(ang[i]), -np.sin(ang[i])], [np.sin(ang[i]), np.cos(ang[i])]])
            B[2 * i : 2 * i + 2, 2 * u : 2 * u + 2] = -np.eye(2)
            B[2 * i : 2 * i + 2, 2 * v : 2 * v + 2] = R
        vals, vecs = np.linalg.eigh(B.T @ B)
        h0 = int(np.sum(vals < 1e-8))
        cb = B @ vecs[:, 0]
        en = [float(np.sum(cb[2 * i : 2 * i + 2] ** 2)) for i in range(7)]
        tot = sum(en)
        sweep_rows.append(
            (
                sc,
                round(float(base_deg.max() * sc), 1),
                h0,
                round(float(max(0.0, vals[0])), 5),
                round(sum(en[:3]) / tot * 100.0, 1) if tot > 1e-9 else 0.0,
                round(sum(en[3:6]) / tot * 100.0, 1) if tot > 1e-9 else 0.0,
            )
        )
    pd.DataFrame(
        sweep_rows,
        columns=[
            "scale_factor", "max_angle_deg", "dim_H0", "lambda_min_LF",
            "investbd_bhtpa_bepza_loop_pct", "bsw_fxtms_ndma_loop_pct",
        ],
    ).to_csv(os.path.join(DATA_DIR, "05c_bangladesh_sheaf_obstruction_sweep.csv"), index=False)

    # ------------------------------------------------------------------
    # 6. BBIN 12-Month Hydro-Compute Dispatch
    # ------------------------------------------------------------------
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    hours = np.array([744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744], dtype=float)
    bt_h = np.array([450, 425, 480, 750, 1350, 2250, 2850, 2900, 2550, 1700, 950, 600], dtype=float)
    bt_d = np.array([1450, 1477, 1320, 1050, 900, 820, 800, 810, 840, 950, 1180, 1380], dtype=float)
    np_s = np.array([0, 0, 0, 0, 120, 200, 200, 200, 200, 180, 80, 0], dtype=float)
    lb = np.array([68, 68, 68, 70, 122, 132, 132, 132, 132, 122, 76, 70], dtype=float)
    lb = lb * (876000.0 / np.sum(lb * hours))
    pd.DataFrame(
        {
            "month": months,
            "hours": hours.astype(int),
            "bhutan_hydro_mw": bt_h.astype(int),
            "bhutan_demand_mw": bt_d.astype(int),
            "bhutan_net_mw": (bt_h - bt_d).astype(int),
            "nepal_corridor_2029_mw": np_s.astype(int),
            "case_a_rigid_mw": 100.0,
            "case_b_dynamic_mw": np.round(lb, 1),
        }
    ).to_csv(os.path.join(DATA_DIR, "06_bbin_12month_hydro_compute_dispatch.csv"), index=False)

    # ------------------------------------------------------------------
    # 8. Live Dec 2026 Debt-for-Compute Swaps
    # ------------------------------------------------------------------
    sw_rows = []
    for name, mech, face, px, c_old, c_new, tenor, grant, sh in [
        ("Pakistan_2051_8875_Tender", "Barbados_Style_Coupon_Compression", 300.0, 0.925, 0.08875, 0.0515, 15, 25.0, 0.65),
        ("Sri_Lanka_Voluntary_MLB_Bilateral", "MFC_Safe_Voluntary_Buyback_PCG", 250.0, 0.930, 0.08500, 0.0495, 15, 20.0, 0.65),
        ("Maldives_Bilateral_Private", "2Step_Convertible_Guarantee_Grant", 150.0, 0.950, 0.09250, 0.0450, 15, 25.0, 0.70),
    ]:
        new_p = face * px * 1.025
        ann_s = face * c_old - new_p * c_new
        sw_rows.append(
            (
                name, mech, face, round(px * 100.0, 1), round(new_p, 1), round(face - new_p, 1),
                round(c_old * 100.0, 3), round(c_new * 100.0, 2), int(round((c_old - c_new) * 10000)),
                round(ann_s, 2), round(ann_s * tenor, 1), grant,
                round(ann_s * sh + grant / tenor, 2), round(ann_s * (1.0 - sh), 2),
            )
        )
    pd.DataFrame(
        sw_rows,
        columns=[
            "country_tranche", "mechanism", "face_musd", "buyback_cents", "new_debt_musd",
            "principal_cut_musd", "old_rate_pct", "new_allin_pct", "spread_bps",
            "annual_int_savings_musd", "cum_15y_savings_musd", "convertible_grant_musd",
            "compute_trust_musd_yr", "treasury_relief_musd_yr",
        ],
    ).to_csv(os.path.join(DATA_DIR, "08_debt_for_compute_swaps_dec2026.csv"), index=False)

    # ------------------------------------------------------------------
    # 9. South Asian Token Tax FX Outflow Simulation (100M queries/month)
    # ------------------------------------------------------------------
    tok_rows = []
    for lang, r_g, r_r, note in [
        ("Hindi (hin_Deva)", 1.57, 1.31, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Nepali (npi_Deva)", 1.62, 1.53, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Urdu (urd_Arab)", 1.66, 1.53, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Bengali (ben_Beng)", 1.72, 1.21, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Tamil (tam_Taml)", 1.98, 1.47, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Sinhala (sin_Sinh)", 2.76, 1.65, "FertiScope 50-sent FLORES-200; SinLlama adapted proxy"),
        ("Odia (ory_Orya)", 5.01, 1.43, "FLORES-200 2,009 sentences; Sarvam-30B/105B"),
        ("Santali (sat_Olck)", 13.72, 1.81, "FLORES-200 2,009 sentences; Sarvam -86.8%"),
        ("Dzongkha (dzo_Tibt)", 9.05, 1.00, "Wangchuk & Gonsalves 2025 NSL 0.1105 vs o200k_base"),
        ("Dhivehi (dv_Thaa)", np.nan, np.nan, "Excluded from FLORES-200; 90.6M-token CC-BY-4.0 HF corpus"),
    ]:
        if pd.notna(r_g):
            c_g_raw = 3.60 * r_g
            c_r_raw = 0.504 * r_r
            tok_rows.append(
                (lang, r_g, r_r, round(c_g_raw, 2), round(3.60 * (r_g - 1.0), 2), round(c_r_raw, 2), round(c_g_raw - c_r_raw, 2), note)
            )
        else:
            tok_rows.append((lang, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, note))
    pd.DataFrame(
        tok_rows,
        columns=[
            "language", "gpt4o_token_ratio", "regional_slm_ratio",
            "gpt4o_fx_bill_musd_yr", "pure_token_tax_musd_yr",
            "regional_slm_cost_musd_yr", "fx_saved_musd_yr", "benchmark_source",
        ],
    ).to_csv(os.path.join(DATA_DIR, "09_south_asia_token_tax_fx_sim.csv"), index=False)

    # ------------------------------------------------------------------
    # 10. Workstream 5: Stepped-Wedge CRT Power (Hussey-Hughes vs Kenny et al. 2022 ETI)
    # ------------------------------------------------------------------
    sw_crt_rows = []
    for I, T, m in [(24, 5, 50), (36, 5, 50), (36, 5, 100), (48, 5, 100)]:
        S = T - 1
        q = I // S
        rho = 0.05
        V_inv = np.linalg.inv(((1.0 - rho) / m) * np.eye(T) + rho * np.ones((T, T)))
        Xc = np.zeros((I * T, T + 1))
        Xe = np.zeros((I * T, T + S))
        for i in range(I):
            si = i // q
            for t in range(T):
                r = i * T + t
                Xc[r, t] = 1.0
                Xe[r, t] = 1.0
                if t - si >= 1:
                    Xc[r, T] = 1.0
                    Xe[r, T + (t - si) - 1] = 1.0
        Ic = sum(Xc[i * T : (i + 1) * T].T @ V_inv @ Xc[i * T : (i + 1) * T] for i in range(I))
        Ie = sum(Xe[i * T : (i + 1) * T].T @ V_inv @ Xe[i * T : (i + 1) * T] for i in range(I))
        vh = float(np.linalg.inv(Ic)[T, T])
        ct = np.zeros(T + S)
        ct[T:] = 1.0 / S
        ve = float(ct @ np.linalg.inv(Ie) @ ct)
        zs = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
        sw_crt_rows.append(
            (I, T, m, I * T * m, rho, round(zs * np.sqrt(vh), 3), round(zs * np.sqrt(ve), 3), round(ve / vh, 2))
        )
    pd.DataFrame(
        sw_crt_rows,
        columns=[
            "clusters_I", "waves_T", "obs_per_cluster_wave_m", "total_N", "icc",
            "mde_hh_const_sd", "mde_kenny_eti_tate_sd", "variance_inflation_factor",
        ],
    ).to_csv(os.path.join(DATA_DIR, "10_workstream5_sw_crt_power.csv"), index=False)

    # ------------------------------------------------------------------
    # 11. Runtime Agent Reliability, Fisher-Rao Welfare Drift, Hill Diversity
    # ------------------------------------------------------------------
    rel_rows = []
    for p in [0.02, 0.05, 0.08, 0.15, 0.22]:
        for n in [1, 3, 5, 8, 10, 12, 15]:
            p_eff = p * (1.0 - 0.90)
            rel_rows.append((round(p * 100, 1), n, round((1.0 - p) ** n * 100.0, 1), round((1.0 - p_eff) ** n * 100.0, 1)))
    pd.DataFrame(
        rel_rows,
        columns=["step_error_rate_pct", "workflow_steps_n", "unmonitored_reliability_pct", "guarded_c90_reliability_pct"],
    ).to_csv(os.path.join(DATA_DIR, "11a_agent_reliability_curves.csv"), index=False)

    fr_rows = []
    for lbl, m1, s1, m2, s2 in [
        ("Normal seasonal drift", 0.0, 1.0, 0.08, 1.02),
        ("Moderate inflation shock", 0.0, 1.0, 0.25, 1.10),
        ("Severe flood/rural income shock", 0.0, 1.0, 0.55, 1.25),
        ("Extreme regime shift", 0.0, 1.0, 1.00, 1.45),
    ]:
        val = 1.0 + ((m1 - m2) ** 2 + 2.0 * (s1 - s2) ** 2) / (4.0 * s1 * s2)
        d_fr = float(np.sqrt(2.0) * np.arccosh(val))
        excl_pp = float((stats.norm.cdf(-0.5, loc=m1, scale=s1) - stats.norm.cdf(-0.5, loc=m2, scale=s2)) * 100.0)
        fr_rows.append((lbl, m2, s2, round(d_fr, 4), round(excl_pp, 2), "TRIGGERED" if d_fr >= 0.35 else "PASS"))
    pd.DataFrame(
        fr_rows,
        columns=["shock_scenario", "shifted_mu", "shifted_sigma", "fisher_rao_nats", "eligibility_drop_pp", "kill_switch_035_status"],
    ).to_csv(os.path.join(DATA_DIR, "11b_fisher_rao_welfare_drift.csv"), index=False)

    hill_rows = []
    for lbl, pis in [
        ("Foreign Black-Box Monoculture (Status Quo)", [0.92, 0.05, 0.03]),
        ("Duopoly Foreign API (No Local Models)", [0.60, 0.35, 0.05]),
        ("KSCCN Dual-Core Balanced (4-Model Commons)", [0.35, 0.25, 0.20, 0.20]),
        ("KSCCN Multilingual 5-Model Federation", [0.28, 0.22, 0.20, 0.15, 0.15]),
    ]:
        p_arr = np.array(pis)
        d1 = float(np.exp(-np.sum(p_arr * np.log(p_arr))))
        d2 = float(1.0 / np.sum(p_arr ** 2))
        hill_rows.append((lbl, len(pis), round(d1, 2), round(d2, 2), "PASS" if d2 >= 2.5 else "BREACH"))
    pd.DataFrame(
        hill_rows,
        columns=["portfolio_regime", "num_models", "hill_q1_shannon", "hill_q2_inv_simpson", "reserve_threshold_2_5_status"],
    ).to_csv(os.path.join(DATA_DIR, "11c_hill_semantic_diversity.csv"), index=False)

    # ------------------------------------------------------------------
    # Write SHA-256 Manifest & README.md
    # ------------------------------------------------------------------
    manifest = {
        "title": "From Promise to Practice, Volume II (2027-2035) - Replication Datasets",
        "author": "Dr Syed Muntasir Mamun",
        "orcid": "0000-0001-6845-2853",
        "volume_i_doi": "10.5281/zenodo.24857987",
        "audit_cutoff": "2026-12-11 (Asia/Dhaka)",
        "dirichlet_rank_stability_5000_draws": {
            "epi_mean_kendall_tau": round(float(np.mean(taus_e)), 4),
            "epi_p5_kendall_tau": round(float(np.percentile(taus_e, 5)), 4),
            "evi_mean_kendall_tau": round(float(np.mean(taus_v)), 4),
            "evi_p5_kendall_tau": round(float(np.percentile(taus_v, 5)), 4),
        },
        "files": [],
    }

    for fn in sorted(os.listdir(DATA_DIR)):
        fp = os.path.join(DATA_DIR, fn)
        df_tmp = pd.read_csv(fp)
        with open(fp, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        manifest["files"].append({"file": f"data/{fn}", "rows": len(df_tmp), "cols": len(df_tmp.columns), "sha256": digest})

    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    readme_text = """# KSCCN Volume II: Operationalising Interlocking AI Pathways in South Asia (2027–2035)

Replication datasets and numerical calibration outputs accompanying **From Promise to Practice, Volume II: Operationalising Interlocking AI Pathways, Empirical Calibration, and Contingency Statecraft in South Asia (2027–2035)** by Dr Syed Muntasir Mamun (ORCID: 0000-0001-6845-2853), extending Volume I (`DOI: 10.5281/zenodo.24857987`, 5 December 2026) and the World Bank Group–ICRIER–SANEM Virtual Seminar (9 December 2026).

## Epistemic Demarcation
All files in `data/` adhere to the four-tier KSCCN Epistemic Verification Ledger (verified as of 11 December 2026):
1. **Audited Empirical Baselines:** `01`, `02a`, `02b` (plus audited inputs embedded in `03`, `04`, `08`, `09`).
2. **Formal Mathematical & Statistical Designs:** `03`, `05a`, `05b`, `05c`, `10`, `11a`, `11b`, `11c`.
3. **Empirically Calibrated Engineering & Financial Stress Tests:** `06`, `07`, `08`, `09` (indicative design stress bounds, not forecasts).

## Reproducing All Datasets
```bash
pip install numpy pandas scipy
python build_ksccn_vol2_repo.py

```

## Disclaimer

Prepared strictly in a personal academic capacity; views and calibrations do not represent the official position of any government, central bank, or international institution. """
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_text)

    print(f"Built {len(manifest['files'])} CSV files, manifest.json, and README.md in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
