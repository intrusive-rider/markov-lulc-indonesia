"""Build 3x3 column-stochastic Markov models from MapBiomas Indonesia data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STATE_NAMES = ["Natural Cover", "Agriculture/Plantation", "Urban"]
ISLAND_ORDER = ["Java", "Sumatra", "Kalimantan", "Papua"]

STRICT_FOREST_MAP: dict[int, int] = {
    3: 0,  # Forest Formation
    5: 0,  # Mangrove
    76: 0,  # Peat Swamp Forest
    64: 0,  # Sago
    40: 1,  # Rice Paddy
    46: 1,  # Coffee
    35: 1,  # Oil Palm
    49: 1,  # Rubber
    48: 1,  # Perennial Crops
    80: 1,  # Timber Plantation
    9: 1,  # Forest Plantation
    21: 1,  # Other Agriculture
    24: 2,  # Urban Area
}

NATURAL_COVER_MAP: dict[int, int] = {
    **STRICT_FOREST_MAP,
    11: 0,  # Wetland
    12: 0,  # Savannah
    13: 0,  # Other Natural Vegetation
}

WATER_AND_CLOUD = {31, 33, 27}


def parse_coverage_by_year(cov_payload: dict) -> dict[int, dict[int, float]]:
    """Return {year: {pixel_value: area_ha}}."""
    by_year: dict[int, dict[int, float]] = {}
    for entry in cov_payload.get("statistic", []):
        yr = entry["year"]
        yr = int(yr[0] if isinstance(yr, list) else yr)
        by_year[yr] = {
            int(it["pixelValue"]): float(it["value"]) for it in entry.get("items", [])
        }
    return by_year


def ras_balance(
    seed: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 1000,
) -> tuple[np.ndarray, int, float]:
    """Iterative Proportional Fitting (RAS) to match target row & column marginals."""
    X = seed.astype(float).copy()
    iters = 0
    for iters in range(1, max_iter + 1):
        cs = X.sum(axis=0)
        X *= (col_targets / np.where(cs > 0, cs, 1.0))[np.newaxis, :]
        rs = X.sum(axis=1)
        X *= (row_targets / np.where(rs > 0, rs, 1.0))[:, np.newaxis]
        err = max(
            float(np.max(np.abs(X.sum(axis=0) - col_targets))),
            float(np.max(np.abs(X.sum(axis=1) - row_targets))),
        )
        if err < tol:
            return X, iters, err
    err = max(
        float(np.max(np.abs(X.sum(axis=0) - col_targets))),
        float(np.max(np.abs(X.sum(axis=1) - row_targets))),
    )
    return X, iters, err


def spectral_analysis(P: np.ndarray) -> dict:
    """Compute eigenvalues, eigenvectors, diagonalization check, and steady state."""
    eigvals, eigvecs = np.linalg.eig(P)
    order = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    is_real = bool(np.all(np.abs(eigvals.imag) < 1e-10))
    S = eigvecs.real if is_real else eigvecs

    v_star = eigvecs[:, 0].real
    if v_star.sum() < 0:
        v_star = -v_star
    v_star = v_star / v_star.sum()
    steady_residual = float(np.max(np.abs(P @ v_star - v_star)))

    S_inv = np.linalg.inv(S)
    D4 = np.diag(eigvals**4)
    P4_diag = (S @ D4 @ S_inv).real
    P4_direct = np.linalg.matrix_power(P, 4)
    diag_err = float(np.max(np.abs(P4_diag - P4_direct)))

    lam2 = float(abs(eigvals[1]))
    spectral_gap = 1.0 - lam2
    half_life_steps = (
        float(np.log(0.5) / np.log(lam2)) if 0 < lam2 < 1 else float("inf")
    )

    return {
        "eigenvalues": [float(v.real) for v in eigvals],
        "eigenvalues_imag_max": float(np.max(np.abs(eigvals.imag))),
        "eigenvectors_S": S.real.tolist(),
        "steady_state_v_star": v_star.tolist(),
        "steady_state_residual": steady_residual,
        "diagonalization_max_err_n4": diag_err,
        "spectral_gap": spectral_gap,
        "half_life_5yr_steps": half_life_steps,
        "half_life_years": 5.0 * half_life_steps,
    }


def state_areas(
    cov_by_year: dict[int, dict[int, float]],
    pixel_map: dict[int, int],
    yr: int,
) -> np.ndarray:
    """Aggregate pixel areas into the 3 modeled land-cover states."""
    areas = np.zeros(3, dtype=float)
    for px, val in cov_by_year[yr].items():
        if px in pixel_map:
            areas[pixel_map[px]] += val
    return areas


def terrestrial_area(cov_by_year: dict[int, dict[int, float]], yr: int) -> float:
    """Sum all non-water, non-cloud terrestrial pixel areas for a given year."""
    return sum(v for px, v in cov_by_year[yr].items() if px not in WATER_AND_CLOUD)


def analyze_scheme(raw: dict, pixel_map: dict[int, int], scheme_name: str) -> dict:
    out: dict = {"scheme": scheme_name, "islands": {}}
    print(f"\n{'=' * 78}")
    print(f"SCHEME: {scheme_name}")
    print(f"{'=' * 78}")

    for island in ISLAND_ORDER:
        idata = raw["islands"][island]
        cov_by_year = parse_coverage_by_year(idata["coverage"])
        terr_ha_api = float(idata["coverage"].get("territoryAreaHa", 0.0))

        years_needed = [1999, 2004, 2009, 2014, 2019, 2024]
        areas_by_yr = {y: state_areas(cov_by_year, pixel_map, y) for y in years_needed}
        vecs_by_yr = {y: a / a.sum() for y, a in areas_by_yr.items()}
        a14, a19, a24 = areas_by_yr[2014], areas_by_yr[2019], areas_by_yr[2024]
        v14, v19, v24 = vecs_by_yr[2014], vecs_by_yr[2019], vecs_by_yr[2024]
        tot_island_24 = sum(cov_by_year[2024].values())
        tot_terr_24 = terrestrial_area(cov_by_year, 2024)

        period_pairs = [
            (1999, 2004),
            (2004, 2009),
            (2009, 2014),
            (2014, 2019),
            (2019, 2024),
        ]
        periods_out = {}
        for y0, y1 in period_pairs:
            pkey = f"{y0}-{y1}"
            a0, a1 = areas_by_yr[y0], areas_by_yr[y1]
            v0, v1 = vecs_by_yr[y0], vecs_by_yr[y1]
            C_seed = np.zeros((3, 3), dtype=float)
            for it in idata["transitions"][pkey]["statistic"][0]["items"]:
                fp, tp = int(it["fromPixelValue"]), int(it["toPixelValue"])
                if fp in pixel_map and tp in pixel_map:
                    j, i = pixel_map[fp], pixel_map[tp]
                    if i != j:
                        C_seed[i, j] += float(it["value"])

            # API omits Agriculture -> Urban; recover from urban mass balance
            du = a1[2] - a0[2]
            c_ua_recovered = max(du - C_seed[2, 0] + C_seed[0, 2] + C_seed[1, 2], 1.0)
            C_seed[2, 1] = c_ua_recovered

            for j in range(3):
                C_seed[j, j] = max(a0[j] - C_seed[:, j].sum(), 1.0)

            C_bal_prop, ras_iters, ras_err = ras_balance(C_seed, v1, v0)
            P = C_bal_prop / C_bal_prop.sum(axis=0)[np.newaxis, :]

            col_sum_err = float(np.max(np.abs(P.sum(axis=0) - 1.0)))
            calib_err = float(np.max(np.abs(P @ v0 - v1)))

            periods_out[pkey] = {
                "raw_seed_ha": C_seed.tolist(),
                "recovered_ag_to_urban_ha": float(c_ua_recovered),
                "ras_iterations": ras_iters,
                "ras_marginal_err": ras_err,
                "col_sum_err": col_sum_err,
                "calibration_fit_err": calib_err,
                "P": P.tolist(),
                "spectral": spectral_analysis(P),
            }

        backtests_to_2024 = {}
        for y0, y1, n_steps in [
            (2014, 2019, 1),
            (2009, 2014, 2),
            (2004, 2009, 3),
            (1999, 2004, 4),
        ]:
            pkey = f"{y0}-{y1}"
            P_h = np.array(periods_out[pkey]["P"])
            v_start = vecs_by_yr[y1]
            v_pred = np.linalg.matrix_power(P_h, n_steps) @ v_start
            err_pp = (v_pred - v24) * 100.0
            mae_pp = float(np.mean(np.abs(err_pp)))
            l1_pp = float(np.sum(np.abs(err_pp)))
            n_mae_pp = float(np.mean(np.abs((v_start - v24) * 100.0)))
            sk_pct = 100.0 * (1.0 - mae_pp / n_mae_pp) if n_mae_pp > 0 else 0.0
            backtests_to_2024[f"{n_steps * 5}yr"] = {
                "calibration_period": pkey,
                "start_year": y1,
                "steps_n": n_steps,
                "predicted_v_2024": v_pred.tolist(),
                "observed_v_2024": v24.tolist(),
                "signed_error_pp": err_pp.tolist(),
                "mae_pp": mae_pp,
                "l1_pp": l1_pp,
                "naive_persistence_mae_pp": n_mae_pp,
                "skill_vs_naive_pct": sk_pct,
            }

        bt5 = backtests_to_2024["5yr"]
        v24_pred = np.array(bt5["predicted_v_2024"])
        bt_err_pp = np.array(bt5["signed_error_pp"])
        bt_mae_pp = bt5["mae_pp"]
        bt_l1_pp = bt5["l1_pp"]
        naive_mae_pp = bt5["naive_persistence_mae_pp"]
        skill_pct = bt5["skill_vs_naive_pct"]

        P_main = np.array(periods_out["2019-2024"]["P"])
        projections = {}
        modeled_ha_24 = float(a24.sum())
        for n in range(0, 5):
            yr = 2024 + 5 * n
            vn = np.linalg.matrix_power(P_main, n) @ v24
            projections[str(yr)] = {
                "step_n": n,
                "v": vn.tolist(),
                "area_ha": (vn * modeled_ha_24).tolist(),
            }

        v44 = np.array(projections["2044"]["v"])
        a44 = np.array(projections["2044"]["area_ha"])
        forest_exit_5yr = float(P_main[1, 0] + P_main[2, 0])
        urban_rel_growth_20yr = float((v44[2] - v24[2]) / v24[2])
        u_in_from_f = float(P_main[2, 0] * v24[0])
        u_in_from_a = float(P_main[2, 1] * v24[1])
        u_in_total = u_in_from_f + u_in_from_a
        ag_share_of_urbanization = u_in_from_a / u_in_total if u_in_total > 0 else 0.0

        ag_share_of_deforestation = (
            float(P_main[1, 0] / forest_exit_5yr) if forest_exit_5yr > 0 else 0.0
        )

        tot_pct = 100.0 * modeled_ha_24 / tot_island_24
        terr_pct = 100.0 * modeled_ha_24 / tot_terr_24
        print(
            f"\n[{island}] Total={tot_island_24 / 1e6:.2f} Mha | "
            f"Modeled={modeled_ha_24 / 1e6:.2f} Mha "
            f"({tot_pct:.1f}% total, {terr_pct:.1f}% terrestrial)"
        )
        print(
            f"  Observed 2014: {np.round(v14 * 100, 2)}% ({np.round(a14 / 1e6, 3)} Mha)"
        )
        print(
            f"  Observed 2019: {np.round(v19 * 100, 2)}% ({np.round(a19 / 1e6, 3)} Mha)"
        )
        print(
            f"  Observed 2024: {np.round(v24 * 100, 2)}% ({np.round(a24 / 1e6, 3)} Mha)"
        )
        print("  P_{2019-2024} (col-stochastic; col=from, row=to):")
        for r, nm in enumerate(STATE_NAMES):
            row_str = f"{P_main[r, 0]:.5f}  {P_main[r, 1]:.5f}  {P_main[r, 2]:.5f}"
            print(f"    to {nm:22s}: [ {row_str} ]")
        print(
            f"  Backtest 2014-2019->2024: pred={np.round(v24_pred * 100, 2)}% | "
            f"err(pp)={np.round(bt_err_pp, 2)} | MAE={bt_mae_pp:.3f} pp "
            f"(naive={naive_mae_pp:.3f} pp, skill={skill_pct:+.1f}%)"
        )
        v34 = np.array(projections["2034"]["v"])
        spec = periods_out["2019-2024"]["spectral"]
        v_star = np.array(spec["steady_state_v_star"])
        print(
            f"  Proj 2034 (n=2): {np.round(v34 * 100, 2)}% | "
            f"Proj 2044 (n=4): {np.round(v44 * 100, 2)}%"
        )
        df_pp, da_pp, du_pp = (v44 - v24) * 100.0
        df_mha, da_mha, du_mha = (a44 - a24) / 1e6
        u_rel = urban_rel_growth_20yr * 100.0
        print(
            f"  20-yr delta (2024->2044): "
            f"F={df_pp:+.2f} pp ({df_mha:+.2f} Mha), "
            f"A={da_pp:+.2f} pp ({da_mha:+.2f} Mha), "
            f"U={du_pp:+.2f} pp ({du_mha:+.2f} Mha, {u_rel:+.1f}%)"
        )
        print(
            f"  Drivers: 5yr forest exit={forest_exit_5yr * 100:.2f}% "
            f"({ag_share_of_deforestation * 100:.1f}% to Ag) | "
            f"Urban inflow from Ag={ag_share_of_urbanization * 100:.1f}%"
        )
        diag_err = spec["diagonalization_max_err_n4"]
        print(
            f"  Spectral: eigs={[round(x, 5) for x in spec['eigenvalues']]} | "
            f"gap={spec['spectral_gap']:.5f} | diag_err={diag_err:.2e} | "
            f"v*={np.round(v_star * 100, 2)}%"
        )

        out["islands"][island] = {
            "territory_area_ha_api": terr_ha_api,
            "total_island_ha_2024": tot_island_24,
            "terrestrial_ha_2024": tot_terr_24,
            "modeled_area_ha_2024": modeled_ha_24,
            "modeled_share_total": modeled_ha_24 / tot_island_24,
            "modeled_share_terrestrial": modeled_ha_24 / tot_terr_24,
            "observed_areas_ha": {
                str(y): areas_by_yr[y].tolist() for y in years_needed
            },
            "observed_vectors": {str(y): vecs_by_yr[y].tolist() for y in years_needed},
            "periods": periods_out,
            "backtests_to_2024": backtests_to_2024,
            "backtest_2014_2019_to_2024": {
                "predicted_v_2024": v24_pred.tolist(),
                "observed_v_2024": v24.tolist(),
                "signed_error_pp": bt_err_pp.tolist(),
                "mae_pp": bt_mae_pp,
                "l1_pp": bt_l1_pp,
                "naive_persistence_mae_pp": naive_mae_pp,
                "skill_vs_naive_pct": skill_pct,
            },
            "projections_from_2024": projections,
            "comparative_metrics": {
                "forest_exit_prob_5yr": forest_exit_5yr,
                "ag_share_of_forest_exit": ag_share_of_deforestation,
                "ag_share_of_urban_inflow": ag_share_of_urbanization,
                "delta_20yr_pp": ((v44 - v24) * 100.0).tolist(),
                "delta_20yr_mha": ((a44 - a24) / 1e6).tolist(),
                "urban_relative_growth_20yr": urban_rel_growth_20yr,
            },
        }
    return out


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main() -> None:
    raw = json.loads((DATA_DIR / "mapbiomas_col4_raw.json").read_text(encoding="utf-8"))
    primary = analyze_scheme(raw, NATURAL_COVER_MAP, "natural_cover")
    sensitivity = analyze_scheme(raw, STRICT_FOREST_MAP, "strict_forest")

    out_path = DATA_DIR / "markov_results.json"
    out_path.write_text(
        json.dumps(
            {
                "metadata": raw["metadata"],
                "state_names": STATE_NAMES,
                "primary": primary,
                "sensitivity_strict_forest": sensitivity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved verified Markov results to {out_path}")


if __name__ == "__main__":
    main()
