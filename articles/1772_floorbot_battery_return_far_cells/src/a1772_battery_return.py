"""1772 電池が切れる前に充電台へ戻って出直す決まりだと、掃けた割合はどれだけ下がり、充電台から遠い所ほど掃かれにくくなるのか（自動の床掃除）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

SEED = 1772
RUNS = 200
TICKS = 60 * TPM
BATT_MAIN = 20 * TPM
MARGIN = 30
BATTS = {"10分": 10 * TPM, "20分": 20 * TPM, "30分": 30 * TPM}
BANDS = [(0, 5, "0〜5m"), (5, 10, "5〜10m"), (10, 15, "10〜15m"), (15, 1e9, "15m以上")]


def dist_m():
    x = np.arange(W)[:, None]; y = np.arange(H)[None, :]
    return np.sqrt((x - DOCK[0]) ** 2 + (y - DOCK[1]) ** 2) * 0.1


def run_battery(f, batt, seed=SEED):
    rng = np.random.default_rng(seed)
    sw = f["sweep"]
    covs, info = [], []
    for r in range(RUNS):
        c, rf, nb = walk_battery(rng, f["pl"], f["hops"], TICKS, batt=batt, margin=MARGIN)
        cov = covered_by_centers(c) & sw
        covs.append(cov)
        rr = rf[1:]
        info.append({"n_batt_returns": nb, "return_tick_share_pct": 100 * float((rr > 0).mean()),
                     "batt_return_tick_share_pct": 100 * float((rr == 1).mean()),
                     "final_return_tick_share_pct": 100 * float((rr == 2).mean()),
                     "final_arrive_at_end": int(rf[-1] == 2 and c[-1] == DOCK[0] * H + DOCK[1]),
                     "end_in_batt_return": int(rf[-1] == 1),
                     "end_in_final_return_not_arrived": int(rf[-1] == 2 and c[-1] != DOCK[0] * H + DOCK[1])})
    return covs, pd.DataFrame(info)


def run_free(f, seed=SEED):
    rng = np.random.default_rng(seed)
    sw = f["sweep"]
    return [covered_by_centers(walk_random(rng, f["pl"], TICKS)) & sw for _ in range(RUNS)]


def band_table(covs, f, dm):
    sw = f["sweep"]; S = int(sw.sum())
    tot = np.array([c.sum() / S * 100 for c in covs])
    row = {"all": tot}
    for lo, hi, name in BANDS:
        m = sw & (dm >= lo) & (dm < hi)
        n = int(m.sum())
        row[name] = np.array([(c & m).sum() / n * 100 for c in covs])
    return row


def main():
    t0 = time.time()
    f = field()
    chk = field_check(f)
    runchk = field_run_check(f)
    sw = f["sweep"]; S = int(sw.sum())
    dm = dist_m()
    band_cells = {name: int((sw & (dm >= lo) & (dm < hi)).sum()) for lo, hi, name in BANDS}

    covs_b, info_b = run_battery(f, BATT_MAIN)
    covs_n = run_free(f)
    tb = band_table(covs_b, f, dm); tn = band_table(covs_n, f, dm)
    runs = pd.DataFrame({"run": np.arange(1, RUNS + 1), "battery_all_pct": tb["all"], "free_all_pct": tn["all"],
                         **{f"battery_{k}_pct": tb[k] for _, _, k in BANDS},
                         **{f"free_{k}_pct": tn[k] for _, _, k in BANDS}})
    runs = pd.concat([runs, info_b], axis=1)
    runs.to_csv(DATA / "runs_200.csv", index=False, float_format="%.6f")

    def st(v):
        v = np.asarray(v, dtype=float)
        return {"mean": float(v.mean()), "q50": float(quantile(v, 0.5)), "q10": float(quantile(v, 0.1)),
                "q90": float(quantile(v, 0.9))}

    bands = []
    for _, _, k in [(0, 0, "all")] + BANDS:
        bands.append({"band": k, "cells": S if k == "all" else band_cells[k],
                      "battery_mean_pct": float(tb[k].mean()), "free_mean_pct": float(tn[k].mean()),
                      "diff_pt": float(tb[k].mean() - tn[k].mean()),
                      "battery_sd_pt": float(tb[k].std(ddof=1)), "free_sd_pt": float(tn[k].std(ddof=1)),
                      "diff_se_pt": float(np.sqrt(tb[k].var(ddof=1) / RUNS + tn[k].var(ddof=1) / RUNS)),
                      "ratio": float(tb[k].mean() / tn[k].mean())})
    bands = pd.DataFrame(bands)
    bands.to_csv(RES / "bands_battery20_vs_free.csv", index=False, float_format="%.6f")

    # 1m ごとの帯（図用）
    edges = np.arange(0, 23)
    pcb = np.mean(covs_b, axis=0); pcn = np.mean(covs_n, axis=0)
    fine = []
    for lo in edges[:-1]:
        m = sw & (dm >= lo) & (dm < lo + 1)
        if m.sum() == 0:
            continue
        fine.append({"from_m": int(lo), "to_m": int(lo + 1), "cells": int(m.sum()),
                     "battery_pct": 100 * float(pcb[m].mean()), "free_pct": 100 * float(pcn[m].mean())})
    fine = pd.DataFrame(fine)
    fine.to_csv(RES / "by_1m_distance.csv", index=False, float_format="%.6f")
    # マスごとの掃けた割合（200回）
    cells = pd.DataFrame({"x": np.repeat(np.arange(W), H), "y": np.tile(np.arange(H), W),
                          "sweepable": sw.ravel().astype(int), "dist_m": dm.ravel(),
                          "battery_pct": 100 * pcb.ravel(), "free_pct": 100 * pcn.ravel()})
    cells.to_csv(DATA / "cells_cover_200.csv", index=False, float_format="%.4f")

    # 確かめ：電池の長さ（生成器を作り直す）
    rob = []
    for name, bt in BATTS.items():
        if bt == BATT_MAIN:
            t, inf = tb, info_b
        else:
            cv, inf = run_battery(f, bt)
            t = band_table(cv, f, dm)
        rob.append({"battery": name, "all_pct": float(t["all"].mean()),
                    **{k: float(t[k].mean()) for _, _, k in BANDS},
                    "n_batt_returns_mean": float(inf["n_batt_returns"].mean()),
                    "return_tick_share_pct": float(inf["return_tick_share_pct"].mean()),
                    "batt_return_tick_share_pct": float(inf["batt_return_tick_share_pct"].mean()),
                    "final_return_tick_share_pct": float(inf["final_return_tick_share_pct"].mean())})
    rob.append({"battery": "電池なし", "all_pct": float(tn["all"].mean()), **{k: float(tn[k].mean()) for _, _, k in BANDS},
                "n_batt_returns_mean": 0.0, "return_tick_share_pct": 0.0, "batt_return_tick_share_pct": 0.0,
                "final_return_tick_share_pct": 0.0})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness_battery.csv", index=False, float_format="%.6f")

    # 20回の目安との照らし合わせ
    rng_alt = np.random.default_rng(SEED)
    alt = [100 * (covered_by_centers(walk_battery(rng_alt, f["pl"], f["hops"], TICKS, batt=BATT_MAIN, margin=MARGIN,
                                                 draw_on_final=True)[0]) & sw).sum() / S for _ in range(20)]
    chk20 = {"expected_battery20_first20_pct": 73.87, "got": float(tb["all"][:20].mean()),
             "match": rnd(float(tb["all"][:20].mean()), 2) == 73.87,
             "alt_reading_draw_on_final_first20_pct": float(np.mean(alt))}
    out = {"field_check": chk, "field_run_check": runchk, "scene_seed": SEED, "runs": RUNS, "minutes": 60,
           "battery_ticks": BATT_MAIN, "margin_ticks": MARGIN, "sweepable_cells": S, "band_cells": band_cells,
           "max_hops": int(f["hops"].max()),
           "battery20": {"all": st(tb["all"]), **{k: st(tb[k]) for _, _, k in BANDS},
                         "n_batt_returns": st(info_b["n_batt_returns"]),
                         "return_tick_share_pct": st(info_b["return_tick_share_pct"]),
                         "batt_return_tick_share_pct": st(info_b["batt_return_tick_share_pct"]),
                         "final_return_tick_share_pct": st(info_b["final_return_tick_share_pct"]),
                         "final_arrive_at_end_runs": int(info_b["final_arrive_at_end"].sum()),
                         "end_in_batt_return_runs": int(info_b["end_in_batt_return"].sum()),
                         "end_in_final_return_not_arrived_runs": int(info_b["end_in_final_return_not_arrived"].sum()),
                         "n_batt_returns_counts": {str(k): int(v) for k, v in info_b["n_batt_returns"].value_counts().sort_index().items()}},
           "free": {"all": st(tn["all"]), **{k: st(tn[k]) for _, _, k in BANDS}},
           "diff_all_pt_mean": float(tb["all"].mean() - tn["all"].mean()),
           "check_20runs": chk20}
    json.dump(out, open(RES / "a1772_main.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 図1：充電台からの距離（1m ごと）と掃けた割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xm = fine["from_m"] + 0.5
    ax.plot(xm, fine["free_pct"], color=GRAY, marker="o", ms=4, lw=2, label="電池なし（60分）")
    ax.plot(xm, fine["battery_pct"], color=BLUE, marker="o", ms=4, lw=2, label="電池20分で戻って出直す（60分）")
    for b in (5, 10, 15):
        ax.axvline(b, color=GRAY, lw=0.8, ls=":")
    ax.set_ylim(0, 100); ax.set_xlim(0, 22)
    ax.set_xlabel("充電台からのまっすぐの距離（m、1mごとの帯）"); ax.set_ylabel("掃けた割合（%、200回の平均）")
    ax.set_title("電池の決まりがあると、近い所は上がり、遠い所は下がる")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "a1772_by_distance.png", SOURCE.format(seed=SEED))

    # 図2：マスごとの差の地図
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 8.4))
    v1 = np.where(sw, 100 * pcb, np.nan)
    im = floor_map(axes[0], f, v1, cmap="Blues", vmin=0, vmax=100, title="電池20分：マスごとの60分で掃けた割合（200回、%）")
    fig.colorbar(im, ax=axes[0], fraction=0.025, pad=0.01)
    v2 = np.where(sw, 100 * (pcb - pcn), np.nan)
    im2 = floor_map(axes[1], f, v2, cmap="RdBu", vmin=-40, vmax=40, title="電池20分−電池なし（ポイント。青は高く、赤は低く出た所）")
    fig.colorbar(im2, ax=axes[1], fraction=0.025, pad=0.01)
    fig.suptitle("充電台（左下の橙）に戻る道のまわりは多く、右上の遠い所は少なく掃かれた", fontsize=12)
    save(fig, "a1772_map_diff.png", SOURCE.format(seed=SEED))

    # 図3：電池の長さを変えた確かめ（帯ごと）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = list(rob["battery"]); cols = [ORANGE, BLUE, GREEN, GRAY]
    bn = [k for _, _, k in BANDS] + ["all"]
    xl = [k for _, _, k in BANDS] + ["床全体"]
    wdt = 0.2
    for i, (nm, col) in enumerate(zip(names, cols)):
        vals = [rob.loc[i, k] if k != "all" else rob.loc[i, "all_pct"] for k in bn]
        ax.bar(np.arange(len(bn)) + (i - 1.5) * wdt, vals, wdt, color=col, label=("電池" + nm) if nm != "電池なし" else nm)
    ax.set_xticks(np.arange(len(bn))); ax.set_xticklabels(xl)
    ax.set_ylim(0, 100); ax.set_ylabel("60分で掃けた割合（%、200回の平均）")
    ax.set_xlabel("充電台からのまっすぐの距離の帯")
    ax.set_title("電池の長さを変えた確かめ：短いほど遠い帯が下がる")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
    save(fig, "a1772_battery_length.png", SOURCE.format(seed=SEED), y=-0.12)

    print(json.dumps({k: out[k] for k in ("band_cells", "battery20", "free", "diff_all_pt_mean", "check_20runs")},
                     ensure_ascii=False, indent=1, default=float))
    print(bands.to_string()); print(rob.to_string()); print(fine.to_string())
    print("field", chk["match"], runchk["match"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
