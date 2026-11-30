"""1767 毎日60分を7日続けても一度も掃けないマスは何マス残り、それはどこに集まるのか？（自動の床掃除）

企画81の共通の場（場の種1761）。場面の乱数は記事番号1767の生成器を1つ作り、
1回目の1日目→2日目→…→7日目→2回目の1日目…の順に引く（日ごとに初めの向きを引き直す）。
"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, W, H, TICKS_PER_MIN,
                    make_field, field_stats, walk_random, run_field_check, quantile, r)

SEED = 1767
REPS, DAYS = 200, 7
SRC = "出典：架空の事務所の床と機械の動き（作成者が置いた値。共通の場は乱数 seed 1761、場面は seed 1767）"


def near_mask(obst, k):
    """床の外・obst（W×H の真偽）から縦横の差の大きいほうで測った距離 k 以内のマス"""
    pad = np.ones((W + 2 * k, H + 2 * k), bool)
    pad[k:k + W, k:k + H] = obst
    out = np.zeros((W, H), bool)
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            out |= pad[k + dx:k + dx + W, k + dy:k + dy + H]
    return out


def near_only(obst, k, with_outside):
    pad = np.zeros((W + 2 * k, H + 2 * k), bool)
    if with_outside:
        pad[:] = True
        pad[k:k + W, k:k + H] = False
    else:
        pad[k:k + W, k:k + H] = obst
    out = np.zeros((W, H), bool)
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            out |= pad[k + dx:k + dx + W, k + dy:k + dy + H]
    return out


def simulate(f, ticks, seed):
    S = f["sweepable"]
    nS = int(S.sum())
    rng = np.random.default_rng(seed)
    rows = []
    never_freq = {d: np.zeros((W, H), np.int32) for d in range(1, DAYS + 1)}
    first_rep_cells = {}
    for rep in range(REPS):
        union = np.zeros((W, H), bool)
        for day in range(1, DAYS + 1):
            cov, _, _ = walk_random(rng, f["P"], ticks, minute_counts=False)
            c = np.frombuffer(bytes(cov), np.uint8).reshape(W, H).astype(bool) & S
            union |= c
            never = S & ~union
            never_freq[day] += never
            rows.append({"rep": rep + 1, "day": day, "day_swept": int(c.sum()), "day_cov_pct": c.sum() / nS * 100,
                         "never_cells": int(never.sum()), "never": never if day in (3, 7) else None})
            if rep == 0:
                first_rep_cells[day] = int(never.sum())
    return rows, never_freq, nS, first_rep_cells


def main():
    t0 = time.time()
    f = make_field()
    fc = run_field_check(f)
    S = f["sweepable"]
    nS = int(S.sum())
    obst = f["block"]
    near2 = near_mask(obst, 2) & S
    near_out = near_only(obst, 2, True) & S
    near_shelf = near_only(f["shelf"], 2, False) & S
    near_leg = near_only(f["leg"], 2, False) & S
    near_k = {k: near_mask(obst, k) & S for k in (1, 2, 3, 4)}

    rows, never_freq, _, first_rep = simulate(f, 60 * TICKS_PER_MIN, SEED)
    # 確かめ：1日30分・1日120分（場面の種の生成器を作り直す）
    rows30, _, _, _ = simulate(f, 30 * TICKS_PER_MIN, SEED)

    def summarize(rows_):
        out = {}
        df = pd.DataFrame([{k: v for k, v in x.items() if k != "never"} for x in rows_])
        for d in range(1, DAYS + 1):
            v = df[df.day == d].never_cells.to_numpy()
            out[d] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "q50": int(quantile(v, 0.5)),
                      "q10": int(quantile(v, 0.1)), "q90": int(quantile(v, 0.9)), "min": int(v.min()),
                      "max": int(v.max()), "share_of_sweepable_pct": float(v.mean() / nS * 100),
                      "reps_zero_pct": float((v == 0).mean() * 100)}
        cov = df.day_cov_pct.to_numpy()
        return out, df, float(cov.mean())

    by_day, df, day_cov_mean = summarize(rows)
    by_day30, df30, day_cov_mean30 = summarize(rows30)

    # どこに集まるか（3日・7日）
    def where_of(rows_, d):
        nev = [x["never"] for x in rows_ if x["day"] == d]
        tot = sum(int(m.sum()) for m in nev)
        def share(mask):
            return float(sum(int((m & mask).sum()) for m in nev) / tot * 100) if tot else float("nan")
        return {"total_cells_all_reps": tot,
                    "near2_share_pct": share(near2),
                    "near_outside_wall_share_pct": share(near_out),
                    "near_shelf_share_pct": share(near_shelf),
                    "near_leg_share_pct": share(near_leg),
                    "open_share_pct": share(S & ~near2),
                    "near_k_share_pct": {str(k): share(m) for k, m in near_k.items()},
                    "near2_cells_mean": float(np.mean([int((m & near2).sum()) for m in nev])),
                    "open_cells_mean": float(np.mean([int((m & ~near2).sum()) for m in nev]))}
    where = {d: where_of(rows, d) for d in (3, 7)}
    where30 = {d: where_of(rows30, d) for d in (3, 7)}
    base = {"near2_cells": int(near2.sum()), "near2_share_of_sweepable_pct": float(near2.sum() / nS * 100),
            "near_outside_wall_cells": int(near_out.sum()), "near_shelf_cells": int(near_shelf.sum()),
            "near_leg_cells": int(near_leg.sum()), "open_cells": int((S & ~near2).sum()),
            "near_k_cells": {str(k): int(m.sum()) for k, m in near_k.items()},
            "near_k_share_of_sweepable_pct": {str(k): float(m.sum() / nS * 100) for k, m in near_k.items()}}
    # マスごとの「7日で一度も掃けない」割合：2マス以内と広い所の平均
    p7 = never_freq[7] / REPS
    p3 = never_freq[3] / REPS
    cell_rate = {"day7_near2_mean_pct": float(p7[near2].mean() * 100), "day7_open_mean_pct": float(p7[S & ~near2].mean() * 100),
                 "day3_near2_mean_pct": float(p3[near2].mean() * 100), "day3_open_mean_pct": float(p3[S & ~near2].mean() * 100),
                 "day7_cells_ever_never_any_rep": int((never_freq[7] > 0).sum()),
                 "day7_cells_never_ge_10pct_reps": int((p7 >= 0.10).sum()),
                 "day7_top_cell_rate_pct": float(p7.max() * 100)}
    # マスごとに「十字に入れる中心」（充電台から届く中心）の数。広い所は5つ
    R = f["reach"]
    ncov = np.zeros((W, H), np.int64)
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        sh = np.zeros((W, H), bool)
        sh[max(dx, 0):W + min(dx, 0), max(dy, 0):H + min(dy, 0)] = R[max(-dx, 0):W + min(-dx, 0), max(-dy, 0):H + min(-dy, 0)]
        ncov += sh
    nev7 = [x["never"] for x in rows if x["day"] == 7]
    tot7 = sum(int(m.sum()) for m in nev7)
    cover = {"sweepable_by_n_centers": {str(k): int(((ncov == k) & S).sum()) for k in range(1, 6)},
             "never7_share_by_n_centers_pct": {str(k): float(sum(int((m & (ncov == k)).sum()) for m in nev7) / tot7 * 100)
                                               for k in range(1, 6)},
             "day7_never_rate_by_n_centers_pct": {str(k): float((never_freq[7][(ncov == k) & S] / REPS).mean() * 100)
                                                  for k in range(1, 6)},
             "leg_side_cell_n_centers": int(ncov[41, 20]), "leg_diag_cell_n_centers": int(ncov[41, 21]),
             "wall_cell_n_centers": int(ncov[0, 50]), "open_cell_n_centers": int(ncov[100, 50])}
    # 確かめ：日ごとに関係なしと見た掛け算（掃けるマス×(1−1日の掃けた割合の平均)^日数）
    indep = {d: float(nS * (1 - day_cov_mean / 100) ** d) for d in range(1, DAYS + 1)}
    # マスごとの1日の通りやすさから見た掛け算（マスごとに日ごとに関係なしと見る）
    p1 = never_freq[1] / REPS
    indep_cell = {d: float((p1[S] ** d).sum()) for d in range(1, DAYS + 1)}

    res = {
        "field_check": fc,
        "settings": {"scene_seed": SEED, "field_seed": 1761, "reps": REPS, "days": DAYS, "minutes_per_day": 60,
                     "sweepable": nS, "near_rule": "床の外・棚・脚からの縦横の差の大きいほうで測った距離2以内"},
        "day_cov_mean_pct": day_cov_mean,
        "never_by_day": by_day,
        "where": where, "zone_cells": base, "cover_centers": cover, "cell_rate": cell_rate,
        "first_rep_never": first_rep,
        "check_independent_product_cells": indep,
        "check_independent_by_cell_cells": indep_cell,
        "check_30min_days": {"day_cov_mean_pct": day_cov_mean30, "never_by_day": by_day30,
                             "near2_share_pct": {d: where30[d]["near2_share_pct"] for d in (3, 7)}},
            }

    # 表
    tab = pd.DataFrame([{"minutes_per_day": 60, "day": d, **{k: v for k, v in by_day[d].items()},
                         "independent_product": indep[d], "independent_by_cell": indep_cell[d]} for d in by_day]
                       + [{"minutes_per_day": 30, "day": d, **by_day30[d]} for d in by_day30])
    tab.to_csv(RES / "never_by_day.csv", index=False)
    wrow = []
    for d in (3, 7):
        w = where[d]
        wrow.append({"day": d, "near2_share_pct": w["near2_share_pct"], "near_outside_wall_share_pct": w["near_outside_wall_share_pct"],
                     "near_shelf_share_pct": w["near_shelf_share_pct"], "near_leg_share_pct": w["near_leg_share_pct"],
                     "open_share_pct": w["open_share_pct"], **{f"near{k}_share_pct": v for k, v in w["near_k_share_pct"].items()}})
    pd.DataFrame(wrow).to_csv(RES / "where_never.csv", index=False)
    dd = df.drop(columns=[]).copy()
    dd.to_csv(DATA / "reps_by_day_60min.csv", index=False, float_format="%.6f")
    # マスごとの7日で一度も掃けなかった回数（掃けるマスだけ）
    xs, ys = np.nonzero(S)
    pd.DataFrame({"x": xs, "y": ys, "never_3days_reps": never_freq[3][xs, ys], "never_7days_reps": never_freq[7][xs, ys],
                  "near2": near2[xs, ys].astype(int)}).to_csv(DATA / "cells_never_counts.csv", index=False)

    # 図1：日数と一度も掃けないマス（平均）と掛け算の見込み
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    d_ = np.arange(1, DAYS + 1)
    ax.plot(d_, [by_day[d]["mean"] for d in d_], "o-", color=BLUE, label="実際（200回の平均）")
    ax.plot(d_, [by_day[d]["q90"] for d in d_], "s--", color=LIGHT, label="実際（90%点）")
    ax.plot(d_, [indep[d] for d in d_], "^:", color=GRAY, label="日ごとに関係なしと見た掛け算（確かめ）")
    ax.set_yscale("log")
    ax.set_xlabel("続けた日数（1日60分）")
    ax.set_ylabel("一度も掃けないマスの数（対数の目盛り）")
    ax.set_title("毎日60分を続けても一度も掃けないマス")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1767_never_by_day.png", SRC)

    # 図2：床の地図（7日で一度も掃けなかった回の割合）
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    img = np.full((W, H), np.nan)
    img[S] = p7[S] * 100
    base_img = np.zeros((W, H))
    base_img[obst] = 1
    ax.imshow(base_img.T, origin="lower", cmap=ListedColormap(["white", INK]), interpolation="nearest",
              extent=(-0.5, W - 0.5, -0.5, H - 0.5))
    m = np.ma.masked_where(~(img > 0), img)
    im = ax.imshow(m.T, origin="lower", cmap="OrRd", vmin=0, vmax=max(5, float(np.nanmax(img))),
                   interpolation="nearest", extent=(-0.5, W - 0.5, -0.5, H - 0.5))
    ax.plot([5], [5], marker="*", color=BLUE, ms=12)
    ax.text(8, 3, "充電台", color=BLUE, fontsize=9)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(-0.5, H - 0.5)
    ax.set_xlabel("x（マス、10cm）"); ax.set_ylabel("y（マス）")
    ax.set_title("7日続けても一度も掃けなかった回の割合（200回、黒は棚と脚）")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("%")
    save(fig, "a1767_never_map.png", SRC)

    # 図3：一度も掃けないマスのうち、壁・棚・脚から2マス以内の割合と、掃けるマス全体の中の割合（棒、0から）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = ["掃けるマス全体", "3日で一度も\n掃けないマス", "7日で一度も\n掃けないマス"]
    vals = [base["near2_share_of_sweepable_pct"], where[3]["near2_share_pct"], where[7]["near2_share_pct"]]
    bars = ax.bar(labels, vals, color=[GRAY, LIGHT, BLUE])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1, f"{r(v, 2):.2f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("壁・棚・脚から2マス以内の割合（%）")
    ax.set_title("一度も掃けないマスは壁・棚・脚のきわに寄る")
    save(fig, "a1767_near_share.png", SRC)

    run_sec = round(time.time() - t0, 1)
    with open(RES / "a1767_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("day_cov_mean_pct", "where", "first_rep_never", "cell_rate")}, ensure_ascii=False, default=float)[:3000])
    print({d: (round(by_day[d]["mean"], 3), by_day[d]["q50"], by_day[d]["q90"]) for d in by_day})
    print({d: round(v, 2) for d, v in indep.items()}, {d: round(v, 2) for d, v in indep_cell.items()})
    print("30min", day_cov_mean30, {d: round(by_day30[d]["mean"], 2) for d in by_day30})
    print({d: where30[d]["near2_share_pct"] for d in (3, 7)})
    print(cover)
    print(base, fc["match"], run_sec)


if __name__ == "__main__":
    main()
