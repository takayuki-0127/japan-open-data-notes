"""1771 扉でつながった2つの部屋では、でたらめに回ると向こうの部屋に入るまでに何分かかり、60分の何割を片方の部屋で使うのか（自動の床掃除）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

SEED = 1771
RUNS = 200
TICKS = 60 * TPM
WALL_X = (99, 100)
DOOR_MAIN = (46, 53)                       # 8マス（80cm）
DOORS = {"40cm": (48, 51), "80cm": (46, 53), "160cm": (42, 57), "320cm": (34, 65)}


def two_rooms(door):
    lo, hi = door
    walls = [(x, y) for x in WALL_X for y in range(H) if not (lo <= y <= hi)]
    return build(None, islands=(), walls=walls)


def run_set(f, seed, runs=RUNS):
    """場面の種の生成器で runs 回。右の部屋に初めて入った刻み・左の部屋にいた刻みの割合・部屋ごとの掃けた割合"""
    sw = f["sweep"]
    xs_cell = np.arange(W)[:, None] * np.ones((1, H), dtype=int)
    left_cells = sw & (xs_cell <= 98); right_cells = sw & (xs_cell >= 101)
    nl, nr, S = int(left_cells.sum()), int(right_cells.sum()), int(sw.sum())
    rng = np.random.default_rng(seed)
    rows = []
    entry_curve = np.zeros(61)
    keep = None
    for r in range(runs):
        c = walk_random(rng, f["pl"], TICKS)
        x = c // H
        k = np.nonzero(x >= 101)[0]
        entry = int(k[0]) if len(k) else -1
        side = np.where(x <= 98, -1, np.where(x >= 101, 1, 0))
        # 左→右に入った回数（扉のまん中の刻みを除いて、部屋が左から右に替わった回数）
        s = side[side != 0]
        n_cross = int(((s[1:] == 1) & (s[:-1] == -1)).sum())
        cov = covered_by_centers(c) & sw
        rows.append({"run": r + 1, "entry_tick": entry, "entry_min": entry / TPM if entry >= 0 else np.inf,
                     "left_tick_share_pct": 100 * float((x[1:] <= 98).mean()),
                     "right_tick_share_pct": 100 * float((x[1:] >= 101).mean()),
                     "door_tick_share_pct": 100 * float(((x[1:] >= 99) & (x[1:] <= 100)).mean()),
                     "n_left_to_right": n_cross,
                     "cover_left_pct": 100 * (cov & left_cells).sum() / nl,
                     "cover_right_pct": 100 * (cov & right_cells).sum() / nr,
                     "cover_all_pct": 100 * cov.sum() / S})
        if r == 0:
            keep = c
    df = pd.DataFrame(rows)
    return df, {"sweep_left": nl, "sweep_right": nr, "sweep_all": S}, keep


def summarize(df):
    e = df["entry_min"].to_numpy()
    not_in = ~np.isfinite(e)
    q50 = quantile(e, 0.5); q90 = quantile(e, 0.9); q10 = quantile(e, 0.1)
    out = {"entry_median_min": float(q50) if np.isfinite(q50) else "60分より長い",
           "entry_q10_min": float(q10) if np.isfinite(q10) else "60分より長い",
           "entry_q90_min": float(q90) if np.isfinite(q90) else "60分より長い",
           "entry_mean_min_among_entered": float(e[~not_in].mean()) if (~not_in).any() else None,
           "not_entered_pct": 100 * float(not_in.mean()),
           "entered_within_10_pct": 100 * float((e <= 10).mean()),
           "entered_within_30_pct": 100 * float((e <= 30).mean())}
    for col in ["left_tick_share_pct", "right_tick_share_pct", "door_tick_share_pct", "n_left_to_right",
                "cover_left_pct", "cover_right_pct", "cover_all_pct"]:
        v = df[col].to_numpy()
        out[col] = {"mean": float(v.mean()), "q50": float(quantile(v, 0.5)), "q10": float(quantile(v, 0.1)),
                    "q90": float(quantile(v, 0.9))}
    out["runs_right_cover_below_10pct"] = 100 * float((df["cover_right_pct"] < 10).mean())
    out["runs_left_share_ge_90pct"] = 100 * float((df["left_tick_share_pct"] >= 90).mean())
    return out


def main():
    t0 = time.time()
    fc = field()
    chk = field_check(fc)
    runchk = field_run_check(fc)

    f = two_rooms(DOOR_MAIN)
    df, cells, keep = run_set(f, SEED)
    df.to_csv(DATA / "runs_two_rooms_200.csv", index=False, float_format="%.6f")
    main_s = summarize(df)
    # 40回の目安（共通の場の場面の目安）との照らし合わせ
    d40 = df.iloc[:40]
    e40 = d40["entry_min"].to_numpy(); fin = np.sort(e40)
    note40 = {"expected": {"entry_median_min": 29.5, "not_entered_pct": 22.5, "left_tick_share_pct": 69.25},
              "got_rule_median_inverted_cdf": float(quantile(e40, 0.5)),
              "got_midpoint_of_20th_21st": float((fin[19] + fin[20]) / 2),
              "got_not_entered_pct": 100 * float((~np.isfinite(e40)).mean()),
              "got_left_tick_share_pct": float(d40["left_tick_share_pct"].mean())}

    # 比べる相手：仕切りのない床（棚・机も置かない）。同じ場面の種の生成器を作り直して200回
    fo = build(None, islands=())
    dfo, cells_o, _ = run_set(fo, SEED)
    dfo.to_csv(DATA / "runs_open_200.csv", index=False, float_format="%.6f")
    open_s = summarize(dfo)

    # 確かめ：扉の幅（生成器を作り直す）
    rob = []
    for name, door in DOORS.items():
        fd = two_rooms(door)
        dd, cc, _ = run_set(fd, SEED) if door != DOOR_MAIN else (df, cells, None)
        s = summarize(dd)
        rob.append({"door": name, "door_cells": door[1] - door[0] + 1,
                    "entry_median_min": s["entry_median_min"], "entry_q90_min": s["entry_q90_min"],
                    "not_entered_pct": s["not_entered_pct"],
                    "left_tick_share_pct_mean": s["left_tick_share_pct"]["mean"],
                    "n_left_to_right_mean": s["n_left_to_right"]["mean"],
                    "cover_left_pct_mean": s["cover_left_pct"]["mean"],
                    "cover_right_pct_mean": s["cover_right_pct"]["mean"],
                    "cover_all_pct_mean": s["cover_all_pct"]["mean"]})
    rob.append({"door": "仕切りなし", "door_cells": 100, "entry_median_min": open_s["entry_median_min"],
                "entry_q90_min": open_s["entry_q90_min"], "not_entered_pct": open_s["not_entered_pct"],
                "left_tick_share_pct_mean": open_s["left_tick_share_pct"]["mean"],
                "n_left_to_right_mean": open_s["n_left_to_right"]["mean"],
                "cover_left_pct_mean": open_s["cover_left_pct"]["mean"],
                "cover_right_pct_mean": open_s["cover_right_pct"]["mean"],
                "cover_all_pct_mean": open_s["cover_all_pct"]["mean"]})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness_door.csv", index=False, float_format="%.6f")

    # 分ごとの「右の部屋に入った回の割合」
    mins = np.arange(0, 61)
    curve = pd.DataFrame({"minute": mins,
                          "entered_pct_two_rooms": [100 * float((df["entry_min"] <= m).mean()) for m in mins],
                          "entered_pct_open": [100 * float((dfo["entry_min"] <= m).mean()) for m in mins]})
    curve.to_csv(RES / "entered_by_minute.csv", index=False, float_format="%.6f")

    out = {"field_check": chk, "field_run_check": runchk, "scene_seed": SEED, "runs": RUNS, "minutes": 60,
           "two_rooms_cells": {**cells, "free": int((~f["block"]).sum()), "reach_centers": int(f["reach"].sum()),
                               "unreachable": int(((~f["block"]) & ~f["sweep"]).sum())},
           "open_cells": {**cells_o, "free": int((~fo["block"]).sum())},
           "two_rooms": main_s, "open_floor": open_s, "check_40runs": note40}
    json.dump(out, open(RES / "a1771_main.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 図1：右の部屋に入った回の割合（分ごと）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(curve["minute"], curve["entered_pct_open"], color=GRAY, lw=2, label="仕切りなし（右半分に入った）")
    ax.plot(curve["minute"], curve["entered_pct_two_rooms"], color=BLUE, lw=2.2, label="扉80cmの2部屋（右の部屋に入った）")
    ax.set_ylim(0, 100); ax.set_xlim(0, 60)
    ax.set_xlabel("出発からの時間（分）"); ax.set_ylabel("その分までに入った回の割合（%、200回）")
    ax.set_title("扉が80cmだと、60分たっても右の部屋に入らない回が残る")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "a1771_entered_by_minute.png", SOURCE.format(seed=SEED))

    # 図2：部屋ごとの掃けた割合と、左にいた刻みの割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    lab = ["左にいた時間", "左の掃けた割合", "右の掃けた割合"]
    a = [main_s["left_tick_share_pct"]["mean"], main_s["cover_left_pct"]["mean"], main_s["cover_right_pct"]["mean"]]
    b = [open_s["left_tick_share_pct"]["mean"], open_s["cover_left_pct"]["mean"], open_s["cover_right_pct"]["mean"]]
    xx = np.arange(3)
    b1 = ax.bar(xx - 0.2, a, 0.38, color=BLUE, label="扉80cmの2部屋")
    b2 = ax.bar(xx + 0.2, b, 0.38, color=GRAY, label="仕切りなし（左半分・右半分）")
    for rect, v in list(zip(b1, a)) + list(zip(b2, b)):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1, f"{rnd(v, 2):.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylim(0, 100)
    ax.set_ylabel("%（200回の平均）")
    ax.set_title(f"2部屋では60分の平均{rnd(a[0], 2):.2f}%を左の部屋で使い、右の掃けた割合は{rnd(a[2], 2):.2f}%")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1771_rooms_cover.png", SOURCE.format(seed=SEED))

    # 図3：扉の幅を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rr = rob.copy()
    xl = list(rr["door"])
    ax.bar(np.arange(len(xl)) - 0.2, rr["not_entered_pct"], 0.38, color=ORANGE, label="60分で右に入らなかった回")
    ax.bar(np.arange(len(xl)) + 0.2, rr["cover_right_pct_mean"], 0.38, color=BLUE, label="右の掃けた割合（平均）")
    for i, (u, v) in enumerate(zip(rr["not_entered_pct"], rr["cover_right_pct_mean"])):
        ax.text(i - 0.2, u + 1, f"{rnd(u, 2):.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, v + 1, f"{rnd(v, 2):.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(len(xl))); ax.set_xticklabels([f"扉{d}" if d != "仕切りなし" else d for d in xl])
    ax.set_ylim(0, 100); ax.set_ylabel("%（200回）")
    ax.set_title("扉の幅を変えた確かめ（2つの部屋、60分）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1771_door_width.png", SOURCE.format(seed=SEED))

    print(json.dumps({k: out[k] for k in ("two_rooms_cells", "two_rooms", "open_floor", "check_40runs")},
                     ensure_ascii=False, indent=1, default=float))
    print(rob.to_string())
    print("field", chk["match"], runchk["match"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
