"""2355 狭い区間で追い越せずに後ろにつかえると、つかえて遅れた時間は全員の合計で何分なのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
一斉（1組・0分）と基本（3組・5分おき・速い組から・人数を均等）で、狭い区間（4〜5km）の
追い越せずに遅れた時間（出口の時刻−自分の速さで出たはずの時刻）を、全員の合計・1人あたり・1分を超えた人の割合で数える。
出口の間を0秒にした場合（追い越せないことだけの分＝前の人が遅いことの分）と比べ、
残り（0.5秒の間の分）を「出口の流れの上限の分」とする。
確かめ：出口の間0.25・1.0秒、狭い区間の場所2km・8km、場を作り直す（種235501〜235505）。
この場面は場面の乱数を使わない（場面の種2355は、場を作り直す確かめの種 2355×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, simulate, paces, make_groups, line_cross, run_course, field_check_rounded,
                    q_inv, round_half_up, FIELD_EXPECTED, BASE, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2355
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画130の共通の場、乱数 seed 2349、200回）"
ONE = dict(groups=1, interval_min=0.0)
SETS = {"one": ONE, "base": dict(BASE)}
LABEL = {"one": "一斉（1組）", "base": "基本（3組・5分おき）"}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def delays(z, e, u, w, groups, interval_min, fast_first=True, split="count", narrow_km=4, narrow_gap=0.5):
    """simulate() と同じ手順で、狭い区間の1人ずつの遅れ（秒）だけを返す軽い版"""
    p, d, pk = paces(z, e, w)
    g = make_groups(d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first)
    T, a, b, delay = run_course(t0, pk, narrow_km, narrow_gap)
    return delay


def stats(dl):
    return {"total_min": float(dl.sum() / 60), "per_runner_min": float(dl.mean() / 60),
            "over1min_pct": float(100 * np.mean(dl > 60)), "zero_pct": float(100 * np.mean(dl <= 1e-9)),
            "median_min": float(q_inv(dl, 0.5) / 60), "q90_min": float(q_inv(dl, 0.9) / 60), "max_min": float(dl.max() / 60)}


def run(field, kw, **extra):
    return [stats(delays(z, e, u, w, **kw, **extra)) for z, e, u, w in field]


def pack(rows):
    return {k: summ([r[k] for r in rows]) for k in rows[0]}


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    # 軽い版が simulate() と同じ遅れになることを催し1〜3で確かめる
    same = True
    for z, e, u, w in field[:3]:
        for kw in SETS.values():
            same &= bool(np.array_equal(simulate(z, e, u, w, **kw)["delay"], delays(z, e, u, w, **kw)))

    main_rows, gap0_rows = {}, {}
    res = {}
    for key, kw in SETS.items():
        main_rows[key] = run(field, kw)
        gap0_rows[key] = run(field, kw, narrow_gap=0.0)
        tot = np.array([r["total_min"] for r in main_rows[key]]); tot0 = np.array([r["total_min"] for r in gap0_rows[key]])
        res[key] = {"gap0.5": pack(main_rows[key]), "gap0": pack(gap0_rows[key]),
                    "slow_front_share_pct": float(100 * tot0.mean() / tot.mean()),
                    "exit_cap_min": float(tot.mean() - tot0.mean()),
                    "exit_cap_share_pct": float(100 * (tot.mean() - tot0.mean()) / tot.mean())}
        print(key, round(time.time() - t_start, 1))
    one_t = np.array([r["total_min"] for r in main_rows["one"]]); base_t = np.array([r["total_min"] for r in main_rows["base"]])
    res["base_over_one_ratio_of_means"] = float(base_t.mean() / one_t.mean())
    res["base_minus_one_mean"] = float(base_t.mean() - one_t.mean())
    res["base_less_than_one_runs_pct"] = float(100 * np.mean(base_t < one_t))
    out["main"] = res
    out["light_equals_simulate_ev1_3"] = bool(same)

    # ---- 確かめ ----
    rob = []

    def add(variant, key, rows, **info):
        p = pack(rows)
        rob.append({"variant": variant, "setting": LABEL[key], **info, "total_min": p["total_min"]["mean"],
                    "per_runner_min": p["per_runner_min"]["mean"], "over1min_pct": p["over1min_pct"]["mean"]})
    for key in SETS:
        add("出口の間0秒（追い越せないことだけ）", key, gap0_rows[key], narrow_km=4, gap_s=0.0, field_seed=2349)
        add("出口の間0.5秒（主な比べ）", key, main_rows[key], narrow_km=4, gap_s=0.5, field_seed=2349)
    for gp in (0.25, 1.0):
        for key, kw in SETS.items():
            add(f"出口の間{gp}秒", key, run(field, kw, narrow_gap=gp), narrow_km=4, gap_s=gp, field_seed=2349)
        print("gap", gp, round(time.time() - t_start, 1))
    for km in (2, 8):
        for key, kw in SETS.items():
            add(f"狭い区間を{km}〜{km + 1}km", key, run(field, kw, narrow_km=km), narrow_km=km, gap_s=0.5, field_seed=2349)
        print("km", km, round(time.time() - t_start, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        fld = list(iter_field(seed=sd))
        for key, kw in SETS.items():
            add(f"場を作り直す（種{sd}）", key, run(fld, kw), narrow_km=4, gap_s=0.5, field_seed=sd)
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "runs_delay.csv", "w", encoding="utf-8") as fo:
        fo.write("event,one_total_min,one_gap0_total_min,one_over1min_pct,base_total_min,base_gap0_total_min,base_over1min_pct\n")
        for i in range(len(field)):
            a, a0, b, b0 = main_rows["one"][i], gap0_rows["one"][i], main_rows["base"][i], gap0_rows["base"][i]
            fo.write(f"{i + 1},{a['total_min']:.6f},{a0['total_min']:.6f},{a['over1min_pct']:.6f},"
                     f"{b['total_min']:.6f},{b0['total_min']:.6f},{b['over1min_pct']:.6f}\n")
    z, e, u, w = field[0]
    ev1 = {key: np.sort(delays(z, e, u, w, **kw)) / 60 for key, kw in SETS.items()}
    xs = np.round(np.arange(0, 12.01, 0.25), 2)
    with open(DATA / "event1_over_share.csv", "w", encoding="utf-8") as fo:
        fo.write("delay_min,one_share_over_pct,base_share_over_pct\n")
        for x in xs:
            fo.write(f"{x:.2f},{100 * np.mean(ev1['one'] > x):.6f},{100 * np.mean(ev1['base'] > x):.6f}\n")

    # ---- 図1：合計を2つの分に分ける ----
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    lab = [LABEL["one"], LABEL["base"]]
    v0 = [res[k]["gap0"]["total_min"]["mean"] for k in SETS]
    v1 = [res[k]["gap0.5"]["total_min"]["mean"] for k in SETS]
    ax.bar([0, 1], v0, color=BLUE, width=0.55, label="前の人が遅いことの分（出口の間0秒で数えた値）")
    ax.bar([0, 1], [b - a for a, b in zip(v0, v1)], bottom=v0, color=ORANGE, width=0.55, label="出口の流れの上限の分（残り）")
    for i in range(2):
        ax.text(i, v1[i] * 1.02, f"合計{round_half_up(v1[i], 3):,.3f}分", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(lab)
    ax.set_ylabel("追い越せずに遅れた時間の合計（分、200回の平均）")
    ax.set_ylim(0, max(v1) * 1.25)
    ax.set_title("狭い区間（4〜5km）でつかえて遅れた時間")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_total_split.png", SRC)

    # ---- 図2：催し1の、遅れが x 分を超えた人の割合 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    for key, col in (("one", GRAY), ("base", BLUE)):
        ax.plot(xs, [100 * np.mean(ev1[key] > x) for x in xs], color=col, lw=1.8, label=LABEL[key])
    ax.axvline(1.0, color=INK, lw=0.7, ls=":")
    ax.set_xlabel("遅れた時間（分）"); ax.set_ylabel("遅れがこれを超えた人の割合（%）")
    ax.set_xlim(0, 8); ax.set_ylim(0, 100)
    ax.set_title("催し1回目：1人ずつの遅れ（3,000人）")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_event1_over_share.png", SRC + "。催し1回目")

    # ---- 図3：出口の間を変える ----
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    gaps = [0.0, 0.25, 0.5, 1.0]
    for key, col in (("one", GRAY), ("base", BLUE)):
        ys = [next(r["total_min"] for r in rob if r["setting"] == LABEL[key] and r["narrow_km"] == 4 and r["gap_s"] == g
                   and r["field_seed"] == 2349) for g in gaps]
        ax.plot(gaps, ys, marker="o", color=col, label=LABEL[key])
        for g, y in zip(gaps, ys):
            if key == "one":
                ax.text(g - 0.02, y + 500, f"{round_half_up(y, 1):,.1f}", ha="right", va="bottom", fontsize=8.5, color=col)
            else:
                ax.text(g + 0.02, y - 500, f"{round_half_up(y, 1):,.1f}", ha="left", va="top", fontsize=8.5, color=col)
    ax.set_xticks(gaps); ax.set_xticklabels(["0秒", "0.25秒", "0.5秒\n（共通の場）", "1.0秒"])
    ax.set_xlabel("狭い区間の出口を続けて出る間"); ax.set_ylabel("遅れた時間の合計（分、200回の平均）")
    ax.set_ylim(0, 45000); ax.set_xlim(-0.1, 1.1)
    ax.set_title("出口の間を変えた確かめ")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_gap_checks.png", SRC, y=-0.07)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
