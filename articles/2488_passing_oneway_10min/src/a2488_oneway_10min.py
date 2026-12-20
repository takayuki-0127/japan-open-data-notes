"""2488 10分ごとに一方通行の向きを切りかえる決まりは、1時間に何往復より少ないと、すれ違える場所なしで待つより待ち時間が長くなるのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・すれ違える場所なし・30日。
一方通行＝run(F, 量, oneway=600)（0秒から600秒は行きだけ、次の600秒は帰りだけ、…。自分の向きの時間が終わるまでに
反対の端を出られるときだけ入る）。比べる相手＝共通の場の決まり（先に待ち始めた方が先）。
来る量を1時間10〜45往復まで1往復ずつ数え、一方通行の平均の待ちの方が長い、いちばん多い往復を探す。
確かめ：切りかえ5分・15分、通路60・200m、場の種を変える（make_field(seed=248801〜248805)）。
足した物差し：一方通行で、来る時刻が切りかえの1周（2×period 秒）の中でならされているとき、入れる秒が
period−走る秒＋1 だけあるので、待ちの目安＝（2×period−入れる秒）²÷（2×2×period）（同じ向きの5秒の間は入れない）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2488×100+k）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, RES, DATA, save, rhu_int,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS, LENGTH, SPEED_GO, SPEED_BACK)

NO = 2488
LEVELS = list(range(10, 46))
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def guide(period, length=LENGTH):
    """一方通行の待ちの目安（来る時刻が1周の中でならされているとき、5秒の間は入れない）"""
    out = {}
    for name, v in (("go", SPEED_GO), ("back", SPEED_BACK)):
        run_s = int(rhu_int(length / v))
        win = period - run_s + 1
        out[name] = (2 * period - win) ** 2 / (2 * 2 * period)
    return out


def grid(field, period=600, length=LENGTH, levels=LEVELS, label="", cache=None):
    """cache：同じ場・同じ長さの「向かい合ったら待つ」の結果を使い回す（切りかえの長さを変えても同じ値になるため）"""
    rows = []
    for l in levels:
        o = run(field, l, oneway=period, length=length)
        if cache is not None and (length, l) in cache:
            f = cache[(length, l)]
        else:
            f = run(field, l, length=length)
            if cache is not None:
                cache[(length, l)] = f
        wo = o["wait"].astype(float); wf = f["wait"].astype(float)
        go = o["dir"] == 1
        rows.append({"setting": label, "period": period, "length": length, "trips_per_h": l,
                     "oneway_mean": float(wo.mean()), "fcfs_mean": float(wf.mean()),
                     "oneway_minus_fcfs": float(wo.mean() - wf.mean()),
                     "oneway_longer": bool(wo.mean() > wf.mean()),
                     "oneway_mean_go": float(wo[go].mean()), "oneway_mean_back": float(wo[~go].mean()),
                     "oneway_share_wait0": float((wo == 0).mean()), "fcfs_share_wait0": float((wf == 0).mean()),
                     "fcfs_done_go_per_h": float(f["done_go_in_day"].mean() / 8),
                     "n": int(len(wo))})
    longer = [r["trips_per_h"] for r in rows if r["oneway_longer"]]
    shorter = [r["trips_per_h"] for r in rows if not r["oneway_longer"]]
    upto = max(longer) if longer else None
    summ = {"setting": label, "period": period, "length": length,
            "oneway_longer_upto": upto,
            "first_shorter": min(shorter) if shorter else None,
            "clean_switch": bool(longer and shorter and max(longer) < min(shorter)),
            "n_longer": len(longer), "n_shorter": len(shorter),
            "oneway_range": [min(r["oneway_mean"] for r in rows), max(r["oneway_mean"] for r in rows)]}
    return rows, summ


def write_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, "") for k in keys])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    cache = {}
    main_rows, main_s = grid(F, label="共通の場（切りかえ10分・120m）", cache=cache)
    g = guide(600)
    out["main"] = {"summary": main_s, "rows": main_rows,
                   "guide_oneway_wait": {"go": g["go"], "back": g["back"], "mean_equal_counts": (g["go"] + g["back"]) / 2}}
    print("main", round(time.time() - t0, 1))

    robust_s, robust_rows = [main_s], []
    for label, kw in (("切りかえ5分", dict(period=300)), ("切りかえ15分", dict(period=900)),
                      ("通路60m", dict(length=60.0)), ("通路200m", dict(length=200.0))):
        rows, s = grid(F, label=label, cache=cache, **kw)
        g = guide(s["period"], s["length"]); s["guide_mean_equal_counts"] = (g["go"] + g["back"]) / 2
        robust_s.append(s); robust_rows += rows
        print(label, round(time.time() - t0, 1))
    for k in range(1, 6):
        seed = NO * 100 + k
        rows, s = grid(make_field(seed=seed), label=f"場の種{seed}")
        s["seed"] = seed
        robust_s.append(s); robust_rows += rows
    print("seeds", round(time.time() - t0, 1))
    out["robust"] = {"summary": robust_s, "rows": robust_rows}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["setting", "period", "length", "trips_per_h", "oneway_mean", "fcfs_mean", "oneway_minus_fcfs", "oneway_longer",
            "oneway_mean_go", "oneway_mean_back", "oneway_share_wait0", "fcfs_share_wait0", "fcfs_done_go_per_h", "n"]
    write_csv(RES / "main_grid.csv", main_rows, keys)
    write_csv(DATA / "grid_settings.csv", main_rows + robust_rows, keys)
    write_csv(RES / "robust.csv", robust_s, ["setting", "period", "length", "oneway_longer_upto", "first_shorter",
                                            "clean_switch", "n_longer", "n_shorter", "oneway_range",
                                            "guide_mean_equal_counts"])

    # ---- 図1：来る量ごとの平均の待ち ----
    L = [r["trips_per_h"] for r in main_rows]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(L, [r["oneway_mean"] for r in main_rows], color=ORANGE, marker="o", ms=3.5, lw=1.8, label="10分ごとに一方通行")
    ax.plot(L, [r["fcfs_mean"] for r in main_rows], color=BLUE, marker="o", ms=3.5, lw=1.8,
            label="すれ違える場所なしで待つ（先に待ち始めた方が先）")
    up = main_s["oneway_longer_upto"]
    ax.axvline(up + 0.5, color=GRAY, lw=1, ls="--")
    ax.text(up + 0.3, 260, f"{up}往復まで一方通行の方が長い\n{main_s['first_shorter']}往復から短い",
            ha="right", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("1時間の往復の数"); ax.set_ylabel("1回あたりの待ち時間の平均（秒）")
    ax.set_ylim(0, None); ax.set_xlim(9, 46)
    ax.set_title("一方通行の待ちはほぼ一定、向かい合ったら待つ決まりの待ちは量とともに伸びる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_grid_main.png", SRC + "。すれ違える場所なし、来る量は同じ場の乱数を伸び縮みさせて使う")

    # ---- 図2：境目のまわり（差） ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    near = [r for r in main_rows if r["trips_per_h"] >= 35]
    x = [r["trips_per_h"] for r in near]; d = [r["oneway_minus_fcfs"] for r in near]
    ax.bar(x, d, color=[ORANGE if v > 0 else BLUE for v in d], width=0.7)
    for xi, v in zip(x, d):
        ax.text(xi, v + (2 if v > 0 else -2), f"{v:.1f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xlabel("1時間の往復の数"); ax.set_ylabel("一方通行−向かい合ったら待つ（秒）")
    ax.set_ylim(min(d) * 1.25, max(d) * 1.4)
    ax.set_title("35〜45往復の、平均の待ちの差（正なら一方通行の方が長い）")
    save(fig, f"a{NO}_cross_near.png", SRC)

    # ---- 図3：確かめ（境目の往復） ----
    labs = [s["setting"] for s in robust_s]
    vals = [s["oneway_longer_upto"] if s["oneway_longer_upto"] is not None else 0 for s in robust_s]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y = np.arange(len(vals))[::-1]
    colors = [BLUE] + [ORANGE] * 4 + [GRAY] * 5
    ax.barh(y, vals, color=colors, height=0.65)
    for yi, v, s in zip(y, vals, robust_s):
        txt = f"{v}往復まで長い" if s["oneway_longer_upto"] is not None else "10往復でも短い"
        if s["oneway_longer_upto"] == LEVELS[-1]:
            txt = f"{LEVELS[-1]}往復まで全部長い"
        if not s["clean_switch"] and s["oneway_longer_upto"] not in (None, LEVELS[-1]):
            txt += "（入れかわりが1回でない）"
        ax.text(v + 0.5, yi, txt, ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlim(0, 62)
    ax.set_xlabel("一方通行の方が長い、いちばん多い往復（1時間、10〜45往復を数えた）")
    ax.set_title("置き方を変えたときの境目")
    save(fig, f"a{NO}_robust.png", SRC + "。灰色は make_field(seed=248801〜248805)")
    print("sec", round(time.time() - t0, 1), main_s)


if __name__ == "__main__":
    main()
