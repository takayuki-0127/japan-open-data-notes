"""2667 読むときは1台で答える決まりにすると、読むときも過半数で答える決まりより、読めない割合はどれだけ下がり、まだ書かれていない台から読む割合は何%になるのか？（台の多数決）

企画156の共通の場（場の種2661）の M1〜M3。書くときは過半数（2台以上動いているとき書ける）。
読む決まり：過半数で答える（2台以上動いていれば読める）／1台で答える（1台でも動いていれば、動いている台からでたらめに1台を選んで答える）。
追いつく間：止まった台は直ったあと、止まっていた長さの10分の1（分、切り上げ）の間、まだ書かれていない記録がある
（追いつく間にまた止まれば止まりが先。年の終わりで切る）。
まだ書かれていない台から読む割合＝読める分のうち、選んだ台が追いつく間にいる割合（時間で重みを付ける。
動いている台が a 台、そのうち追いつく間の台が s 台の区切りでは s÷a）。
確かめ：追いつく間を止まっていた長さの0.05・0.2・0.5・1倍、5台、場を作り直す（seed 266701〜266705）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, iter_chunks, formula_down, down_thr, field_check, FIELD_EXPECTED,
                    round_half_up, T_YEAR, P_DOWN, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2667
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（M1〜M3、乱数 seed 2661）"
RATIOS = (0.05, 0.1, 0.2, 0.5, 1.0)
MAIN_RATIO = 0.1
R = round_half_up


def catch_intervals(G, ratio):
    """台ごとの追いつく間 [直った時刻, 直った時刻＋ceil(止まっていた長さ×ratio))（年の終わりで切る）"""
    L = G["end"] - G["start"]
    cs = G["end"]
    ce = np.minimum(G["end"] + np.ceil(L * ratio).astype(np.int64), G["T"])
    ce = np.where(L > 0, ce, cs)
    n = G["start"].shape[1]
    return [(cs[:, i, :], ce[:, i, :]) for i in range(n)]


def read_stats(G, ratios):
    """読めない割合（過半数・1台）と、まだ書かれていない台から読む割合を、追いつく間の置き方ごとに数える"""
    n = G["start"].shape[1]
    extra = []
    for r in ratios:
        extra += catch_intervals(G, r)
    acc_tot = 0.0; acc_m = 0.0; acc_1 = 0.0; acc_ok = 0.0
    acc_stale = np.zeros(len(ratios)); acc_catch = np.zeros(len(ratios))
    thr = down_thr(n)
    for y0, S in iter_chunks(G, extra=extra):
        down = S["down"]; alive = ~down
        na = alive.sum(1)
        w = S["length"].astype(float)
        ok = na >= 1
        okm = down.sum(1) < thr
        acc_tot += w.sum(); acc_m += (w * ~okm).sum(); acc_1 += (w * ~ok).sum(); acc_ok += w[ok].sum()
        for j in range(len(ratios)):
            st = S["extra"][:, j * n:(j + 1) * n] & alive
            ns = st.sum(1)
            acc_stale[j] += (w[ok] * ns[ok] / na[ok]).sum()
            acc_catch[j] += (w[:, None] * st).sum()
    out = {"readm_unavail_pct": R(acc_m / acc_tot * 100, 6), "readm_min": R(acc_m / acc_tot * T_YEAR, 4),
           "read1_unavail_pct": R(acc_1 / acc_tot * 100, 6), "read1_min": R(acc_1 / acc_tot * T_YEAR, 4),
           "drop_min": R((acc_m - acc_1) / acc_tot * T_YEAR, 4), "ratio_m_over_1": R(acc_m / acc_1, 4) if acc_1 > 0 else None,
           "readm_formula_pct": R(formula_down(n, P_DOWN) * 100, 6), "read1_formula_pct": R(P_DOWN ** n * 100, 8),
           "by_ratio": []}
    for j, r in enumerate(ratios):
        out["by_ratio"].append({"catch_ratio": r, "stale_read_pct": R(acc_stale[j] / acc_ok * 100, 4),
                                "catch_time_pct": R(acc_catch[j] / (acc_tot * n) * 100, 4),
                                "catch_min_per_machine_year": R(acc_catch[j] / (acc_tot * n) * T_YEAR, 4)})
    return out


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F5 = take(F, range(5))
    del F
    F3 = take(F5, range(3))
    m3 = read_stats(F3, RATIOS)
    stops = ((F3["end"] > F3["start"]) & (F3["start"] > 0)).sum() / (F3["start"].shape[0] * 3)
    m3["stops_per_machine_year"] = R(stops, 4)
    out["main"] = m3
    out["main_ratio"] = MAIN_RATIO
    mr = [x for x in m3["by_ratio"] if x["catch_ratio"] == MAIN_RATIO][0]
    out["main_summary"] = {"readm_unavail_pct": m3["readm_unavail_pct"], "readm_min": m3["readm_min"],
                           "read1_unavail_pct": m3["read1_unavail_pct"], "read1_min": m3["read1_min"],
                           "drop_min": m3["drop_min"], "ratio_m_over_1": m3["ratio_m_over_1"],
                           "stale_read_pct": mr["stale_read_pct"], "catch_time_pct": mr["catch_time_pct"],
                           "stale_read_majority_pct": 0.0,
                           "readm_formula_pct": m3["readm_formula_pct"], "read1_formula_pct": m3["read1_formula_pct"]}
    # 例：1年目の M1 の最初の止まりと、その前後の3台の様子（図3）
    k0 = int(np.nonzero((F3["end"][0, 0] > F3["start"][0, 0]))[0][0])
    s0, e0 = int(F3["start"][0, 0, k0]), int(F3["end"][0, 0, k0])
    out["example"] = {"year": 1, "machine": "M1", "stop_start": s0, "stop_end": e0, "stop_len": e0 - s0,
                      "catch_len": int(np.ceil((e0 - s0) * MAIN_RATIO))}
    # 確かめ：5台
    out["n5"] = read_stats(F5, (MAIN_RATIO,))
    del F5
    # 確かめ：場を作り直す
    reseed = []
    for sd in [NO * 100 + k for k in range(1, 6)]:
        G = take(make_field(seed=sd, n=3), range(3))
        s = read_stats(G, (MAIN_RATIO,))
        del G
        reseed.append({"seed": sd, "readm_unavail_pct": s["readm_unavail_pct"], "readm_min": s["readm_min"],
                       "read1_unavail_pct": s["read1_unavail_pct"], "read1_min": s["read1_min"],
                       "stale_read_pct": s["by_ratio"][0]["stale_read_pct"]})
    out["reseed"] = reseed
    out["reseed_range"] = {k: [min(x[k] for x in reseed), max(x[k] for x in reseed)] for k in reseed[0] if k != "seed"}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(reseed[0].keys()))
        for x in reseed:
            w.writerow(list(x.values()))
    with open(DATA / "stale_by_catch_ratio.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["catch_ratio", "stale_read_pct", "catch_time_pct", "catch_min_per_machine_year"])
        for x in m3["by_ratio"]:
            w.writerow([x["catch_ratio"], x["stale_read_pct"], x["catch_time_pct"], x["catch_min_per_machine_year"]])

    # 図1：読めない分（1年の平均）
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    vals = [m3["readm_min"], m3["read1_min"]]
    labs = ["過半数で答える（2台以上動いていれば読める）", "1台で答える（1台でも動いていれば読める）"]
    ax.barh([0, 1], vals, color=[GRAY, BLUE], height=0.55)
    for i, (v, pct) in enumerate(zip(vals, [m3["readm_unavail_pct"], m3["read1_unavail_pct"]])):
        ax.text(v * 1.15, i, f"{v:,.3f}分（{pct:.6f}%）", va="center", fontsize=10)
    ax.set_xscale("log"); ax.set_xlim(0.1, 5000)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labs, fontsize=9.5); ax.invert_yaxis()
    ax.set_xlabel("読めない分（1年の平均、分、対数）")
    ax.set_title("3台で読む決まりを変えたときの読めない分（1台1%）")
    save(fig, f"a{NO}_unreadable.png", SRC)

    # 図2：追いつく間の長さと、まだ書かれていない台から読む割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xr = [x["catch_ratio"] for x in m3["by_ratio"]]
    ys = [x["stale_read_pct"] for x in m3["by_ratio"]]
    ax.plot(xr, ys, "o-", color=ORANGE, label="まだ書かれていない台から読む割合（1台で答える）")
    ax.plot(xr, [x["catch_time_pct"] for x in m3["by_ratio"]], "s--", color=GRAY, ms=4,
            label="1台が追いつく間にいる時間の割合")
    for x_, y_ in zip(xr, ys):
        ax.annotate(f"{y_:.4f}%", (x_, y_), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(0.025, 1.6); ax.set_ylim(0, max(ys) * 1.18)
    ax.set_xticks(xr); ax.set_xticklabels([f"{x:g}" for x in xr]); ax.minorticks_off()
    ax.set_xlabel("追いつく間の長さ（止まっていた長さの何倍か、対数の目盛り。主な置き方は0.1）")
    ax.set_ylabel("割合（%）")
    ax.set_title("追いつく間の置き方と、まだ書かれていない台から読む割合")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_stale_by_catch.png", SRC)

    # 図3：例（1年目の M1 の最初の止まり）
    ex = out["example"]
    a, b = ex["stop_start"] - 40, ex["stop_end"] + ex["catch_len"] + 40
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    for i in range(3):
        st, en = F3["start"][0, i], F3["end"][0, i]
        ce = np.minimum(en + np.ceil((en - st) * MAIN_RATIO).astype(np.int64), T_YEAR)
        ax.broken_barh([(a, b - a)], (i - 0.3, 0.6), color=LIGHT)
        for s_, e_, c_ in zip(st, en, ce):
            if e_ > s_ and e_ > a and s_ < b:
                ax.broken_barh([(max(s_, a), min(e_, b) - max(s_, a))], (i - 0.3, 0.6), color=GRAY)
                if c_ > e_:
                    ax.broken_barh([(e_, min(c_, b) - e_)], (i - 0.3, 0.6), color=ORANGE)
    ax.set_yticks(range(3)); ax.set_yticklabels(["M1", "M2", "M3"]); ax.invert_yaxis()
    ax.set_xlim(a, b)
    ax.set_xlabel("1年目の時刻（分）")
    ax.set_title(f"例：M1 が{ex['stop_len']}分止まると、直ったあと{ex['catch_len']}分はまだ書かれていない記録がある", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LIGHT, label="動いている（書かれている）"), Patch(color=GRAY, label="止まっている"),
                       Patch(color=ORANGE, label="追いつく間（まだ書かれていない記録がある）")],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=8.5)
    save(fig, f"a{NO}_catch_example.png", SRC, y=-0.3)
    print(json.dumps({k: out[k] for k in ("main", "main_summary", "example", "n5", "reseed_range")}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"])
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
