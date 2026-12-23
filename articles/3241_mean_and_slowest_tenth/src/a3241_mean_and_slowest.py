"""3241 32枚の板で平均の歩数が縮む割合と、遅い1割の人の歩数が縮む割合とは、何ポイント違うのか？（案内板の置き場所）

共通の場（場の種3237）の、でたらめな置き方の先頭2,000通りに32枚を置く。
置き方ごとに、まだ着いていない割合を1歩ずつ送り、平均の歩数と、歩数の多い方から1割の人の平均を出す。
"""
import itertools
import json
import numpy as np
from common import (make_field, make_net, know_with, turn, still_walking, slow_mean, walk, busy_order, mean_band,
                    q_inv, round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, BOARD, KNOW, SLOW, RES,
                    DATA, save, plt, BLUE, INK, GRAY)

SRC = "出典：作成者が置いた架空のデータ（記事3241。乱数の種 3237）"
NONE = np.empty((1, 0), int)
NET = make_net()
SHORT = 14
PLACES_HERE = 2000


def orders(seed, n):
    """でたらめな置き方の角の順（共通の場と同じ引き方の、先頭の n 通り）"""
    return np.random.default_rng([seed, 0]).random((n, 63)).argsort(1)


def ties(net, frm, m):
    """角 frm に近い所から m か所を取る選び方の全部（目的の所を除く。最後の歩数の角は一部だけ選ぶ）"""
    d = abs(np.arange(64) % 8 - frm % 8) + abs(np.arange(64) // 8 - frm // 8)
    c = np.array([k for k in range(64) if k != net["goal"]]); d = d[c]; line = np.sort(d)[m - 1]; a = c[d < line].tolist()
    return np.array([a + list(t) for t in itertools.combinations(c[d == line].tolist(), m - len(a))])


def spread(v):
    """置き方ごとの違い：10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def cut(corners, share=SLOW, base=KNOW):
    """板なしと板ありの、平均の歩数と遅い share の人の歩数、9割の人が着く歩数"""
    L0 = still_walking(NET, turn(NET, know_with(NONE, base=base))); m, w, p = [], [], []
    for a in range(0, len(corners), 500):
        L = still_walking(NET, turn(NET, know_with(corners[a:a + 500], base=base)))
        m.append(L.sum(1)); w.append(slow_mean(L, share)); p.append((L > .1).sum(1))
    return {"m0": float(L0.sum()), "w0": float(slow_mean(L0, share)[0]), "p0": int((L0 > .1).sum()),
            "m": np.concatenate(m), "w": np.concatenate(w), "p": np.concatenate(p)}


def shares(c):
    """縮む割合（%）：歩数の全部で見る a・b と、最短14歩を超えた分で見る xa・xb（a が平均、b が遅い側）"""
    a, b = 100 * (1 - c["m"] / c["m0"]), 100 * (1 - c["w"] / c["w0"])
    xa = 100 * (c["m0"] - c["m"]) / (c["m0"] - SHORT); xb = 100 * (c["w0"] - c["w"]) / (c["w0"] - SHORT)
    return a, b, xa, xb


def row(name, c):
    a, b, xa, xb = shares(c); one = len(a) == 1
    r = {"case": name, "places": len(a), "mean_none": c["m0"], "mean_board": float(c["m"].mean()), "slow_none": c["w0"],
         "slow_board": float(c["w"].mean()), "cut_mean_pct": float(a.mean()), "cut_slow_pct": float(b.mean())}
    for k, d in (("gap_pt", b - a), ("extra_gap_pt", xb - xa)):
        r[k], r[k + "_low"], r[k + "_high"] = (float(d[0]),) * 3 if one else mean_band(d)
    r["cut_mean_extra_pct"], r["cut_slow_extra_pct"] = float(xa.mean()), float(xb.mean())
    return r


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    o = orders(FIELD_SEED, PLACES_HERE); c = cut(o[:, :32]); a, b, xa, xb = shares(c)
    out["main"] = {
        "places": PLACES_HERE, "mean_none": c["m0"], "mean_board": mean_band(c["m"]), "slow_none": c["w0"], "slow_board": mean_band(c["w"]),
        "cut_mean_pct": mean_band(a), "cut_slow_pct": mean_band(b), "gap_pt": mean_band(b - a), "gap_q10_q50_q90": spread(b - a),
        "gap_min": float((b - a).min()), "slow_larger_pct": float(100 * (b > a).mean()),
        "cut_mean_steps": mean_band(c["m0"] - c["m"]), "cut_slow_steps": mean_band(c["w0"] - c["w"]),
        "extra": {"mean_none": c["m0"] - SHORT, "mean_board": float(c["m"].mean() - SHORT), "slow_none": c["w0"] - SHORT,
                  "slow_board": float(c["w"].mean() - SHORT), "cut_mean_pct": mean_band(xa), "cut_slow_pct": mean_band(xb),
                  "gap_mean_minus_slow_pt": mean_band(xa - xb), "gap_q10_q50_q90": spread(xa - xb),
                  "mean_larger_pct": float(100 * (xa > xb).mean())},
        "step_at_90pct": {"none": c["p0"], "board_mean": float(c["p"].mean())}}
    # ---- 場の作り直し ----
    re = []
    for k in range(1, 6):
        q = shares(cut(orders(FIELD_SEED * 100 + k, PLACES_HERE)[:, :32]))
        re.append({"seed": FIELD_SEED * 100 + k, "cut_mean_pct": float(q[0].mean()), "cut_slow_pct": float(q[1].mean()),
                   "gap_pt": float((q[1] - q[0]).mean()), "extra_gap_mean_minus_slow_pt": float((q[2] - q[3]).mean())})
    out["remake"] = re
    # ---- 枚数・遅い側の取り方・置き方・道が分かる割合を変える ----
    few = o[:1000]; count = [row(f"{m}枚", cut(few[:, :m])) for m in (8, 16, 32, 48, 63)]
    top = busy_order(make_field(places=2)["seen"][0]); cases = []
    for sh, nm in ((.01, "遅い方から1%"), (.05, "遅い方から5%"), (.2, "遅い方から2割"), (.5, "遅い方から半分")):
        cases.append(row(nm, cut(few[:, :32], sh)))
    for nm, x in (("人の多い角から32枚", top[:, :32]), ("目的の所の手前に32枚", ties(NET, 63, 32)), ("入口の近くに32枚", ties(NET, 0, 32)),
                  ("人の少ない角から32枚", top[:, ::-1][:, :32])):
        cases.append(row(nm, cut(x)))
    for kn in (.4, .8):
        cases.append(row(f"板のない角で道が分かる割合{round(100 * kn)}%", cut(few[:, :32], base=kn)))
    out["by_count"], out["cases"] = count, cases
    wcsv(DATA / "by_count.csv", count); wcsv(RES / "cases.csv", cases)
    # ---- 人を歩かせた値との照らし合わせ（1つ目の置き方） ----
    chk = {}
    for nm, x, s in (("none", NONE, 0), ("board32_first_place", o[:1, :32], 1)):
        P = turn(NET, know_with(x)); st_, _ = walk(NET, P, 20000, np.random.default_rng([3241, s])); L = still_walking(NET, P)
        chk[nm] = {"people": 20000, "walk_mean": mean_band(st_), "solved_mean": float(L.sum()),
                   "walk_slow": mean_band(np.sort(st_)[-2000:])[0], "solved_slow": float(slow_mean(L)[0])}
    out["walk_check"] = chk
    # ---- まだ着いていない割合 ----
    L0 = still_walking(NET, turn(NET, know_with(NONE)))[0][:61]
    L1 = sum(still_walking(NET, turn(NET, know_with(o[k:k + 500, :32])))[:, :61].sum(0) for k in range(0, PLACES_HERE, 500)) / PLACES_HERE
    wcsv(DATA / "still_walking.csv", [{"steps": t, "none_pct": float(100 * L0[t]), "board32_pct": float(100 * L1[t])} for t in range(0, 61, 2)])
    with open(RES / "a3241_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：2つの物差し ----
    M = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, tt, v in ((axes[0], "歩数の全部で見る", (M["cut_mean_pct"], M["cut_slow_pct"])),
                      (axes[1], "最短14歩を超えた分だけで見る", (M["extra"]["cut_mean_pct"], M["extra"]["cut_slow_pct"]))):
        for i, (q, h) in enumerate(zip(v, (None, "///"))):
            ax.bar(i, q[0], width=.58, color=BLUE if h is None else "white", edgecolor=BLUE, hatch=h, label=("平均", "遅い1割の人の平均")[i])
            ax.errorbar(i, q[0], yerr=[[q[0] - q[1]], [q[2] - q[0]]], color=INK, lw=1, capsize=4)
            ax.text(i, q[0] + 1.5, lab(q[0]) + "%", ha="center", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["平均", "遅い1割"]); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 68)
    axes[0].set_ylabel("32枚の板で縮む割合（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("同じ縮みでも、物差しを変えると大きい側が入れかわる", y=1.0, fontsize=13)
    save(fig, "a3241_two_measures.png", SRC + "。でたらめに32枚を置いた2,000通りの平均。細い線は平均の幅")

    # ---- 図2：枚数ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); x = [int(r["case"][:-1]) for r in count]
    for ax, tt, ka, kb in ((axes[0], "歩数の全部で見る", "cut_mean_pct", "cut_slow_pct"),
                           (axes[1], "最短14歩を超えた分だけで見る", "cut_mean_extra_pct", "cut_slow_extra_pct")):
        ax.plot(x, [r[ka] for r in count], "-o", color=BLUE, label="平均")
        ax.plot(x, [r[kb] for r in count], "--s", color=BLUE, mfc="white", label="遅い1割の人の平均")
        ax.set_xticks(x); ax.set_xlabel("でたらめに置く板の枚数"); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 100); ax.set_xlim(0, 66)
    axes[0].set_ylabel("縮む割合（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("枚数を変えても、物差しごとの大小は同じ", y=1.0, fontsize=13)
    save(fig, "a3241_by_count.png", SRC + "。1,000通りの平均。63枚は目的の所を除く全部の角")

    # ---- 図3：まだ着いていない割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); t = np.arange(0, 61, 2)
    ax.step(t, 100 * L0[::2], where="post", color=GRAY, lw=2.2, label="板なし"); ax.step(t, 100 * L1[::2], where="post", color=BLUE, lw=2.2, label="でたらめに32枚")
    ax.axhline(10, color=INK, lw=1, ls=":"); ax.text(60, 11.5, "この線より下が遅い1割", ha="right", fontsize=9.5)
    ax.axvline(SHORT, color=INK, lw=1, ls=":"); ax.text(13.4, 40, "最短14歩", ha="right", fontsize=9.5)
    ax.set_xlabel("歩いた歩数"); ax.set_ylabel("まだ着いていない人の割合（%）"); ax.set_xlim(0, 60); ax.set_ylim(0, 104); ax.legend(frameon=False)
    ax.set_title("板で右の長い尾が短くなる。14歩より左には縮まない")
    save(fig, "a3241_still_walking.png", SRC + "。青は2,000通りの平均")


if __name__ == "__main__":
    main()
