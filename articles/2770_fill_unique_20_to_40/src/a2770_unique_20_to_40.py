"""2770 手がかりを20・25・30・35・40個と増やすと、答えが1つに決まる割合はどの個数で急に上がるのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚で、消す順の前から k 個を残した盤のうち答えが1つの割合を、k＝20〜50 で数える。
「急に上がる」＝20〜40個の5個ごとの上がり（ポイント）がいちばん大きい区間。
確かめ：1個ごとの上がり、盤の作り直し5通り（種 277001〜277005）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, unique_rate, is_unique, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2770
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。答えの盤1,000枚、場の種2769"
KS = list(range(20, 51))
MAIN = [20, 25, 30, 35, 40]
WIDE = [20, 25, 30, 35, 40, 45, 50]


def r4(x):
    return round_half_up(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def first_unique_k(b, lo=24, hi=81):
    """答えが1つになる最初の手がかりの数。手がかりは入れ子なので、一度1つになれば増やしても1つのまま。
    だから2つに分けて探せる（lo 個では1つでなく、hi 個では1つ、から始める）。
    24個で1つでないなら20〜23個でも1つでない（入れ子なので）。20個を直に調べるのは重いので24個から始める"""
    assert not is_unique(puzzle_random(b, lo))
    while hi - lo > 1:
        m = (lo + hi) // 2
        if is_unique(puzzle_random(b, m)):
            hi = m
        else:
            lo = m
    return hi


def curve(first):
    return {k: float((first <= k).mean() * 100) for k in KS}


def jumps5(rate, ks):
    return [{"from": a, "to": b, "rise_pt": r4(rate[b] - rate[a])} for a, b in zip(ks[:-1], ks[1:])]


def top(js):
    m = max(js, key=lambda x: x["rise_pt"]); return f"{m['from']}→{m['to']}", m["rise_pt"]


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 1個ごとに全部数える ----
    rate = {k: unique_rate(B, puzzle_random, k)[0] for k in KS}
    print("rates", round(time.time() - t0, 1))
    first = np.array([first_unique_k(b) for b in B])
    assert curve(first) == rate                         # 2つに分けて探した値と、個数ごとに全部数えた値が同じ
    j5 = jumps5(rate, WIDE); jm = [x for x in j5 if x["to"] <= 40]
    j1 = [{"from": k, "to": k + 1, "rise_pt": r4(rate[k + 1] - rate[k])} for k in KS[:-1]]
    out["main"] = {
        "rate_pct": {str(k): r4(rate[k]) for k in KS}, "rise_by_5": j5,
        "steepest5_in_20_40": top(jm), "steepest5_in_20_50": top(j5), "steepest1_in_20_50": top(j1),
        "steepest1_in_20_40": top([x for x in j1 if x["to"] <= 40]),
        "first_k_over_0": min(k for k in KS if rate[k] > 0), "first_k_over_50": min(k for k in KS if rate[k] > 50),
        "curve_equals_bisect": True,
        "first_unique_k": {"mean": r4(first.mean()), "min": int(first.min()), "q10": int(q_inv(first, .1)),
                           "median": int(q_inv(first, .5)), "q90": int(q_inv(first, .9)), "max": int(first.max())}}
    print("main", out["main"])

    # ---- 作り直し ----
    ref = []; curves = []
    for s in range(1, 6):
        seed = NO * 100 + s
        f = np.array([first_unique_k(b) for b in make_field(seed=seed)]); c = curve(f); curves.append(c)
        jj = jumps5(c, WIDE)
        ref.append({"seed": seed, **{f"rate_{k}": r4(c[k]) for k in WIDE}, **{f"rise_{x['from']}_{x['to']}": x["rise_pt"] for x in jj},
                    "steepest5_in_20_40": top([x for x in jj if x["to"] <= 40])[0], "steepest5_in_20_50": top(jj)[0],
                    "steepest1": top([{"from": k, "to": k + 1, "rise_pt": r4(c[k + 1] - c[k])} for k in KS[:-1]])[0],
                    "first_k_over_50": min(k for k in KS if c[k] > 50), "first_k_over_0": min(k for k in KS if c[k] > 0)})
        print("refield", s, round(time.time() - t0, 1), ref[-1])
    out["refield"] = {"rows": ref}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "rate_by_clues.csv", [{"clues": k, "unique_pct": r4(rate[k]), "rise_from_prev_pt": "" if k == 20 else r4(rate[k] - rate[k - 1]),
                                       "refield_min_pct": r4(min(c[k] for c in curves)), "refield_max_pct": r4(max(c[k] for c in curves))} for k in KS])
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "first_unique_clues.csv", [{"board": j + 1, "first_unique_clues": int(v)} for j, v in enumerate(first)])

    # ---- 図1：割合の上がり方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.axvspan(35, 40, color="#fdeee6", lw=0)
    ax.fill_between(KS, [min(c[k] for c in curves) for k in KS], [max(c[k] for c in curves) for k in KS], color=LIGHT, alpha=0.6, lw=0,
                    label="作り直した5通りの幅")
    ax.plot(KS, [rate[k] for k in KS], color=BLUE, lw=1.8, label="主な場（1,000枚）")
    ax.plot(MAIN, [rate[k] for k in MAIN], "o", color=ORANGE, ms=7, label="問いの5つの個数")
    for k in MAIN:
        ax.annotate(f"{rate[k]:.1f}%" if rate[k] else "0%", (k, rate[k]), textcoords="offset points",
                    xytext=(4, 9) if k == 20 else (-6, 9), ha="left" if k == 20 else ("right" if k > 30 else "center"), fontsize=9.5)
    ax.set_xlim(19.5, 50.5); ax.set_ylim(0, 100); ax.set_xticks(WIDE)
    ax.set_xlabel("でたらめに残した手がかりの数"); ax.set_ylabel("答えが1つに決まる盤（%）")
    ax.set_title("35個から40個で大きく上がり、40個の先でも上がり続ける"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_rate_curve.png", SRC + "。薄い色の帯は35〜40個")

    # ---- 図2：5個ごとの上がり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    xs = range(len(j5)); ys = [x["rise_pt"] for x in j5]
    ax.bar(xs, ys, color=[ORANGE if x["from"] == 35 else (BLUE if x["to"] <= 40 else GRAY) for x in j5], width=0.6)
    for i, x in enumerate(j5):
        vs = [r[f"rise_{x['from']}_{x['to']}"] for r in ref]
        ax.plot([i, i], [min(vs), max(vs)], color=INK, lw=1.6, label="作り直した5通りの幅" if i == 0 else None)
        ax.text(i, max(max(vs), ys[i]) + 0.6, f"{ys[i]:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x['from']}→{x['to']}個" for x in j5], fontsize=9.5)
    ax.set_ylim(0, 32); ax.set_ylabel("5個ふやした時の上がり（ポイント）")
    ax.set_title("5個ごとの上がり（灰色は問いの範囲の外）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_rise_by_5.png", SRC)

    # ---- 図3：盤ごとの、答えが1つになる最初の個数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    xs = np.arange(first.min(), first.max() + 1); ys = [(first == x).sum() for x in xs]
    ax.bar(xs, ys, color=[BLUE if x <= 40 else GRAY for x in xs], width=0.85)
    ax.set_xlabel("答えが1つになった最初の手がかりの数"); ax.set_ylabel("盤の数（1,000枚のうち）")
    ax.set_title("盤ごとに見た、答えが1つになる個数（青は40個まで）")
    save(fig, f"a{NO}_first_unique.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
