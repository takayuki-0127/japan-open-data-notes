"""3881 5個の積み木を、倒れない限りの80%・90%・95%まで横へはみ出させる形を狙うと、ずれ0.5mmと1mmで、崩れるのは何%ずつなのか？（積み木の塔のずれ）

共通の場（種3873）の100,000本の、始めの4段分（8個のときは7段分）のずれを使う。
倒れない限り＝上に k 個のる境目で 20÷k mm ずつ、同じ向きへ出す形。ねらいはその何割か。
1か所の境目だけを見た式の値と、4か所をまとめて数えた値を分けて出す。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3873）。1辺4cmの積み木。揺れ・すべりは入れていない"
PARTS, SPREADS = (80, 90, 95), (0.5, 1.0)

f4 = lambda v: round_half_up(v, 4)
band4 = lambda t: [f4(v) for v in t]
RULES = ["①ずれを0.8倍", "②ずれを1.25倍", "③平らな散らばり", "④10段に1段ほどだけ3倍", "⑤上の段ほど大きい", "⑥塔で違う（交互）", "⑦ふち1mmは支えない", "⑧積み終わった形だけ"]


def other_draws(kind):
    """ずれの形を変えたもと（標準偏差1）。flat＝平らな散らばり、far＝10段に1段ほどだけ3倍ずれる"""
    rng = np.random.default_rng([FIELD_SEED, 2 if kind == "flat" else 3])
    shape = (TOWERS, LEVELS - 1, 2)
    if kind == "flat":
        return rng.uniform(-3 ** .5, 3 ** .5, shape)
    g = rng.standard_normal(shape); far = rng.random(shape[:2] + (1,)) < 0.1
    return g * np.where(far, 3, 1) / 1.8 ** .5


def rule_cases(z):
    """決まりを1つだけ変えた8通り：（名前、ずれのもと、1辺の半分、積み終わった形だけで見るか）"""
    up = (0.8 + 0.02 * np.arange(2, LEVELS + 1))[None, :, None]
    hand = np.where(np.arange(TOWERS) % 2 == 0, 2 / 3, 4 / 3)[:, None, None]
    makes = [lambda: z * .8, lambda: z * 1.25, lambda: other_draws("flat"), lambda: other_draws("far"),
             lambda: z * up, lambda: z * hand, lambda: z, lambda: z]
    for i, (nm, mk) in enumerate(zip(RULES, makes)):
        yield nm, mk(), HALF - 1 if i == 6 else HALF, i == 7


def fall(p, half=HALF, end=False, sides=(0, 1)):
    """最後の段までに崩れたか。1段置くごとに全部の境目を見る（end なら積み終わった形だけ）"""
    if end:
        q = p if sides == (0, 1) else np.repeat(p[:, :, list(sides)], 2, 2)
        return (room(q, None, half) < 0).any(1)
    return collapse(p, None, half, sides)[0] <= p.shape[1]


def remakes():
    """場の作り直し5通り（場の種 387301〜387305）"""
    for i in range(1, 6):
        yield i, draws(387300 + i, high=False)[0]


def spread(main, values):
    """作り直しの最小・最大と、主な値がその外に出るか"""
    lo, hi = f4(min(values)), f4(max(values))
    return {"min": lo, "max": hi, "main_outside": not lo <= f4(main) <= hi, "values": [f4(v) for v in values]}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def write_json(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def lean(z, n, s, part):
    """n 個を、倒れない限りの part（%）まで横へ出す形をねらって積む"""
    e = s * z[:, :n - 1]; e[:, :, 0] += part / 100 * HALF / np.arange(n - 1, 0, -1)
    return place_on_last(e)


def one_edge(left, s, k):
    """式：上に k 個のる境目が1か所だけのとき、外へ出る割合（%）。left＝残り（mm）、s＝1段のずれ（mm）"""
    swing = ((k + 1) * (2 * k + 1) / (6 * k)) ** .5
    return 50 * math.erfc(left / (s * swing) / 2 ** .5)


def main():
    out = {"field_check": check_field()}
    z, _ = draws(high=False)
    limit = {n: [HALF / k for k in range(n - 1, 0, -1)] for n in (5, 8)}
    out["limit_mm"] = {str(n): {"steps_from_bottom": [f4(v) for v in limit[n]], "total": f4(sum(limit[n]))} for n in limit}

    # 主な値：5個と8個
    cells = [(n, s, q) for n in (5, 8) for s in SPREADS for q in PARTS]; key = lambda n, s, q: f"{n}個 {s}mm {q}%"
    lv5, where95, res = {}, None, {}
    for n, s, q in cells:
        lv, wh = collapse(lean(z, n, s, q)); a = lv <= n; left = HALF * (1 - q / 100)
        res[key(n, s, q)] = {"blocks": n, "spread_mm": s, "aim_pct": q, "left_mm": f4(left), "left_over_spread": f4(left / s),
                             "fallen": int(a.sum()), "pct": band4(share_band(a)), "fallen_before_last_block": int((lv < n).sum())}
        if n == 5:
            lv5[s, q] = lv
            res[key(n, s, q)]["formula_one_edge_pct"] = [f4(one_edge(left, s, k)) for k in (4, 3, 2, 1)]
            res[key(n, s, q)]["formula_sum_pct"] = f4(sum(one_edge(left, s, k) for k in (4, 3, 2, 1)))
        if (n, s, q) == (5, 1.0, 95):
            where95 = [f4((wh[a] == i).mean() * 100) for i in range(1, 5)]
    # 1か所ずつの境目だけで見た割合（5個置いた形。ほかの境目が外へ出ても数える）
    p = lean(z, 5, 1.0, 95); edge = []
    for i in range(4):
        edge.append(f4((p[:, i + 1:, 0].mean(1) - p[:, i, 0] > HALF).mean() * 100))
    out["edge_only_1mm_95pct"] = {"counted_from_bottom": edge, "formula_from_bottom": res[key(5, 1.0, 95)]["formula_one_edge_pct"]}
    out["same_ratio_same_towers"] = {"0.5mm90%と1mm80%": bool((lv5[.5, 90] == lv5[1., 80]).all()), "0.5mm95%と1mm90%": bool((lv5[.5, 95] == lv5[1., 90]).all())}
    out["edges_1mm_95pct_from_bottom"] = where95

    # 作り直し5通り
    re = {key(*c): [] for c in cells}
    for _, y in remakes():
        for c in cells:
            re[key(*c)].append(float(fall(lean(y, *c)).mean() * 100))
    for k in re:
        res[k]["remake"] = spread(res[k]["pct"][0], re[k])
    out["remake_total_0.5mm_80pct"] = {"towers": 5 * TOWERS, "fallen": int(round(sum(re[key(5, .5, 80)]) / 100 * TOWERS))}
    out["cells"] = res

    # 決まりを1つ変える（5個）
    rules = {}
    for nm, y, h, end in rule_cases(z):
        rules[nm] = {key(5, s, q): f4(fall(lean(y, 5, s, q), h, end).mean() * 100) for s in SPREADS for q in PARTS}
    out["rules"] = rules

    # 残り÷ずれ を0.5きざみで動かす（5個・8個、1mm）
    grid = [i / 2 for i in range(0, 11)]; curve = []
    for r in grid:
        q = 100 * (1 - r / HALF); row = [f4(r)]
        for n in (5, 8):
            row.append(f4(fall(lean(z, n, 1.0, q)).mean() * 100))
        curve.append(row + [f4(one_edge(r, 1.0, 4)), f4(sum(one_edge(r, 1.0, k) for k in (4, 3, 2, 1)))])
    out["curve"] = [dict(zip(["left_over_spread", "five_pct", "eight_pct", "formula_bottom_edge_pct", "formula_sum_pct"], r)) for r in curve]
    write_json(RES / "a3881_main.json", out)
    write_csv(RES / "cells.csv", ["blocks", "spread_mm", "aim_pct", "left_mm", "left_over_spread", "fallen", "pct", "band_low", "band_high", "remake_min", "remake_max", "main_outside_remake"],
              [[v["blocks"], v["spread_mm"], v["aim_pct"], v["left_mm"], v["left_over_spread"], v["fallen"], *v["pct"], v["remake"]["min"], v["remake"]["max"], v["remake"]["main_outside"]] for v in res.values()])
    write_csv(RES / "rules.csv", ["rule"] + list(rules[RULES[0]]), [[k, *v.values()] for k, v in rules.items()])
    write_csv(DATA / "curve.csv", list(out["curve"][0]), curve)

    # 図1：ねらう形（横から見た絵、実物と同じ比）
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for ax, q in zip(axes, PARTS):
        x = np.concatenate([[0], np.cumsum([v * q / 100 for v in limit[5]])])
        for i, v in enumerate(x):
            ax.add_patch(plt.Rectangle((v - 20, i * 20), 40, 20, fc="white", ec=BROWN, lw=1.8))
        ax.axhline(0, color=GRAY, lw=1); ax.set_xlim(-28, 68); ax.set_ylim(-3, 112); ax.set_aspect("equal")
        ax.set_title(f"{q}%（残り {HALF * (1 - q / 100):g}mm）", fontsize=12); ax.set_xlabel("横の場所（mm）")
        ax.text(20, 104, f"5個の合計 {x[-1]:.1f}mm", ha="center", fontsize=9.5, color=INK)
    axes[0].set_ylabel("高さ（mm）"); fig.suptitle("ねらう形：倒れない限りの80%・90%・95%", y=1.03)
    save(fig, "a3881_aim.png", SRC + "。でたらめなずれを入れる前の形", y=-.05)

    # 図2：6つの割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); w = .36
    for j, s in enumerate(SPREADS):
        v = [res[key(5, s, q)] for q in PARTS]; xs = np.arange(3) + (j - .5) * w
        ax.bar(xs, [a["pct"][0] for a in v], w * .94, color=GREEN if j == 0 else "white", edgecolor=GREEN, lw=1.8, label=f"1段のずれ {s:g}mm")
        for x, a in zip(xs, v):
            t = "0本" if a["fallen"] == 0 else f"{a['pct'][0]:g}%"
            ax.text(x, a["pct"][0] + 1.2, f"{t}\n（{a['left_over_spread']:g}倍）", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{q}%まで出す\n（残り {HALF * (1 - q / 100):g}mm）" for q in PARTS]); ax.set_ylim(0, 56)
    ax.set_ylabel("5個を積むまでに崩れた割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("残りとずれの比が同じなら、崩れる割合も同じ")
    save(fig, "a3881_six_cells.png", SRC + "。100,000本ずつ。（　）は、残りの余裕が1段のずれの何倍か", y=-.04)

    # 図3：残り÷ずれ で並べる
    fig, ax = plt.subplots(figsize=(8, 4.4)); c = np.array(curve)
    ax.plot(c[:, 0], c[:, 1], "-o", color=GREEN, ms=5, label="5個（数えた値）")
    ax.plot(c[:, 0], c[:, 2], "-s", color=GREEN, mfc="white", ms=5, label="8個（数えた値）")
    ax.plot(c[:, 0], c[:, 3], ":", color=INK, lw=1.6, label="5個のいちばん下の境目だけ（式の値）")
    for r, dx, t in ((1, .45, "1mm・95%"), (2, .45, "1mm・90% と 0.5mm・95%"), (4, -.35, "1mm・80% と 0.5mm・90%")):
        y = c[c[:, 0] == r][0, 1]
        ax.annotate(t, (r, y), xytext=(r + dx, y + 24), fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY, lw=.9))
    ax.set_xlabel("残りの余裕が、1段のずれの何倍か"); ax.set_ylabel("崩れた割合（%）"); ax.set_ylim(0, 105); ax.set_xlim(-.1, 5.1)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("残りがずれの何倍かで並べる")
    save(fig, "a3881_left_over_spread.png", SRC + "。100,000本ずつ")


if __name__ == "__main__":
    main()
