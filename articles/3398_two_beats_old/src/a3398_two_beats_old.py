"""3398 1拍前ではなく2拍前のずれを見て直すと、差がいちばん小さくなる直す割合は何%に下がり、そのときの差は何%広いのか？（合奏のそろい）

答えは式で出し、同じ割合で流した場を数えて確かめる。相手の音だけを2拍前にする場も並べる。
場面の種は使わない（共通の場の種3393の乱数に、決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（記事3398、乱数の種 3393）"
SEEDS = [339301, 339302, 339303, 339304, 339305]
SHAPES = [("主（左右対称の山の形）", "hill"), ("均しい", "flat"), ("時々大きい", "tails"), ("前の拍と似る", "alike"), ("ほかの人と似る", "shared")]


def G(z, *a, **k):
    return gap(play(z, *a, **k))


def band(t):
    """平均（か倍）と幅の下・上を辞書にする"""
    return {"mean": t[0], "low": t[1], "high": t[2]}


def up(t):
    """倍と幅を、何%広いかに直す"""
    return {"mean": (t[0] - 1) * 100, "low": (t[1] - 1) * 100, "high": (t[2] - 1) * 100}


def flat(prefix, d):
    return {prefix + ("" if k == "mean" else "_" + k): v for k, v in d.items()}


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([round_half_up(r[k], 4) if isinstance(r[k], float) else r[k] for k in keys])


def write_main(out):
    with open(RES / "a3398_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def rule_back(share, back, people=PEOPLE, beats=4000):
    """全員の平均に合わせ、back 拍前のずれを見て直すときの差（式）。1回のぶれが後の拍に残る分の2乗を足し上げる"""
    h = np.zeros(beats); h[0] = 1.0
    for k in range(1, beats):
        h[k] = h[k - 1] - (share * h[k - back] if k >= back else 0.0)
    return float(SHAKE * np.sqrt((h ** 2).sum()) * normal_range(people))


def best(z, grid, *a, hand=None, **k):
    """1,000回で、grid の割合のうち差がいちばん小さいもの"""
    q = z[:, :, :1000]; H = None if hand is None else hand[:, :, :1000]
    r = {g: float(gap(play(q, *a, share=g, hand=H, **k)).mean()) for g in grid}
    return min(r, key=r.get)


def pair(z, g1, g2, to="all", own=False, hand=None):
    """1拍前を割合 g1、2拍前を割合 g2 で直したときの差と、その倍（4,000回）"""
    a, c = gap(play(z, to, g2, back=2, own_now=own, hand=hand)), gap(play(z, to, g1, hand=hand))
    return {"share1_pct": int(round(g1 * 100)), "share2_pct": int(round(g2 * 100)), "gap1": float(c.mean()), "gap2": float(a.mean()), **flat("ratio", band(ratio_band(a, c)))}


def off200(x):
    return x[200].mean(0) ** 2


def main():
    out = start(); z = make_noise(); pct = [g / 100 for g in range(1, 100)]
    one, two = {g: gap_by_rule(12, g) for g in pct + [1.0]}, {g: gap_by_rule(12, g, 2) for g in pct}
    m1, m2 = min(one, key=one.get), min(two, key=two.get); flat_zone = [g for g in pct if two[g] <= 1.05 * two[m2]]
    a, c = G(z, share=m2, back=2), G(z, share=m1)
    out["rule"] = {"best1_pct": int(round(m1 * 100)), "best2_pct": int(round(m2 * 100)), "gap1": one[m1], "gap2": two[m2], "wider_pct": (two[m2] / one[m1] - 1) * 100,
                   "within_1.05_pct": [int(round(flat_zone[0] * 100)), int(round(flat_zone[-1] * 100))],
                   "at40": [one[.4], two[.4], (two[.4] / one[.4] - 1) * 100]}
    out["main"] = {"gap2": band(mean_band(a)), "gap1": band(mean_band(c)), "ratio": band(ratio_band(a, c)), "wider_pct": up(ratio_band(a, c))}

    share = []
    for g in (.1, .2, .3, .4, .47, .6, .7, .8, .9, 1):
        p, q = G(z, share=g), G(z, share=g, back=2)
        share.append({"share_pct": int(round(g * 100)), "rule1": one[g], "count1": float(p.mean()), "rule2": two.get(g, "落ち着かない"), "count2": float(q.mean())})
    out["by_share"] = share
    w = width(play(z, share=1.0, back=2)).mean(1); out["share100_back2_by_beat"] = {k: float(w[k]) for k in (10, 50, 100, 200, 300)}
    fine = [g / 100 for g in (40, 42, 44, 45, 46, 47, 48, 50)]
    def smallest(v):
        r = {g: float(G(v, share=g, back=2).mean()) for g in fine}; return int(round(min(r, key=r.get) * 100)), r
    s, r = smallest(z); out["fine"] = {"best_pct": s, "gap": {int(round(g * 100)): v for g, v in r.items()}}

    # 3〜5拍前（式で1%きざみ、差は4,000回でも数える）
    beats = []
    for k in (1, 2, 3, 4, 5):
        e = {g: rule_back(g, k, beats=1500) for g in ([1.0] if k == 1 else [g / 100 for g in range(5, 61)])}; g = min(e, key=e.get); v = G(z, share=g, back=k)
        beats.append({"back": k, "best_pct": int(round(g * 100)), "rule": e[g], "rule_times": e[g] / one[m1], "count": float(v.mean()), **flat("count_times", band(ratio_band(v, c)))})
    out["by_back"] = beats
    out["rule_check"] = {"back2_47": [rule_back(.47, 2), two[.47]], "back1_40": [rule_back(.4, 1), one[.4]]}

    # 相手の音だけ2拍前（自分はいま）
    x, y = play(z), play(z, back=2, own_now=True)
    out["partner_only_all"] = {"largest_gap_difference": float(np.abs(width(x) - width(y)).max()),
                               "beat200_off_1": band(boot_band(lambda p: np.sqrt(p.mean()), off200(x))), "beat200_off_2": band(boot_band(lambda p: np.sqrt(p.mean()), off200(y)))}
    del x, y
    g5 = [g / 20 for g in range(2, 26)]; rules = []
    for to, name in (("all", "全員の平均"), ("front", "隣の1人へ順に"), ("ring", "両隣の2人")):
        b1 = 1.0 if to == "all" else best(z, g5, to)
        for own in (False, True):
            b2 = (1.0 if own else m2) if to == "all" else best(z, g5, to, back=2, own_now=own)
            rules.append({"rule": name, "seen": "相手だけ2拍前" if own else "自分も相手も2拍前", **pair(z, b1, b2, to, own)})
    out["by_rule"] = rules

    # その拍の音だけに付くぶれ、ぶれの形
    H = make_noise(part=1); hands = [{"hand_ms": 0, **pair(z, m1, m2)}]
    for h in (5, 10, 20):
        b1 = best(z, [g / 20 for g in range(1, 36)], hand=h * H); b2 = best(z, [g / 20 for g in range(1, 20)], back=2, hand=h * H)
        hands.append({"hand_ms": h, **pair(z, b1, b2, hand=h * H)})
    del H; out["by_hand"] = hands; shapes = []
    for n, s in SHAPES:
        q = z if s == "hill" else make_noise(shape=s)
        b1, b2 = (m1, m2) if s == "hill" else (best(q, [g / 20 for g in range(6, 36)]), best(q, [g / 50 for g in range(10, 36)], back=2))
        shapes.append({"shape": n, **pair(q, b1, b2)})
    out["by_shape"] = shapes
    out["remake"] = []
    for s in SEEDS:
        q = make_noise(s); out["remake"].append({"seed": s, **pair(q, m1, m2), "best_in_tried_pct": smallest(q)[0]})

    write_main(out)
    write_csv(RES / "by_share.csv", share); write_csv(RES / "by_back.csv", beats); write_csv(RES / "by_rule.csv", rules)
    write_csv(RES / "by_hand.csv", hands); write_csv(RES / "by_shape.csv", shapes); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "rule_by_share.csv", [{"share_pct": int(round(g * 100)), "one_beat": one[g], "two_beats": two.get(g, "")} for g in one])

    # 図1：割合ごとの差
    fig, ax = plt.subplots(figsize=(8, 4.8)); lo, hi = out["rule"]["within_1.05_pct"]; ax.axvspan(lo, hi, color=LIGHT, alpha=.35, lw=0, label="2拍前で、いちばん小さい差の1.05倍以内")
    ax.plot([g * 100 for g in one if g >= .05], [v for g, v in one.items() if g >= .05], color=GRAY, lw=1.5, label="式"); ax.plot([g * 100 for g in two if .05 <= g <= .92], [v for g, v in two.items() if .05 <= g <= .92], color=GRAY, lw=1.5)
    ax.plot([s["share_pct"] for s in share], [s["count1"] for s in share], "o", color=BLUE, label="1拍前のずれを見て直す（数えた値）")
    ax.plot([s["share_pct"] for s in share if s["share_pct"] < 100], [s["count2"] for s in share if s["share_pct"] < 100], "D", color=PURPLE, label="2拍前のずれを見て直す（数えた値）")
    ax.annotate(f"{out['rule']['best2_pct']}%で{round_half_up(two[m2], 4)}", (m2 * 100, two[m2]), (m2 * 100, 71), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.annotate(f"100%で{round_half_up(one[m1], 4)}", (100, one[m1]), (100, 17), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlim(0, 108); ax.set_ylim(0, 125); ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("直す割合（%）"); ax.set_ylabel("最初と最後の音の差の平均（ミリ秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.12, 1.0)); ax.set_title("2拍前のずれを見ると、差がいちばん小さい割合は下がる\n（12人・全員の平均に合わせる）", fontsize=12)
    save(fig, "a3398_by_share.png", SRC + "。2拍前の100%は落ち着かないため、描いていない")

    # 図2：だれの音が遅れるか
    fig, ax = plt.subplots(figsize=(8, 4.6)); col = {"全員の平均": BLUE, "隣の1人へ順に": ORANGE, "両隣の2人": GREEN}
    for i, name in enumerate(col):
        b, o = [v for v in rules if v["rule"] == name]; c1 = col[name]; c2 = PURPLE if i == 0 else c1
        for dx, y, sh, kw in ((-.25, b["gap1"], b["share1_pct"], dict(marker="o", color=c1)), (0, o["gap2"], o["share2_pct"], dict(marker="o", mfc="white", mec=c1, mew=1.8)), (.25, b["gap2"], b["share2_pct"], dict(marker="D", color=c2))):
            ax.plot(i + dx, y, ls="", ms=10, **kw); ax.text(i + dx, y + 5, f"{round_half_up(y, 4)}\n（{sh}%）", ha="center", va="bottom", fontsize=8.5)
    for lab, kw in (("1拍前のずれを見る", dict(marker="o", color=INK)), ("相手の音だけ2拍前（自分はいま）", dict(marker="o", mfc="white", mec=INK, mew=1.8)), ("自分も相手も2拍前", dict(marker="D", color=INK))):
        ax.plot([], [], ls="", ms=8, label=lab, **kw)
    ax.set_xticks(range(3)); ax.set_xticklabels(["全員の平均に合わせる", "隣の1人へ順に合わせる", "両隣の2人に合わせる"]); ax.set_xlim(-.6, 2.6); ax.set_ylim(0, 135)
    ax.set_ylabel("いちばん小さい差（ミリ秒）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("相手の音だけが2拍前なら、いちばん小さい差は広がらない\n（かっこは、差がいちばん小さい直す割合）", fontsize=12)
    save(fig, "a3398_whose_sound_is_late.png", SRC)

    # 図3：何拍前か
    fig, ax = plt.subplots(figsize=(7.6, 4.4)); ax.plot([b["back"] for b in beats], [b["rule"] for b in beats], color=GRAY, label="式")
    for b in beats:
        ax.plot(b["back"], b["count"], "o" if b["back"] == 1 else "D", color=BLUE if b["back"] == 1 else PURPLE, ms=8, label={1: "1拍前（数えた値）", 2: "2拍前から（数えた値）"}.get(b["back"]))
        ax.text(b["back"] + .08, b["rule"] - 8, f"{b['best_pct']}%で{round_half_up(b['rule'], 4)}", ha="left", fontsize=9)
    ax.set_xlim(.5, 6); ax.set_ylim(0, 100); ax.set_xticks(range(1, 6)); ax.set_xlabel("何拍前のずれを見て直すか"); ax.set_ylabel("いちばん小さい差（ミリ秒）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("前のずれを見るほど、割合は下がり、差は広がる\n（12人・全員の平均に合わせる。数字は式の値）", fontsize=12)
    save(fig, "a3398_by_back.png", SRC)


if __name__ == "__main__":
    main()
