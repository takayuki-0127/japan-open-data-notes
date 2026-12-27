"""3883 立っている20段の塔を2つ見て、倒れるまでの余裕が少ない方を当てるとき、いちばん上の積み木のずれで選ぶのと、となりどうしのいちばん大きいずれで選ぶのとでは、何%ずつ当たるのか？（積み木の塔のずれ）

共通の場（種3873）で20段まで立っている塔を、出た順に2本ずつ組にする。余裕は、積み終わった形の19か所の境目でいちばん小さいもの。
ずれは横と縦の大きい方。大きい方の塔を「余裕が少ない」と答える。
手つきの違う塔を混ぜた場、段とずれを変えた場でも数える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3873）。1辺4cm・20段で立っている塔。揺れ・すべりは入れていない"
TOP, NEXT, WIDE, BASE, LINE = "いちばん上のずれ", "となりの最大", "塔全体の広がり", "いちばん下からの最大", "いちばん上（まっすぐの長さ）"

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


def pairs(p, half=HALF, end=False, hand=None):
    """立っている塔を出た順に2本ずつ組にする。返り値：余裕［組×2］、見方ごとの当たり、手つきの違う組か"""
    ok = np.flatnonzero(~fall(p, half, end)); ok = ok[:len(ok) // 2 * 2]; q = p[ok]
    r = room(q, half=half).min(1).reshape(-1, 2); d = np.abs(np.diff(q, axis=1)).max((1, 2))
    see = {TOP: np.abs(q[:, -1]).max(1), NEXT: d, WIDE: (q.max(1) - q.min(1)).max(1), BASE: np.abs(q).max((1, 2)), LINE: np.hypot(*q[:, -1].T)}
    less = r[:, 0] < r[:, 1]; v = {k: s.reshape(-1, 2) for k, s in see.items()}
    hit = {k: less == (s[:, 0] > s[:, 1]) for k, s in v.items()}
    mixed = None if hand is None else hand[ok].reshape(-1, 2)[:, 0] != hand[ok].reshape(-1, 2)[:, 1]
    return r, hit, mixed, ok, v


def summary(hit, take=None):
    h = hit if take is None else {k: v[take] for k, v in hit.items()}
    return {"pairs": int(len(h[TOP])), **{k: band4(share_band(v)) for k, v in h.items()}, "top_minus_next": band4(gap_band(h[TOP], h[NEXT]))}


def main():
    out = {"field_check": check_field()}
    z, zh = draws(); p = place_on_last(SPREAD * z)
    r, hit, _, ok, see = pairs(p)
    out["main"] = summary(hit)
    out["room_10_50_90_mm"] = [f4(q_inv(r.ravel(), v)) for v in (.1, .5, .9)]
    gap = np.abs(r[:, 0] - r[:, 1])
    out["room_gap_median_mm"] = f4(q_inv(gap, .5))
    out["by_room_gap"] = {"1mm未満": summary(hit, gap < 1), "1mm以上": summary(hit, gap >= 1), "3mm以上": summary(hit, gap >= 3), "5mm以上": summary(hit, gap >= 5)}
    a, b = hit[TOP], hit[NEXT]
    out["both_ways"] = {"どちらも当たる": f4((a & b).mean() * 100), "いちばん上だけ当たる": f4((a & ~b).mean() * 100), "となりの最大だけ当たる": f4((~a & b).mean() * 100), "どちらも外れる": f4((~a & ~b).mean() * 100)}

    # 手つきの違う塔をでたらめに混ぜる
    hands = {"2mmと4mm": (2 / 3, 4 / 3), "2.5mmと3.5mm": (2.5 / 3, 3.5 / 3)}
    def mix(y, rng, two):
        h = np.where(rng.random(TOWERS) < .5, two[0], two[1]); _, g, m, _, _ = pairs(place_on_last(SPREAD * (y * h[:, None, None])), hand=h); return g, m
    out["mix"] = {}
    for nm, two in hands.items():
        g, m = mix(z, np.random.default_rng([3883, 1]), two)
        out["mix"][nm] = {**summary(g), "pairs_with_two_hands_pct": f4(m.mean() * 100), "same_hand_pairs": summary(g, ~m), "two_hand_pairs": summary(g, m)}
    h = np.where(np.arange(TOWERS) % 2 == 0, 2 / 3, 4 / 3); _, g, m, _, _ = pairs(place_on_last(SPREAD * (z * h[:, None, None])), hand=h)
    out["mix_by_turns"] = {**summary(g), "pairs_with_two_hands_pct": f4(m.mean() * 100)}

    # 作り直し5通り（場と、混ぜ方）
    re, rm = {k: [] for k in (TOP, NEXT, WIDE, BASE, LINE, "gap")}, {nm: {"top": [], "next": [], "gap": []} for nm in hands}
    for i, y in remakes():
        g = pairs(place_on_last(SPREAD * y))[1]
        for k in g: re[k].append(float(g[k].mean() * 100))
        re["gap"].append(gap_band(g[TOP], g[NEXT])[0])
        for nm, two in hands.items():
            g, _ = mix(y, np.random.default_rng([388300 + i, 1]), two)
            rm[nm]["top"].append(float(g[TOP].mean() * 100)); rm[nm]["next"].append(float(g[NEXT].mean() * 100)); rm[nm]["gap"].append(gap_band(g[TOP], g[NEXT])[0])
    out["remake"] = {k: spread(out["main"]["top_minus_next" if k == "gap" else k][0], v) for k, v in re.items()}
    out["remake_mix"] = {nm: {"top": spread(out["mix"][nm][TOP][0], v["top"]), "next": spread(out["mix"][nm][NEXT][0], v["next"]), "gap": spread(out["mix"][nm]["top_minus_next"][0], v["gap"])} for nm, v in rm.items()}

    # 決まりを1つ変える、段とずれを変える
    out["rules"] = {}
    for nm, y, hf, end in rule_cases(z):
        out["rules"][nm] = summary(pairs(place_on_last(SPREAD * y), hf, end)[1])
    out["levels"] = {}
    for n, s in ((20, 2), (20, 4), (10, 4), (30, 2.5)):
        out["levels"][f"{n}段・{s}mm"] = summary(pairs(place_on_last(s * (z if n <= 20 else zh)[:, :n - 1]))[1])
    write_json(RES / "a3883_main.json", out)
    ks = [TOP, NEXT, WIDE, BASE, LINE]; rows = [["共通の場（3mm・20段）", out["main"]]] + [[f"{nm}をでたらめに混ぜる", v] for nm, v in out["mix"].items()] + [["2mmと4mmを交互に並べる", out["mix_by_turns"]]]
    rows += [[k, v] for k, v in out["levels"].items()] + [[k, v] for k, v in out["rules"].items()] + [[f"余裕の差が{k}の組だけ", v] for k, v in out["by_room_gap"].items()]
    write_csv(RES / "ways_to_look.csv", ["field", "pairs"] + ks + ["top_minus_next", "gap_band_low", "gap_band_high"], [[nm, v["pairs"], *[v[k][0] for k in ks], *v["top_minus_next"]] for nm, v in rows])
    n = 2000
    write_csv(DATA / "first_2000_towers.csv", ["tower", "room_mm", "top_shift_mm", "largest_next_shift_mm"], [[int(ok[i]) + 1, f4(r.ravel()[i]), f4(see[TOP].ravel()[i]), f4(see[NEXT].ravel()[i])] for i in range(n)])

    # 図1：1組目の塔（横の向き、ずれを3倍に大きく描く）
    k = int(np.flatnonzero(hit[TOP] & ~hit[NEXT])[0]); out_pair = [int(v) for v in ok[2 * k:2 * k + 2]]
    fig, axes = plt.subplots(1, 4, figsize=(11, 5.2), sharey=True)
    for j, t in enumerate(out_pair):
        for s, side in enumerate(("横", "縦")):
            ax = axes[2 * j + s]
            for i in range(LEVELS):
                ax.add_patch(plt.Rectangle((3 * p[t, i, s] - 20, i * 20), 40, 20, fc="white", ec=BROWN, lw=1.2))
            ax.set_xlim(-88, 88); ax.set_ylim(-5, 408); ax.set_aspect("equal"); ax.axhline(0, color=GRAY, lw=1); ax.set_xticks([])
            ax.set_xlabel(f"{side}の向き")
            if s == 0:
                ax.set_title(f"塔{'AB'[j]}：余裕 {r[k, j]:.1f}mm\nいちばん上のずれ {see[TOP][k, j]:.1f}mm\nとなりの最大 {see[NEXT][k, j]:.1f}mm", fontsize=10.5, loc="left")
    axes[0].set_ylabel("高さ（mm）"); fig.suptitle("いちばん上で選ぶと当たり、となりの最大で選ぶと外れる組の1つ目", y=1.06)
    save(fig, "a3883_one_pair.png", SRC + "。横のずれだけ3倍に大きく描いた。この型の組のうち、出た順で1つ目", y=.03)

    # 図2：場ごとの当たる割合
    fig, ax = plt.subplots(figsize=(9, 4.7)); w = .36
    lab = [("同じ手つき\n（3mmどうし）", out["main"]), ("2.5mmと3.5mmを\nでたらめに混ぜる", out["mix"]["2.5mmと3.5mm"]), ("2mmと4mmを\nでたらめに混ぜる", out["mix"]["2mmと4mm"]), ("2mmと4mmを\n交互に並べる", out["mix_by_turns"])]
    for j, (m, t) in enumerate(((TOP, "いちばん上のずれで選ぶ"), (NEXT, "となりの最大で選ぶ"))):
        v = [d[m] for _, d in lab]; xs = np.arange(4) + (j - .5) * w
        ax.bar(xs, [a[0] for a in v], w * .93, color=BLUE if j == 0 else "white", edgecolor=BLUE, lw=1.8, label=t)
        ax.errorbar(xs, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt="none", ecolor=INK, lw=1)
        for x, a in zip(xs, v): ax.text(x, a[0] + 1.5, f"{a[0]:.1f}", ha="center", fontsize=9.5)
    ax.axhline(50, color=GRAY, ls="--", lw=1.2, label="でたらめに答える（50%）"); ax.set_xticks(range(4)); ax.set_xticklabels([t for t, _ in lab], fontsize=10); ax.set_ylim(0, 118)
    ax.set_ylabel("余裕の少ない方を当てた割合（%）"); ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9); ax.set_title("どちらの見方がよく当たるかは、比べる塔の手つきで替わる")
    save(fig, "a3883_mixed_hands.png", SRC)

    # 図3：見た目のずれと余裕（立っている塔の先頭2,000本）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, m, t in ((axes[0], TOP, "いちばん上のずれ（mm）"), (axes[1], NEXT, "となりどうしのいちばん大きいずれ（mm）")):
        ax.plot(see[m].ravel()[:n], r.ravel()[:n], "o", ms=3, color=LIGHT, alpha=.8); ax.set_xlabel(t); ax.set_xlim(0); ax.set_ylim(0)
        ax.set_title(f"当たる割合 {out['main'][m][0]:.1f}%", fontsize=12)
    axes[0].set_ylabel("塔の余裕（mm）"); fig.suptitle("立っている塔の先頭2,000本：見た目のずれと、余裕", y=1.0)
    save(fig, "a3883_look_and_room.png", SRC)


if __name__ == "__main__":
    main()
