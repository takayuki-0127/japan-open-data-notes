"""3884 塔を正面からだけ見て崩れを見込むと、20段までに崩れた塔の何%を見落とし、奥行きのずれが横の8割だと、見落としは何%に減るのか？（積み木の塔のずれ）

共通の場（種3873）の100,000本。奥行き（縦）のずれだけを何割かに縮め、正面から見た横の向きだけで崩れの決まりを当てる。
見落とし＝正面からは20段まで崩れないと出たのに、両方の向きで見ると崩れた塔。分母は崩れた塔。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3873）。1辺4cm・20段まで。揺れ・すべりは入れていない"
DEPTHS, SPREADS = (1, .9, .8, .6), (3, 4)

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


def one_sided(p, half=HALF, end=False):
    """正面だけ・横からだけで見て、崩れたか。両方の向きで見た崩れは、どちらかで崩れた塔（重なりが四角なので）"""
    return fall(p, half, end, (0,)), fall(p, half, end, (1,))


def formula(a, b):
    """横だけの割合 a、奥行きだけの割合 b から出す見落とし（%）"""
    return 100 * (1 - a) * b / (a + b - a * b)


def look(front, depth):
    both = front | depth; a, b = float(front.mean()), float(depth.mean())
    return {"fallen": int(both.sum()), "fallen_pct": f4(both.mean() * 100), "missed": int((depth & ~front).sum()), "miss_from_front": band4(share_band(~front[both])), "miss_from_side": band4(share_band(~depth[both])),
            "front_only_pct": f4(a * 100), "depth_only_pct": f4(b * 100), "both_ways_out_pct": f4((front & depth).mean() * 100), "formula_miss_from_front": f4(formula(a, b)),
            "formula_miss_from_front_same_a": f4(formula(a, a)), "fell_among_front_says_stand_pct": band4(share_band(depth[~front]))}


def scene(z, s, half=HALF, end=False, depths=DEPTHS):
    p = place_on_last(s * z); front = fall(p, half, end, (0,)); r = {}
    for k in depths:
        r[k] = look(front, fall(p * np.array([1, k]), half, end, (1,)))
    return r


def main():
    out = {"field_check": check_field()}
    z, _ = draws(high=False); key = lambda s, k: f"{s}mm 奥行き{k}"
    res = {}
    for s in SPREADS + (2.5,):
        for k, v in scene(z, s).items(): res[key(s, k)] = {"spread_mm": s, "depth_ratio": k, **v}
    # 両方の向きをまとめて見た崩れと、向きごとの「どちらか」が同じか
    p = place_on_last(3 * z); f, d = one_sided(p); out["both_sides_equal_either"] = bool((fall(p) == (f | d)).all())
    # 作り直し5通り
    re = {key(s, k): {"front": [], "side": []} for s in SPREADS for k in DEPTHS}
    for _, y in remakes():
        for s in SPREADS:
            for k, v in scene(y, s).items():
                re[key(s, k)]["front"].append(v["miss_from_front"][0]); re[key(s, k)]["side"].append(v["miss_from_side"][0])
    for k, v in re.items():
        res[k]["remake_front"] = spread(res[k]["miss_from_front"][0], v["front"]); res[k]["remake_side"] = spread(res[k]["miss_from_side"][0], v["side"])
    out["cells"] = res
    # 決まりを1つ変える
    rules = {}
    for nm, y, h, end in rule_cases(z):
        rules[nm] = {key(s, k): v["miss_from_front"][0] for s in SPREADS for k, v in scene(y, s, h, end, (1, .8)).items()}
    out["rules"] = rules
    write_json(RES / "a3884_main.json", out)
    write_csv(RES / "cells.csv", ["spread_mm", "depth_ratio", "fallen", "missed_from_front", "miss_from_front_pct", "band_low", "band_high", "formula_pct", "miss_from_side_pct", "side_band_low", "side_band_high", "front_only_pct", "depth_only_pct"],
              [[v["spread_mm"], v["depth_ratio"], v["fallen"], v["missed"], *v["miss_from_front"], v["formula_miss_from_front"], *v["miss_from_side"], v["front_only_pct"], v["depth_only_pct"]] for v in res.values()])
    write_csv(RES / "rules.csv", ["rule"] + list(rules[RULES[0]]), [[k, *v.values()] for k, v in rules.items()])
    write_csv(DATA / "miss_by_depth.csv", ["depth_ratio"] + [f"miss_{s}mm_pct" for s in SPREADS], [[k] + [res[key(s, k)]["miss_from_front"][0] for s in SPREADS] for k in DEPTHS])

    # 図1：正面からは崩れないと出た塔（出た順で1つ目）を、崩れた段まで描く
    t = int(np.flatnonzero(d & ~f)[0]); n, wh = (int(v[0]) for v in collapse(p[t:t + 1]))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.4), sharey=True)
    for s, (ax, nm) in enumerate(zip(axes, ("正面から見た横の向き", "横から見た奥行きの向き"))):
        for i in range(n):
            ax.add_patch(plt.Rectangle((p[t, i, s] - 20, i * 20), 40, 20, fc="white", ec=BROWN, lw=1.4))
        ax.axhline(0, color=GRAY, lw=1); ax.set_aspect("equal"); ax.set_ylim(-5, n * 20 + 12); m = p[t, :n, s]; ax.set_xlim(-65, 65)
        c = m[wh:].mean(); lo, hi = m[wh - 1:wh + 1].max() - 20, m[wh - 1:wh + 1].min() + 20
        ax.plot([lo, hi], [wh * 20] * 2, color=PURPLE, lw=5, solid_capstyle="butt", label="重なり"); ax.plot([c], [wh * 20], "v", color=INK, ms=9, label="上の重さの真ん中")
        ax.set_title(nm, fontsize=11.5); ax.set_xlabel("場所（mm）")
    axes[0].set_ylabel("高さ（mm）"); axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(-.1, -.13), ncol=2, fontsize=9)
    fig.suptitle(f"正面からは立って見え、{n}段目を置いて奥行きの向きに崩れた塔", y=.99)
    save(fig, "a3884_missed_tower.png", SRC + f"。見落とされた塔のうち、出た順で1つ目。下から{wh}か所目の境目に印", y=-.05)

    # 図2：奥行きのずれと見落とし
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); w = .36
    for j, (s, c) in enumerate(((3, BLUE), (4, ORANGE))):
        v = [res[key(s, k)] for k in DEPTHS]; xs = np.arange(4) + (j - .5) * w; y = [a["miss_from_front"] for a in v]
        ax.bar(xs, [a[0] for a in y], w * .93, color=c, label=f"1段のずれ {s}mm"); ax.errorbar(xs, [a[0] for a in y], yerr=[[a[0] - a[1] for a in y], [a[2] - a[0] for a in y]], fmt="none", ecolor=INK, lw=1)
        for i, (x, a) in enumerate(zip(xs, y)): ax.text(x, a[2] + 1, f"{a[0]:.1f}", ha="center", fontsize=9.5)
        for x, a in zip(xs, v): ax.plot([x - w * .46, x + w * .46], [a["formula_miss_from_front"]] * 2, ":", color=INK, lw=2, label="式の値" if j == 1 and x == xs[0] else None)
    ax.set_xticks(range(4)); ax.set_xticklabels(["横と同じ", "横の9割", "横の8割", "横の6割"]); ax.set_xlabel("奥行きのずれの大きさ"); ax.set_ylim(0, 60)
    ax.set_ylabel("崩れた塔のうち、正面から見落とした割合（%）", fontsize=10); ax.legend(frameon=False, loc="upper right"); ax.set_title("奥行きのずれが小さいほど、正面からの見落としは減る")
    save(fig, "a3884_miss_by_depth.png", SRC)

    # 図3：正面からと、横から
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); lab = [(s, k) for s in SPREADS for k in (1, .8)]
    for j, (m, t) in enumerate((("miss_from_front", "正面からだけ見る"), ("miss_from_side", "横からだけ見る"))):
        y = [res[key(*a)][m] for a in lab]; xs = np.arange(4) + (j - .5) * w
        ax.bar(xs, [a[0] for a in y], w * .93, color=PURPLE if j == 0 else "white", edgecolor=PURPLE, lw=1.8, label=t); ax.errorbar(xs, [a[0] for a in y], yerr=[[a[0] - a[1] for a in y], [a[2] - a[0] for a in y]], fmt="none", ecolor=INK, lw=1)
        for x, a in zip(xs, y): ax.text(x, a[2] + 1.2, f"{a[0]:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"ずれ{s}mm\n奥行きは{'横と同じ' if k == 1 else '横の8割'}" for s, k in lab]); ax.set_ylim(0, 112); ax.set_ylabel("崩れた塔のうち、見落とした割合（%）")
    ax.legend(frameon=False, loc="upper left", ncol=2); ax.set_title("ずれの小さい向きから見ると、見落としは大きく増える")
    save(fig, "a3884_which_side.png", SRC)


if __name__ == "__main__":
    main()
