"""3882 20段の塔で、2段目・6段目・14段目・18段目の1段だけを12mmずらすと、崩れる割合は何%ずつで、次の段で元の列に戻すと増えるのか、減るのか？（積み木の塔のずれ）

共通の場（種3873）の100,000本に、1段だけ横の片側へ12mm足す。でたらめなずれ3mmも入る。
そのまま＝次の段は、ずれた積み木に合わせる。戻す＝次の段で同じ長さだけ戻す。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3873）。1辺4cm・1段のずれ3mm・20段。揺れ・すべりは入れていない"
AT, SIZES, ASKED = (2, 4, 6, 10, 14, 18), (8, 12, 16), (2, 6, 14, 18)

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


def depth_fall(z, half=HALF, end=False):
    """縦の向きだけで崩れたか。12mm などは横だけに足すので、縦の向きは1度見ればよい"""
    return fall(place_on_last(SPREAD * z), half, end, (1,))


def pair(z, at, big, half=HALF, end=False, where=False, depth=None):
    """at 段目を big mm ずらした塔が崩れたか。（そのまま、次で戻す）。
    where なら両方の向きをまとめて見て、崩れた境目も返す。そうでなければ、横で崩れたか、縦（depth）で崩れたか"""
    r = []
    for back in (False, True):
        e = SPREAD * z; e[:, at - 2, 0] += big
        if back:
            e[:, at - 1, 0] -= big
        p = place_on_last(e)
        if where:
            lv, wh = collapse(p, None, half); r += [lv <= LEVELS, wh]
        else:
            r.append(fall(p, half, end, (0,)) | depth)
    return r


def main():
    out = {"field_check": check_field()}
    z, _ = draws(high=False)
    out["no_big_shift_pct"] = band4(share_band(fall(place_on_last(SPREAD * z))))
    key = lambda at, big: f"{at}段目 {big}mm"
    res, sums = {}, {}
    for big in SIZES:
        for at in AT:
            a, wa, b, wb = pair(z, at, big, where=True); d = gap_band(b, a)
            res[key(at, big)] = {"level": at, "shift_mm": big, "keep": band4(share_band(a)), "back": band4(share_band(b)), "back_minus_keep": band4(d),
                                 "gap_band_has_zero": bool(d[1] <= 0 <= d[2]),
                                 "keep_fell_at_edge_below_pct": f4((wa[a] == at - 1).mean() * 100), "keep_fell_at_edge_above_pct": f4((wa[a] == at).mean() * 100),
                                 "back_fell_at_edge_below_pct": f4((wb[b] == at - 1).mean() * 100), "back_fell_at_edge_above_pct": f4((wb[b] == at).mean() * 100)}
            sums[key(at, big)] = (b.astype(np.int8) - a, )
    a, b = pair(z, 6, 12, depth=depth_fall(z))
    out["one_side_at_a_time_same"] = bool(f4(a.mean() * 100) == res[key(6, 12)]["keep"][0] and f4(b.mean() * 100) == res[key(6, 12)]["back"][0])
    # 作り直し5通り
    re = {k: {"keep": [], "back": [], "gap": []} for k in res}
    for _, y in remakes():
        dep = depth_fall(y)
        for big in SIZES:
            for at in AT:
                a, b = pair(y, at, big, depth=dep); k = key(at, big); d = b.astype(np.int8) - a
                re[k]["keep"].append(float(a.mean() * 100)); re[k]["back"].append(float(b.mean() * 100)); re[k]["gap"].append(float(d.mean() * 100))
                sums[k] += (d,)
    for k in res:
        res[k]["remake"] = {"keep": spread(res[k]["keep"][0], re[k]["keep"]), "back": spread(res[k]["back"][0], re[k]["back"]), "back_minus_keep": spread(res[k]["back_minus_keep"][0], re[k]["gap"])}
        d = np.concatenate(sums[k]).astype(float); e = 1.96 * d.std() / len(d) ** .5
        res[k]["six_fields_together"] = {"towers": len(d), "back_minus_keep": band4((d.mean() * 100, (d.mean() - e) * 100, (d.mean() + e) * 100))}
    del sums
    out["cells"] = res

    # 決まりを1つ変える（12mm）
    rules = {}
    for nm, y, h, end in rule_cases(z):
        r = rules[nm] = {}; dep = depth_fall(y, h, end)
        for at in AT:
            a, b = pair(y, at, 12, h, end, depth=dep); g = gap_band(b, a)
            r[f"{at}段目"] = {"keep": f4(a.mean() * 100), "back": f4(b.mean() * 100), "back_minus_keep": band4(g)}
    out["rules"] = rules
    write_json(RES / "a3882_main.json", out)
    write_csv(RES / "cells.csv", ["shift_mm", "level", "keep_pct", "keep_band_low", "keep_band_high", "back_pct", "back_band_low", "back_band_high", "gap_points", "gap_band_low", "gap_band_high",
                                  "keep_remake_min", "keep_remake_max", "back_remake_min", "back_remake_max", "gap_remake_min", "gap_remake_max", "gap_six_fields", "gap_six_fields_low", "gap_six_fields_high"],
              [[v["shift_mm"], v["level"], *v["keep"], *v["back"], *v["back_minus_keep"], *[v["remake"][m][x] for m in ("keep", "back", "back_minus_keep") for x in ("min", "max")], *v["six_fields_together"]["back_minus_keep"]] for v in res.values()])
    write_csv(RES / "rules_12mm.csv", ["rule", "level", "keep_pct", "back_pct", "gap_points", "gap_band_low", "gap_band_high"],
              [[nm, k, v["keep"], v["back"], *v["back_minus_keep"]] for nm, r in rules.items() for k, v in r.items()])
    write_csv(DATA / "gap_by_level.csv", ["level"] + [f"gap_{b}mm" for b in SIZES], [[at] + [res[key(at, b)]["back_minus_keep"][0] for b in SIZES] for at in AT])

    # 図1：そのままと戻すの絵（6段目を12mm。でたらめなずれを入れる前の形）
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.9), sharey=True)
    for ax, back, t, c in ((axes[0], False, "そのまま", BLUE), (axes[1], True, "次で戻す", PURPLE)):
        for i in range(10):
            x = 12 if (i == 5 or (i > 5 and not back)) else 0
            ax.add_patch(plt.Rectangle((x - 20, i * 20), 40, 20, fc="white", ec=BROWN, lw=1.6))
        for i in ([5, 6] if back else [5]):
            ax.plot([-8, 20], [i * 20] * 2, color=c, lw=5, solid_capstyle="butt")
        ax.set_xlim(-34, 72); ax.set_ylim(-4, 212); ax.set_aspect("equal"); ax.set_title(t, color=c); ax.set_xlabel("横の場所（mm）"); ax.axhline(0, color=GRAY, lw=1)
        ax.text(36, 110, "6段目", ha="left", va="center", fontsize=9.5)
    axes[0].set_ylabel("高さ（mm、下から10段まで）")
    fig.suptitle("6段目を12mmずらす：太い線が、狭くなった重なり", y=.99)
    save(fig, "a3882_two_shapes.png", SRC + "。でたらめなずれを入れる前の形", y=0)

    # 図2：12mmの、段ごとの割合
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); w = .38
    for j, (m, c, t) in enumerate((("keep", BLUE, "そのまま"), ("back", PURPLE, "次で戻す"))):
        v = [res[key(at, 12)][m] for at in AT]; xs = np.arange(len(AT)) + (j - .5) * w
        ax.bar(xs, [a[0] for a in v], w * .94, color=c, label=t); ax.errorbar(xs, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt="none", ecolor=INK, lw=1)
        for x, a in zip(xs, v):
            ax.text(x, a[0] + .7, f"{a[0]:.1f}", ha="center", fontsize=9)
    ax.axhline(out["no_big_shift_pct"][0], color=GRAY, lw=1.2, ls="--", label=f"大きなずれのない塔（{out['no_big_shift_pct'][0]:g}%）")
    ax.set_xticks(range(len(AT))); ax.set_xticklabels([f"{a}段目" for a in AT]); ax.set_ylim(0, 31); ax.set_ylabel("20段までに崩れた割合（%）")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("1段だけを12mmずらした塔")
    save(fig, "a3882_by_level_12mm.png", SRC)

    # 図3：ずらす幅ごとの差
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, b in zip(axes, SIZES):
        for i, at in enumerate(AT):
            v = res[key(at, b)]; g = v["back_minus_keep"]
            ax.bar(i, g[0], .62, color=PURPLE); ax.errorbar(i, g[0], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="none", ecolor=INK, lw=1.1)
            ax.plot([i] * 5, v["remake"]["back_minus_keep"]["values"], "o", color=GRAY, ms=3.5, alpha=.9, label="作り直し5通り" if i == 0 and b == 8 else None)
        ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(len(AT))); ax.set_xticklabels([f"{a}" for a in AT]); ax.set_xlabel("ずらす段（下から何段目か）"); ax.set_title(f"{b}mmずらす", fontsize=12)
    axes[0].set_ylabel("戻す − そのまま（ポイント）"); axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("0より下なら、戻すほうが崩れる塔が少ない", y=1.0)
    save(fig, "a3882_gap_by_size.png", SRC)


if __name__ == "__main__":
    main()
