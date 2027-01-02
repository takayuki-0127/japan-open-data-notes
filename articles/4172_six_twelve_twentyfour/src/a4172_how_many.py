"""記事4172：1回ずつ増やして並べる振り子を6個・12個・24個にすると、60秒に9割以上そろう列は何%になるか"""
import csv, json
import numpy as np
from common import *
from near_formula import near_over_pct


def r4(x):
    return round_half_up(x, 4)


def over(v, line=LINE):
    """そろい具合が線以上の列の割合（%）"""
    return 100 * float((np.asarray(v) >= line).mean())


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(path, o):
    path.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def formula(s):
    """進み具合のぶれ s（周、振り子ごと）から、ちょうどの時刻のそろい具合（二乗平均の平方根）"""
    w = np.exp(-(2 * np.pi * np.asarray(s)) ** 2 / 2); n = len(w)
    return float(np.sqrt((n + w.sum() ** 2 - (w ** 2).sum()) / n ** 2))


def f(x, nd):
    """図の数字（四捨五入、けたをそろえる）"""
    return f"{round_half_up(x, nd):.{nd}f}"


BASE = lengths_for()
SEED = 4172
N = 20000
SETS = [("6", np.arange(51, 57)), ("12", COUNTS), ("24", np.arange(51, 75)), ("6_every_other_51_61", np.arange(51, 62, 2)), ("12_every_other_51_73", np.arange(51, 74, 2)), ("6_short_57_62", np.arange(57, 63)), ("3", np.arange(51, 54))]


def line_up(z, e, c, **k):
    return best_sync(period(lengths_for(c) + e * z), **k)[0]


def row(name, c, e, v):
    return {"set": name, "pendulums": len(c), "first_count": int(c[0]), "last_count": int(c[-1]), "blur_mm": r4(e * 1000), "columns": len(v), "mean": r4(v.mean()), "formula": r4(formula(c * e / (2 * lengths_for(c)))),
            "over_09_pct": r4(over(v)), "half_width": r4(100 * half_range(over(v) / 100, len(v))), "over_08_pct": r4(over(v, .8)), "over_095_pct": r4(over(v, .95))}


main, remakes, look, keep = [], [], [], {}
for r in range(6):
    g = scene_rng(SEED, r); o = {}
    for name, c in SETS:
        z = g.standard_normal((10000 if len(c) == 24 else N, len(c)))
        for e in ((.0005, .001, .002) if r == 0 else (.001,)):
            v = line_up(z, e, c); o[name] = r4(over(v))
            if r == 0:
                main.append(row(name, c, e, v)); keep[name, e] = v
        if r == 0:
            look.append({"set": name, "every_0.02s": r4(over(line_up(z[:4000], .001, c))), "every_0.01s": r4(over(line_up(z[:4000], .001, c, step=.01))), "window_3s": r4(over(line_up(z, .001, c, half=3.)))})
    if r:
        remakes.append({"seed": f"{SEED * 100 + r}-1", **o})
pick = {(r["set"], r["blur_mm"]): r for r in main}


def big(c, e, seed, reps=10):
    g = np.random.default_rng(seed); return np.concatenate([line_up(g.standard_normal((N, len(c))), e, c) for _ in range(reps)])


six, six_b, tw = np.arange(51, 62, 2), np.arange(52, 63, 2), COUNTS
more = [row(n, c, .001, big(c, .001, [SEED, 9, len(c)], 5)) for n, c in SETS[:3]]
# 逆の例：ほぼ同じ長さの範囲で、6個と12個（別の種で20万列ずつ）
flip, flip_redo = [], []
for e in (.0004, .0005, .0006, .0007, .0008, .001):
    for n, c in (("6_every_other_51_61", six), ("6_every_other_52_62", six_b), ("12", tw)):
        flip.append(row(n, c, e, big(c, e, [SEED, 8, int(c[0]), len(c)])))
for r in range(6):
    g = scene_rng(SEED, r); a, b = g.standard_normal((N, 6)), g.standard_normal((N, 12)); flip_redo.append({"remake": r, **{f"{n}_{e}mm": r4(over(line_up(z, e / 1000, c))) for e in (.5, .6) for n, z, c in (("6", a, six), ("12", b, tw))}})
flip24 = [row(n, c, e, big(c, e, [SEED, 7, len(c)], 2)) for e in (.0002, .0003, .0004, .0005) for n, c in (("12_every_other_51_73", np.arange(51, 74, 2)), ("24", np.arange(51, 75)))]
# 51回から1回ずつ増やして、何個まで並べられるか
many = []
for n in range(3, 25):
    c = np.arange(51, 51 + n); z = np.random.default_rng([SEED, 3, n]).standard_normal((10000, n))
    many.append({"pendulums": n, **{f"over_09_pct_{e}mm": r4(over(line_up(z, e / 1000, c))) for e in (.5, 1, 2)}})
below = {f"{e}mm": next((m["pendulums"] for m in many if m[f"over_09_pct_{e}mm"] < 50), None) for e in (.5, 1, 2)}
near = {"pendulums_7_8_columns_100000": [r4(over(big(np.arange(51, 51 + n), .001, [SEED, 4, n], 5))) for n in (7, 8)]}
# 別の作り：1列ずつ、矢印を1本ずつ足す（時刻は0.05秒おき、別の乱数、1,500列）
import math, random
R = random.Random(4172); naive = {}
for name, c in SETS[:3]:
    ok = 0; B = lengths_for(c).tolist()
    for _ in range(1500):
        q = [1 / math.sqrt((x + R.gauss(0, .001)) / G) for x in B]; ok += max(math.hypot(sum(math.cos((58.5 + .05 * i) * y) for y in q), sum(math.sin((58.5 + .05 * i) * y) for y in q)) for i in range(61)) / len(B) >= LINE
    naive[name] = r4(ok / 15)

dump(RES / "a4172_main.json", {"field_check": check(), "main": main, "remakes": remakes, "more_columns_100000": more, "look": look, "same_range_200000": flip, "same_range_remakes": flip_redo, "same_range_12_24_40000": flip24, "by_number": many, "first_below_half": below, **near, "another_method_1500": naive})
write_csv(RES / "by_set.csv", list(main[0]), [list(r.values()) for r in main])
near = []                                       # 近い式の見込み
for n, c in SETS:
    for e in (.0005, .001, .002):
        s = c * e / (2 * lengths_for(c)); r = pick[n, e * 1000]
        near += [[n, e * 1000, l, r4(near_over_pct(s, c, l, False)), r4(near_over_pct(s, c, l)), r[k], r["columns"]] for l, k in ((.8, "over_08_pct"), (.9, "over_09_pct"), (.95, "over_095_pct"))]
for r in flip:                                  # 長さの範囲をそろえた比べ（20万列）
    c = np.arange(r["first_count"], r["last_count"] + 1, 1 if r["pendulums"] == 12 else 2); s = c * r["blur_mm"] / 2000 / lengths_for(c)
    near.append([r["set"], r["blur_mm"], LINE, r4(near_over_pct(s, c, LINE, False)), r4(near_over_pct(s, c)), r["over_09_pct"], r["columns"]])
write_csv(RES / "near_formula.csv", ["set", "blur_mm", "line", "near_exact_60s_pct", "near_window_pct", "counted_window_pct", "columns"], near)
write_csv(RES / "remakes.csv", list(remakes[0]), [list(r.values()) for r in remakes])
write_csv(RES / "same_range.csv", list(flip[0]), [list(r.values()) for r in flip])
write_csv(RES / "same_range_12_24.csv", list(flip24[0]), [list(r.values()) for r in flip24])
write_csv(DATA / "by_number.csv", list(many[0]), [list(r.values()) for r in many])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の振り子の列（60秒で51回から1回ずつ増やす。長さのぶれ1mm。乱数の種 4172。記事4172）"
fig, ax = plt.subplots(figsize=(8, 4.2))
for x, n in enumerate(("6", "12", "24")):
    y = pick[n, 1.0]["over_09_pct"]; ax.bar(x, y, color=BLUE, width=.55); ax.text(x, y + 1.3, f"{f(y, 1)}%" if y > .5 else f"{f(y, 2)}%", ha="center", fontsize=12)
ax.set_xticks(range(3)); ax.set_xticklabels(["6個\n（51〜56回）", "12個\n（51〜62回）", "24個\n（51〜74回）"]); ax.set_ylim(0, 75); ax.set_ylabel("60秒に9割以上そろう列（%）"); ax.set_title("長さのぶれ1mm。6・12個は2万列、24個は1万列", fontsize=12)
save(fig, "a4172_by_count.png", SRC, y=-.05)

fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.1), gridspec_kw={"wspace": .3}); q = {(r["set"], r["blur_mm"]): r["over_09_pct"] for r in flip}
for ax, e in zip(axs, (1.0, .5)):
    for x, n in enumerate(("6_every_other_51_61", "12")):
        y = q[n, e]; ax.bar(x, y, width=.55, color="white" if x == 0 else BLUE, edgecolor=BLUE, hatch="///" if x == 0 else None); ax.text(x, y + 1.5, f"{f(y, 1)}%", ha="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["6個\n（51〜61回、1つおき）", "12個\n（51〜62回）"], fontsize=10); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20)); ax.set_title(f"長さのぶれ{e:g}mm", fontsize=12)
axs[0].set_ylabel("60秒に9割以上そろう列（%）")
save(fig, "a4172_same_range.png", SRC.replace("60秒で51回から1回ずつ増やす。長さのぶれ1mm", "長さの範囲をほぼそろえた6個と12個。20万列ずつ"), y=-.05)

fig, ax = plt.subplots(figsize=(8.4, 4.4)); xs = [m["pendulums"] for m in many]
for e, c in ((.5, LIGHT), (1, BLUE), (2, PURPLE)):
    ax.plot(xs, [m[f"over_09_pct_{e}mm"] for m in many], color=c, marker="o", ms=4, label=f"ぶれ{e}mm")
ax.axhline(50, color=INK, ls=":", lw=1); ax.set_xticks(range(3, 25, 3)); ax.set_ylim(-2, 103); ax.set_xlabel("51回から1回ずつ増やして並べる個数"); ax.set_ylabel("60秒に9割以上そろう列（%）"); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .33))
save(fig, "a4172_by_number.png", SRC.replace("長さのぶれ1mm", "1万列ずつ"), y=-.03)
