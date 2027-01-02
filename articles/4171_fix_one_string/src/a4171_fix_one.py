"""記事4171：長さがぶれた列で1本だけ正しい長さに直すとき、どの1本がいちばんよいか"""
import csv, json
import numpy as np
from common import *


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
SEED = 4171
M = 5000


def swap_sums(L, good, half=WINDOW, step=STEP):
    """直さない列の60秒の値と時刻、1本ずつ直した12通りの60秒の値。12本の矢印の和から1本を抜き、正しい長さの矢印を足す"""
    n = int(round(half / step)); pl, pg = period(L), period(good); first = TARGET - n * step
    z, w = np.exp(2j * np.pi * first / pl), np.exp(2j * np.pi * first / pg); dz, dw = np.exp(2j * np.pi * step / pl), np.exp(2j * np.pi * step / pg)
    v0 = np.zeros(len(L)); t0 = np.zeros(len(L)); V = np.zeros(L.shape)
    for i in range(2 * n + 1):
        s = z.sum(1); a = np.abs(s) / 12; up = a > v0; v0[up] = a[up]; t0[up] = first + i * step
        np.maximum(V, np.abs(s[:, None] - z + w) / 12, out=V); z *= dz; w *= dw
    return v0, t0, V


def go(z, e, counts=COUNTS, **k):
    """長さの外れ e×z（m）の列を、いろいろな選び方で1本直した結果"""
    b = lengths_for(counts); d = e * z; L = b + d; out = []
    for i in range(0, len(z), 2000):
        out.append(swap_sums(L[i:i + 2000], b, **k))
    v0, t0, V = (np.concatenate(x) for x in zip(*out))
    ph = np.exp(2j * np.pi * t0[:, None] / period(L)); rest = ph.sum(1, keepdims=True) - ph
    side = np.abs(np.angle(ph * np.conj(rest)))           # ほかの11個の平均の向きから、どれだけそれているか（ラジアン）
    return d, b, v0, V, side


def tell(x):
    d, b, v0, V, side = x; a = np.arange(len(V)); best = V.argmax(1); far, rel, off = np.abs(d).argmax(1), (np.abs(d) / b).argmax(1), side.argmax(1)
    p = float((best == far).mean()); o = {"columns": len(V), "match_far_pct": r4(100 * p), "match_far_half_width": r4(100 * half_range(p, len(V))), "match_far_over_length_pct": r4(100 * (best == rel).mean()), "match_side_pct": r4(100 * (best == off).mean())}
    for n, v in (("none", v0), ("best", V[a, best]), ("far", V[a, far]), ("far_over_length", V[a, rel]), ("side", V[a, off]), ("random", V.ravel()), ("longest", V[:, 0]), ("shortest", V[:, -1])):
        o[n] = {"mean": r4(v.mean()), "over_09_pct": r4(over(v)), "over_08_pct": r4(over(v, .8)), "over_095_pct": r4(over(v, .95))}
    o["gets_worse_pct"] = {"far": r4(100 * (V[a, far] < v0).mean()), "side": r4(100 * (V[a, off] < v0).mean()), "random": r4(100 * (V < v0[:, None]).mean()), "best": r4(100 * (V.max(1) < v0).mean())}
    o["rank_of_best_in_far_pct"] = [r4(100 * x) for x in np.bincount((np.abs(d) > np.abs(d)[a, best][:, None]).sum(1), minlength=12) / len(V)]
    o["best_place_pct"] = [r4(100 * x) for x in np.bincount(best, minlength=12) / len(V)]
    o["far_place_pct"] = [r4(100 * x) for x in np.bincount(far, minlength=12) / len(V)]
    o["match_far_by_place_of_far_pct"] = [r4(100 * (best == far)[far == j].mean()) for j in range(12)]
    return o


Z = scene_rng(SEED).standard_normal((M, 12))
keep = go(Z, .001); main = tell(keep)
# 確かめ：1本ずつ長さを入れかえて、共通の場の数え方でそのまま数え直す
d, b, v0, V, side = keep
slow = np.stack([best_sync(period(np.where(np.arange(12) == i, b, b + d)))[0] for i in range(12)], 1)
assert np.abs(slow - V).max() < 1e-9 and (slow.argmax(1) == V.argmax(1)).all() and np.abs(best_sync(period(b + d))[0] - v0).max() < 1e-9
remakes = [{"seed": f"{SEED * 100 + r}-1", **tell(go(scene_rng(SEED, r).standard_normal((M, 12)), .001))} for r in range(1, 6)]
more = tell(go(np.random.default_rng([SEED, 9]).standard_normal((100000, 12)), .001))
blur = {f"{e * 1000:g}mm": (main if e == .001 else tell(go(Z, e))) for e in (.0005, .0008, .001, .0012, .0015, .002, .003)}
others = {"swings_30_41": tell(go(Z, .001, np.arange(30, 42))), "swings_70_81": tell(go(Z, .001, np.arange(70, 82))), "window_3s": tell(go(Z, .001, half=3.)), "look_every_0.01s": tell(go(Z, .001, step=.01))}
# 測り違い：長さの外れを読み違える／60秒の向きを読み違える
rng = np.random.default_rng([SEED, 2]); e1, e2 = rng.standard_normal((M, 12)), rng.standard_normal((M, 12)); a = np.arange(M); best = V.argmax(1); misread = []
for s in (0, .2, .5, 1.):
    k = np.abs(d * 1000 + s * e1).argmax(1); misread.append({"reads": "length", "misread": s, "unit": "mm", "match_best_pct": r4(100 * (k == best).mean()), "over_09_pct": r4(over(V[a, k]))})
L = b + d; t0 = best_sync(period(L))[1]; turn = t0[:, None] / period(L)
for s in (0, .02, .05, .1):
    ph = np.exp(2j * np.pi * (turn + s * e2)); k = np.abs(np.angle(ph * np.conj(ph.sum(1, keepdims=True) - ph))).argmax(1)
    misread.append({"reads": "look at 60s", "misread": s, "unit": "swing", "match_best_pct": r4(100 * (k == best).mean()), "over_09_pct": r4(over(V[a, k]))})


def two(d):
    """2本まで直す66通りの60秒の値の最大と、外れの大きい2本を直した値"""
    L = b + d; n = 75; pl, pg = period(L), period(b); I, J = np.triu_indices(12, 1); top = np.zeros((len(d), 66))
    for i in range(-n, n + 1):
        t = TARGET + STEP * i; z = np.exp(2j * np.pi * t / pl); g = np.exp(2j * np.pi * t / pg) - z
        np.maximum(top, np.abs(z.sum(1)[:, None] + g[:, I] + g[:, J]) / 12, out=top)
    q = np.argsort(-np.abs(d), 1)[:, :2]; q.sort(1); at = {(int(x), int(y)): m for m, (x, y) in enumerate(zip(I, J))}
    return top.max(1), top[np.arange(len(d)), [at[tuple(x)] for x in q.tolist()]]


u, w = (np.concatenate(x) for x in zip(*[two(d[i:i + 1000]) for i in range(0, M, 1000)]))
pair = {"best_two": {"mean": r4(u.mean()), "over_09_pct": r4(over(u))}, "two_farthest": {"mean": r4(w.mean()), "over_09_pct": r4(over(w))}}
# 別の作り：1列ずつ、矢印を1本ずつ足す（時刻は0.05秒おき、別の乱数、600列）
import math, random
R = random.Random(4171); hit = n0 = n1 = 0; B = BASE.tolist(); tt = [58.5 + .05 * i for i in range(61)]
arrow = lambda x: [(math.cos(2 * math.pi * t / (2 * math.pi * math.sqrt(x / G))), math.sin(2 * math.pi * t / (2 * math.pi * math.sqrt(x / G)))) for t in tt]
AB = [arrow(x) for x in B]
for _ in range(600):
    e = [R.gauss(0, .001) for _ in B]; A = [arrow(x + y) for x, y in zip(B, e)]
    val = lambda q: max(math.hypot(sum(r[i][0] for r in q), sum(r[i][1] for r in q)) for i in range(61)) / 12
    w = [val([AB[j] if j == k else A[j] for j in range(12)]) for k in range(12)]; k = w.index(max(w)); hit += k == max(range(12), key=lambda j: abs(e[j])); n0 += val(A) >= LINE; n1 += w[k] >= LINE
naive = {"columns": 600, "match_far_pct": r4(hit / 6), "none_over_09_pct": r4(n0 / 6), "best_over_09_pct": r4(n1 / 6)}
quarter = [r4(TARGET * .25 / (TARGET * (1 / period(x) - 1 / period(x + .005)))) for x in (BASE[0], BASE[-1])]

dump(RES / "a4171_main.json", {"field_check": check(), "main": main, "remakes": remakes, "more_columns": more, "by_blur": blur, "others": others, "misread": misread, "two_strings": pair, "another_method": naive, "formula_5mm_long_quarter_swing_s": quarter})
W = ("none", "best", "side", "far", "far_over_length", "random", "longest", "shortest")
write_csv(RES / "by_choice.csv", ["choice", "mean", "over_09_pct", "over_08_pct", "over_095_pct"], [[n] + list(main[n].values()) for n in W])
write_csv(RES / "remakes.csv", ["seed", "columns", "match_far_pct", "match_far_over_length_pct", "match_side_pct"] + [f"{n}_over_09_pct" for n in W[:4]],
          [[s, r["columns"], r["match_far_pct"], r["match_far_over_length_pct"], r["match_side_pct"]] + [r[n]["over_09_pct"] for n in W[:4]] for s, r in [("4171-1", main)] + [(r["seed"], r) for r in remakes] + [("4171-9", more)]])
write_csv(RES / "by_blur.csv", ["length_blur", "match_far_pct", "match_side_pct"] + [f"{n}_over_09_pct" for n in W[:4]], [[s, r["match_far_pct"], r["match_side_pct"]] + [r[n]["over_09_pct"] for n in W[:4]] for s, r in blur.items()])
write_csv(RES / "misread.csv", list(misread[0]), [list(r.values()) for r in misread])
write_csv(DATA / "best_place.csv", ["swings_in_60s", "best_pct", "farthest_pct", "best_pct_100000", "farthest_pct_100000", "match_if_farthest_here_pct_100000"], [[int(COUNTS[j]), main["best_place_pct"][j], main["far_place_pct"][j], more["best_place_pct"][j], more["far_place_pct"][j], more["match_far_by_place_of_far_pct"][j]] for j in range(12)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の振り子の列（12個、60秒で51〜62回。長さのぶれ1mm、5,000列。乱数の種 4171。記事4171）"
fig, ax = plt.subplots(figsize=(8.2, 4.3))
for x, (n, c) in enumerate((("none", BLUE), ("random", GRAY), ("far", ORANGE), ("side", "white"), ("best", GREEN))):
    y = main[n]["over_09_pct"]; ax.bar(x, y, color=c, width=.62, **(dict(edgecolor=GREEN, hatch="///") if n == "side" else {})); ax.text(x, y + 1, f"{f(y, 1)}%", ha="center")
ax.set_xticks(range(5)); ax.set_xticklabels(["直さない", "でたらめな\n1本", "長さがいちばん\n外れた1本", "60秒ごろ向きが\nいちばんそれた1本", "最良の1本"], fontsize=10); ax.set_ylim(0, 65); ax.set_ylabel("60秒に9割以上そろう列（%）"); ax.set_title("1本だけ正しい長さに直したあと", fontsize=12)
save(fig, "a4171_by_choice.png", SRC, y=-.05)

fig, ax = plt.subplots(figsize=(8.4, 4.2)); w = .38
ax.bar(COUNTS - w / 2, more["best_place_pct"], width=w, color=GREEN, label="最良の1本"); ax.bar(COUNTS + w / 2, more["far_place_pct"], width=w, color=ORANGE, label="長さがいちばん外れた1本")
ax.set_xticks(COUNTS); ax.set_xlabel("60秒でゆれる回数（左ほど長い振り子）"); ax.set_ylabel("その振り子になる列（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_ylim(0, 16)
save(fig, "a4171_which_place.png", SRC.replace("5,000列", "別の種の10万列"), y=-.03)

fig, ax = plt.subplots(figsize=(8.4, 4.2)); ks = ("0.5mm", "0.8mm", "1mm", "1.2mm", "1.5mm", "2mm"); w = .27
for o, n, c, t in ((-w, "none", BLUE, "直さない"), (0, "far", ORANGE, "長さがいちばん外れた1本を直す"), (w, "best", GREEN, "最良の1本を直す")):
    y = [blur[k][n]["over_09_pct"] for k in ks]; ax.bar(np.arange(6) + o, y, width=w * .94, color=c, label=t)
    for i, v in enumerate(y):
        ax.text(i + o, v + 1.2, f(v, 2 if 99.95 <= v < 100 else 1), ha="center", fontsize=7.5)
ax.set_xticks(range(6)); ax.set_xticklabels(ks); ax.set_xlabel("長さのぶれ（標準偏差）"); ax.set_ylabel("60秒に9割以上そろう列（%）"); ax.set_ylim(0, 108); ax.legend(frameon=False, loc="upper right")
save(fig, "a4171_by_blur.png", SRC.replace("長さのぶれ1mm、5,000列", "5,000列ずつ"), y=-.03)
