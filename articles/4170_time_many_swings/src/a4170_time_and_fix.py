"""記事4170：N回ゆれる時間を測り、1回ぶんに割って糸を直すと、60秒に9割以上そろう列は何%になるか"""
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
SEED = 4170
M = 10000
T = period(BASE)


def fixed(z, k, s=.2, bias=0., mark=None, start_len=None):
    """k回ゆれる時間を1度測り（ぶれ s 秒、いつも bias 秒長い）、見込んだ長さと正しい長さとの差だけ糸を直したあとの長さ"""
    L0 = BASE if start_len is None else start_len
    guess = G * ((period(L0) + (s * z + bias) / k) / (2 * np.pi)) ** 2
    L = L0 + BASE - guess
    return L if mark is None else np.round(L / mark) * mark


def sync(L, **k):
    return best_sync(period(L), **k)[0]


def tell(z, k, **kw):
    L = fixed(z, k, **kw); v = sync(L)
    return {"swings": k, "length_sd_mm": r4((L - BASE).std() * 1000), "mean": r4(v.mean()), "formula": r4(formula(TARGET * kw.get("s", .2) / k / T ** 2)),
            "over_09_pct": r4(over(v)), "half_width": r4(100 * half_range(over(v) / 100, len(v))), "over_08_pct": r4(over(v, .8)), "over_095_pct": r4(over(v, .95))}


Z = scene_rng(SEED).standard_normal((M, 12))
main = [tell(Z, k) for k in (10, 30, 50, 100, 150, 200, 300)]
remakes = []
for r in range(1, 6):
    z = scene_rng(SEED, r).standard_normal((M, 12)); remakes.append({"seed": f"{SEED * 100 + r}-1", **{f"swings_{k}": r4(over(sync(fixed(z, k)))) for k in (50, 100, 150, 200)}})
more = []
for k in (50, 100, 150, 200):                 # 別の種で20万列
    g = np.random.default_rng([SEED, 9]); v = np.concatenate([sync(fixed(g.standard_normal((20000, 12)), k)) for _ in range(10)])
    more.append({"swings": k, "columns": len(v), "mean": r4(v.mean()), "over_09_pct": r4(over(v)), "half_width": r4(100 * half_range(over(v) / 100, len(v)))})
KS = np.arange(10, 401, 10)
curve = {s: [over(sync(fixed(Z[:5000], int(k), s))) for k in KS] for s in (.1, .2, .3)}
cross = {f"{s}s": {"half_from": int(KS[np.array(c) >= 50][0]), "nine_tenths_from": int(KS[np.array(c) >= 90][0]) if max(c) >= 90 else None} for s, c in curve.items()}
cross_redo = []
for r in range(1, 6):
    z = scene_rng(SEED, r).standard_normal((5000, 12)); c = np.array([over(sync(fixed(z, k))) for k in range(120, 191, 10)]); q = np.arange(120, 191, 10)
    cross_redo.append([int(q[c >= 50][0]), int(q[c >= 90][0])])
blur = [{"blur_s": s, **{f"swings_{k}": r4(over(sync(fixed(Z, k, s)))) for k in (50, 100, 150, 200)}} for s in (.1, .2, .3)]
late = {"always_0.3s_long": {str(k): r4(over(sync(fixed(Z, k, bias=.3)))) for k in (50, 100, 150, 200)}}
z3 = scene_rng(SEED).standard_normal((M, 3, 12))
split = []                                      # 同じ150回・200回を、何度かに分けて測る
for name, z, k in (("50 swings x3", z3.mean(1), 50), ("150 swings x1", Z, 150), ("100 swings x2", z3[:, :2].mean(1), 100), ("200 swings x1", Z, 200), ("100 swings x3", z3.mean(1), 100), ("300 swings x1", Z, 300)):
    v = sync(fixed(z, k)); split.append({"way": name, "total_swings": k * int(name.split("x")[1]), "over_09_pct": r4(over(v)), "mean": r4(v.mean())})
ruler = {str(k): r4(over(sync(fixed(Z, k, mark=.001)))) for k in (50, 100, 150, 200)}
g = scene_rng(SEED); z = g.standard_normal((M, 12)); z0 = g.standard_normal((M, 12))
begin = [{"first_length_blur_mm": e, **{f"swings_{k}": r4(over(sync(fixed(z, k, start_len=BASE + e / 1000 * z0)))) for k in (50, 100, 150, 200)}} for e in (0, 5, 20)]
look = {"every_0.02s": {str(k): r4(over(sync(fixed(Z[:4000], k)))) for k in (100, 150)}, "every_0.01s": {str(k): r4(over(sync(fixed(Z[:4000], k), step=.01))) for k in (100, 150)}}
minutes = {str(k): {"longest_s": r4(k * T[0]), "shortest_s": r4(k * T[-1]), "all_12_min": r4(k * T.sum() / 60)} for k in (50, 100, 150, 200)}
# 別の作り：1列ずつ、矢印を1本ずつ足す（時刻は0.05秒おき、別の乱数）
import math, random
R = random.Random(4170); naive = {}
for k in (100, 150):
    ok = 0
    for _ in range(1000):
        P = []
        for b in BASE.tolist():
            m = (k * 2 * math.pi * math.sqrt(b / G) + R.gauss(0, .2)) / k; P.append(2 * math.pi * math.sqrt((2 * b - G * (m / 2 / math.pi) ** 2) / G))
        ok += max(math.hypot(sum(math.cos(2 * math.pi * (58.5 + .05 * i) / x) for x in P), sum(math.sin(2 * math.pi * (58.5 + .05 * i) / x) for x in P)) for i in range(61)) / 12 >= LINE
    naive[str(k)] = r4(ok / 10)

dump(RES / "a4170_main.json", {"field_check": check(), "main": main, "remakes": remakes, "more_columns": more, "crossing": cross, "crossing_remakes_half_and_nine_tenths": cross_redo, "other_blur": blur, "bias": late, "split": split,
                               "cut_to_1mm_marks": ruler, "first_length_blur": begin, "look_step": look, "minutes": minutes, "another_method_1000": naive})
write_csv(RES / "by_swings.csv", list(main[0]), [list(r.values()) for r in main])
near = []                                       # 近い式の見込み
for r in main:
    c = TARGET * .2 / r["swings"] / T ** 2
    near += [[r["swings"], l, r4(near_over_pct(c, COUNTS, l, False)), r4(near_over_pct(c, COUNTS, l)), r[k]] for l, k in ((.8, "over_08_pct"), (.9, "over_09_pct"), (.95, "over_095_pct"))]
write_csv(RES / "near_formula.csv", ["swings", "line", "near_exact_60s_pct", "near_window_pct", "counted_window_pct"], near)
write_csv(RES / "remakes.csv", list(remakes[0]), [list(r.values()) for r in remakes])
write_csv(RES / "split.csv", list(split[0]), [list(r.values()) for r in split])
write_csv(DATA / "curve.csv", ["swings", "over_09_pct_blur_0.1s", "over_09_pct_blur_0.2s", "over_09_pct_blur_0.3s"], [[int(k)] + [r4(curve[s][i]) for s in curve] for i, k in enumerate(KS)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の振り子の列（12個、60秒で51〜62回。測りのぶれは左右対称の山の形。乱数の種 4170。記事4170）"
fig, ax = plt.subplots(figsize=(8.4, 4.5))
for s, c, x, y in ((.1, LIGHT, 82, 92), (.2, BLUE, 171, 92), (.3, PURPLE, 256, 92)):
    ax.plot(KS, curve[s], color=c, marker="o", ms=3.5, lw=2 if s == .2 else 1.6); ax.text(x - 4, y, f"±{s}秒", color=INK, ha="right", fontsize=10.5)
for k in (50, 100, 150):
    v = curve[.2][list(KS).index(k)]; ax.plot(k, v, "o", ms=9, mfc="none", color=INK); ax.annotate(f"{k}回 約{[m for m in more if m['swings'] == k][0]['over_09_pct']:.0f}%" if k > 50 else "50回 ほぼ0%", (k, v), (k - 9, v + (0 if k > 50 else 8)), va="center", ha="right", fontsize=9.5)
ax.set_xlim(0, 300); ax.set_ylim(-2, 103); ax.set_xlabel("1本につき数える、ゆれの回数"); ax.set_ylabel("60秒に9割以上そろう列（%）"); ax.set_title("線は、時間の測りのぶれ（標準偏差）ごと。10回おき、5,000列ずつ", fontsize=11.5)
save(fig, "a4170_by_swings.png", SRC, y=-.02)

fig, axs = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"hspace": .3}); b = np.arange(0, 1.001, .025)
for ax, k in zip(axs, (50, 100, 150)):
    v = sync(fixed(Z, k)); h = np.histogram(v, b)[0] / len(v) * 100; ax.bar(b[:-1] + .0125, h, width=.023, color=BLUE); ax.axvline(LINE, color=INK, ls="--", lw=1)
    ax.text(.02, .8, f"{k}回：平均{f(v.mean(), 2)}", transform=ax.transAxes, fontsize=10.5); ax.set_ylabel("列（%）", fontsize=10); ax.set_ylim(0, max(h) * 1.15)
axs[0].text(LINE - .008, axs[0].get_ylim()[1] * .93, "9割の線", ha="right", va="top", fontsize=9); axs[2].set_xlabel("60秒のそろい具合"); axs[2].set_xlim(0, 1)
save(fig, "a4170_sync_spread.png", SRC.replace("測りのぶれは左右対称の山の形", "測りのぶれ0.2秒、1万列ずつ"), y=-.01)

fig, ax = plt.subplots(figsize=(8, 4)); lab = ["50回を3度", "150回を1度", "100回を2度", "200回を1度", "100回を3度", "300回を1度"]; xs = [0, 1, 2.6, 3.6, 5.2, 6.2]
for x, r, n in zip(xs, split, lab):
    ax.bar(x, r["over_09_pct"], width=.8, color=BLUE); ax.text(x, r["over_09_pct"] + 1.5, f"{f(r['over_09_pct'], 1)}%", ha="center", fontsize=10)
for x, t in ((.5, 150), (3.1, 200), (5.7, 300)):
    ax.text(x, 111, f"合わせて{t}回", ha="center", fontsize=10.5)
ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=10); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("60秒に9割以上そろう列（%）")
save(fig, "a4170_split_or_long.png", SRC.replace("測りのぶれは左右対称の山の形", "測りのぶれ0.2秒、1万列ずつ"), y=-.03)
