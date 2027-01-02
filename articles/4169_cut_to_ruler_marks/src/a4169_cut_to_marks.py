"""記事4169：12本の糸を、同じ当て始めの物差しの目盛りに丸めて切ると、60秒のそろい具合はいくつになるか"""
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
SEED = 4169
N = 20000


def cut(step, off, base=BASE):
    """目盛りが off, off＋step, … にある物差しで、いちばん近い目盛りに丸めた長さ（当て始めの数×振り子の数）"""
    off = np.atleast_1d(off)[:, None]
    return np.floor((base[None] - off) / step + .5) * step + off


def all_starts(step, fine=.0001, base=BASE, **k):
    off = np.arange(int(round(step / fine))) * fine; L = cut(step, off, base)
    return off, L, best_sync(period(L), **k)[0]


def tell(step, **k):
    off, L, v = all_starts(step, **k)
    return {"step_mm": r4(step * 1000), "starts": len(off), "mean": r4(v.mean()), "min": r4(v.min()), "max": r4(v.max()), "start_0": r4(v[0]),
            "start_of_min_mm": r4(off[v.argmin()] * 1000), "start_of_max_mm": r4(off[v.argmax()] * 1000), "over_09_starts": int((v >= LINE).sum()),
            "starts_with_equal_neighbours": int((np.diff(L, axis=1) > -1e-6).any(1).sum()), "formula_same_sd": r4(formula(COUNTS * step / np.sqrt(12) / (2 * BASE)))}


STEPS = (.0005, .001, .002, .003, .004, .005, .01)
main = [tell(s) for s in STEPS]
fine = [tell(s, fine=.00005) for s in STEPS]
win3 = [tell(s, half=3.) for s in (.001, .002, .005, .01)]
win0 = [{"step_mm": s * 1000, "mean": r4(v.mean()), "min": r4(v.min()), "max": r4(v.max())} for s in (.001, .002, .005, .01) for v in [sync_at(period(all_starts(s)[1]), 60.)]]
off, L, _ = all_starts(.005); v = best_sync(period(L), step=.01)[0]
time_step = {"step_mm": 5, "look_every_s": .01, "mean": r4(v.mean()), "min": r4(v.min()), "max": r4(v.max())}
# どこまで粗くしても、どの当て始めでも9割以上か（0.1mmおきの刻み）
edge = []
for m in range(10, 51):
    v = all_starts(m / 10000)[2]; edge.append({"step_mm": m / 10, "min": r4(v.min()), "mean": r4(v.mean()), "max": r4(v.max()), "over_09_pct": r4(over(v))})
all_over = max(e["step_mm"] for i, e in enumerate(edge) if all(x["over_09_pct"] == 100 for x in edge[:i + 1]))
none_over = min(e["step_mm"] for i, e in enumerate(edge) if all(x["over_09_pct"] == 0 for x in edge[i:]))
# ゆれる回数を変えた列（同じ5mm・2mm刻み）
counts = []
for c in (np.arange(30, 42), np.arange(51, 63), np.arange(70, 82)):
    for s in (.002, .005):
        v = all_starts(s, base=lengths_for(c))[2]; counts.append({"first_count": int(c[0]), "last_count": int(c[-1]), "step_mm": s * 1000, "mean": r4(v.mean()), "min": r4(v.min()), "max": r4(v.max()), "over_09_starts": int((v >= LINE).sum()), "starts": len(v)})
# 乱数を使う比べ：1本ずつ別の当て始め／なめらかなぶれ、切り捨て
other = []
for s in (.001, .002, .005, .01):
    z = scene_rng(SEED).standard_normal((N, 12)); a = best_sync(period(BASE + s / np.sqrt(12) * z))[0]
    u = scene_rng(SEED).uniform(-s / 2, s / 2, (N, 12)); b = best_sync(period(BASE + u))[0]
    redo = [best_sync(period(BASE + scene_rng(SEED, r).uniform(-s / 2, s / 2, (N, 12))))[0].mean() for r in range(1, 6)]
    c, t = best_sync(period(np.floor(BASE[None] / s) * s), 60., 3.)
    other.append({"step_mm": s * 1000, "each_own_start_mean": r4(b.mean()), "each_own_start_over_09_pct": r4(over(b)), "each_own_start_redo_min": r4(min(redo)), "each_own_start_redo_max": r4(max(redo)),
                  "smooth_same_sd_mean": r4(a.mean()), "smooth_same_sd_over_09_pct": r4(over(a)), "cut_down_sync": r4(c[0]), "cut_down_time_s": r4(t[0])})
# 別の作り：0.1mm単位の整数で目盛りを決めて丸め、矢印を1本ずつ足す
import math
naive = []
for s in (10, 20, 50, 100):
    w = []
    for o in range(s):
        T = [2 * math.pi * math.sqrt((math.floor((b * 10000 - o) / s + .5) * s + o) / 10000 / G) for b in BASE.tolist()]
        w.append(max(math.hypot(sum(math.cos(2 * math.pi * (58.5 + .02 * i) / x) for x in T), sum(math.sin(2 * math.pi * (58.5 + .02 * i) / x) for x in T)) / 12 for i in range(151)))
    naive.append({"step_mm": s / 10, "mean": r4(sum(w) / s), "min": r4(min(w)), "max": r4(max(w))})

off5, L5, v5 = all_starts(.005); off10, L10, v10 = all_starts(.01)
lo, hi = int(v5.argmin()), int(v5.argmax())
pairs = {"worst_start_mm": r4(off5[lo] * 1000), "best_start_mm": r4(off5[hi] * 1000), "worst_error_mm": [r4(x) for x in (L5[lo] - BASE) * 1000], "best_error_mm": [r4(x) for x in (L5[hi] - BASE) * 1000],
         "worst_error_sd_mm": r4((L5[lo] - BASE).std() * 1000), "best_error_sd_mm": r4((L5[hi] - BASE).std() * 1000), "start_changes_1mm_max_jump": r4(np.abs(np.roll(v5, -10) - v5).max()),
         "corr_error_sd_and_sync": r4(np.corrcoef((L5 - BASE).std(1), v5)[0, 1])}
dump(RES / "a4169_main.json", {"field_check": check(), "main": main, "starts_every_005mm": fine, "look_step_001s": time_step, "window_3s": win3, "exactly_60s": win0, "coarsest_step_all_over_09_mm": all_over, "step_none_over_09_from_mm": none_over,
                               "other_counts": counts, "other_ways": other, "two_starts_5mm": pairs, "another_method": naive})
write_csv(RES / "by_step.csv", list(main[0]), [list(r.values()) for r in main])
write_csv(RES / "by_step_fine.csv", list(edge[0]), [list(r.values()) for r in edge])
write_csv(RES / "other_ways.csv", list(other[0]), [list(r.values()) for r in other])
write_csv(DATA / "sync_by_start.csv", ["step_mm", "start_mm", "sync_60s"], [[r4(s * 1000), r4(o * 1000), r4(x)] for s in STEPS for o, x in zip(*[all_starts(s)[i] for i in (0, 2)])])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の振り子の列（12個、60秒で51〜62回。物差しの当て始めは0.1mmおきに全部。記事4169）"
show = [r for r in main if r["step_mm"] in (1, 2, 5, 10)]
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, r in enumerate(show):
    ax.bar(i, r["mean"], color=BLUE, width=.55); ax.plot([i, i], [r["min"], r["max"]], color=INK, lw=1.6)
    for y in (r["min"], r["max"]):
        ax.plot([i - .07, i + .07], [y, y], color=INK, lw=1.6)
    ax.text(i + .32, r["mean"], f(r["mean"], 2), va="center", fontsize=11); ax.text(i, r["max"] + .025, f"{f(r['min'], 2)}〜{f(r['max'], 2)}", ha="center", fontsize=9)
ax.axhline(LINE, color=INK, ls="--", lw=1); ax.text(3.62, LINE + .01, "9割の線", ha="right", va="bottom", fontsize=9)
ax.axhline(.33, color=GRAY, lw=1); ax.text(-.42, .34, "でたらめな12個", fontsize=8.5, color=INK, va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xticks(range(4)); ax.set_xticklabels([f"{r['step_mm']:g}mm刻み" for r in show]); ax.set_xlim(-.45, 3.65); ax.set_ylim(0, 1.08); ax.set_ylabel("60秒のそろい具合")
ax.set_title("棒は当て始め全部の平均、縦の線は最小〜最大", fontsize=12)
save(fig, "a4169_by_step.png", SRC, y=-.03)

fig, axs = plt.subplots(2, 1, figsize=(8.4, 5.6), gridspec_kw={"hspace": .5})
for ax, o, w, s in ((axs[0], off5, v5, 5), (axs[1], off10, v10, 10)):
    ax.plot(o * 1000, w, color=BLUE, marker="o", ms=3, lw=1); ax.axhline(LINE, color=INK, ls="--", lw=1); ax.axhline(w.mean(), color=INK, ls=":", lw=1)
    ax.text(s * 1.005, w.mean(), f"平均{f(w.mean(), 2)}", va="center", fontsize=9); ax.text(s * 1.005, LINE, "9割の線", va="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_xlim(-.02 * s, s); ax.set_ylabel("60秒のそろい具合", fontsize=10); ax.set_title(f"{s}mm刻み：{f(w.min(), 2)}〜{f(w.max(), 2)}", fontsize=11.5, loc="left")
    ax.set_xlabel("物差しの当て始め（0の目盛りからずらした長さ、mm）", fontsize=10)
save(fig, "a4169_by_start.png", SRC, y=-.01)

fig, axs = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, gridspec_kw={"hspace": .35})
for ax, i, t in ((axs[0], hi, "いちばんそろう当て始め"), (axs[1], lo, "いちばんそろわない当て始め")):
    e = (L5[i] - BASE) * 1000; ax.bar(COUNTS, e, color=BLUE, width=.6); ax.axhline(0, color=INK, lw=.8); ax.set_ylim(-3.4, 3.4); ax.set_ylabel("正しい長さとの差（mm）", fontsize=9.5)
    for x, y in zip(COUNTS, e):
        ax.text(x, y + (.15 if y >= 0 else -.15), f(y, 1), ha="center", va="bottom" if y >= 0 else "top", fontsize=8.5)
    ax.set_title(f"{t}（{f(off5[i] * 1000, 1)}mm）：そろい具合 {f(v5[i], 2)}", fontsize=11.5, loc="left")
axs[1].set_xticks(COUNTS); axs[1].set_xlabel("60秒でゆれる回数（左ほど長い振り子）")
save(fig, "a4169_two_starts.png", SRC.replace("当て始めは0.1mmおきに全部", "5mm刻み。当て始めは0.1mmおきの50通りから"), y=-.01)
