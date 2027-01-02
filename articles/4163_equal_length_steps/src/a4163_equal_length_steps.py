"""記事4163：長さを等しい間隔で短くした列が、10分の間にいつ、いくつまでそろい、長さのぶれで時刻がどれだけ動くかを数える"""
import csv, json
from common import *

base = lengths_for()


def pct(hit):
    """当てはまる列の割合（%）"""
    return 100 * float(np.mean(hit))


def nice(x, nd=4):
    """json に書く形（四捨五入）"""
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd) if np.isfinite(x) else None
    return x


def write_csv(path, head, rows, nd=4):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r, nd) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def pair_sync(per, t):
    """別の作り：2個ずつの進み具合の差だけから、時刻 t のそろい具合を出す"""
    n = per.shape[1]; i, j = np.triu_indices(n, 1); f = 1 / per
    c = np.cos(2 * np.pi * (f[:, i] - f[:, j]) * t).sum(1)
    return np.sqrt(np.maximum(n + 2 * c, 0)) / n


def pair_best(per, center=TARGET, half=WINDOW, step=.05):
    return np.max([pair_sync(per, t) for t in times_around(center, half, step)], 0)


def formula(sd, phase=None):
    """式：進み具合（周）のぶれ sd から、ちょうどの時刻の、そろい具合の二乗の平均の平方根。phase はぶれなしの進み具合"""
    w = np.exp(-(2 * np.pi * np.asarray(sd)) ** 2 / 2); z = w * np.exp(2j * np.pi * (0 if phase is None else phase))
    return float(np.sqrt((len(w) + abs(z.sum()) ** 2 - (w ** 2).sum()) / len(w) ** 2))


OUT = {}
check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
SOURCE = "出典：作成者が置いた架空のデータ（記事4163）。12個の振り子の列、長さの差はどこも約10.1mm"
M = 1000
FIRST = 10.                                # 放してすぐは全部そろっているので、ここから見る
LAST = 600.
equal = np.linspace(base[0], base[-1], 12)


def table(L, a=FIRST, b=LAST, dt=.05):
    return sync_table(period(L), a, dt, int(round((b - a) / dt)) + 1)


def peak(L, a=FIRST, b=LAST, dt=.05):
    """a〜b秒で、いちばんそろう時のそろい具合と時刻"""
    L = np.atleast_2d(L); val, when = [], []
    for i in range(0, len(L), 250):
        tab = table(L[i:i + 250], a, b, dt); k = tab.argmax(1); val.append(tab[np.arange(len(tab)), k]); when.append(a + dt * k)
    return np.concatenate(val), np.concatenate(when)


# ぶれなし
x = table(equal, dt=.025)[0]; t0 = FIRST + .025 * x.argmax(); top = x.max()
loc = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:])) + 1; loc = loc[np.argsort(-x[loc])][:8]
OUT["no_error"] = {"gap_mm": (equal[0] - equal[1]) * 1000, "time_s": t0, "sync": top,
                   "next_peaks": [[FIRST + .025 * i, x[i]] for i in loc], "over_line_seconds": .025 * (x >= LINE).sum(),
                   "near_60s_sync": best_sync(period(equal))[0][0], "step_check": {str(d): [float(v[0]) for v in peak(equal, dt=d)] for d in (.05, .0125)}}
rows = []
for b in (120, 300, 600, 1200, 3600): v, t = peak(equal, b=b); rows.append([f"{b // 60}分まで見る", t[0], v[0]])
for s in (5, 20, 60): v, t = peak(equal, a=s); rows.append([f"始めの{s}秒を除く", t[0], v[0]])
even_time = G * (np.linspace(period(base[0]), period(base[-1]), 12) / 2 / np.pi) ** 2
v, t = peak(even_time, dt=.025); rows.append(["1回ゆれる時間を等しい間隔にする", t[0], v[0]])
v, t = peak(base, b=100); rows.append(["60秒でそろうように決めた列（100秒まで見る）", t[0], v[0]])
write_csv(RES / "by_rule.csv", ["rule", "time_s", "sync"], rows); OUT["by_rule"] = {r[0]: r[1:] for r in rows}
pat = []
for a in range(30, 41):
    for d in range(6, 13):
        v, t = peak(a / 100 - d / 1000 * np.arange(12)); pat.append([a, d, t[0], v[0]])
write_csv(DATA / "other_rows_77.csv", ["longest_cm", "gap_mm", "time_s", "sync"], pat); q = np.array([p[3] for p in pat]); qt = np.array([p[2] for p in pat])
OUT["other_77_rows"] = {"sync_min_median_max": [q.min(), np.median(q), q.max()], "time_min_median_max": [qt.min(), np.median(qt), qt.max()], "over_line": int((q >= LINE).sum())}


def tell(v, t):
    return {"sync_mean": v.mean(), "sync_low10_high10": np.quantile(v, [.1, .9]), "moved_5s_pct": pct(np.abs(t - t0) > 5),
            "moved_1s_pct": pct(np.abs(t - t0) > 1), "moved_60s_pct": pct(np.abs(t - t0) > 60),
            "time_low10_mid_high10": np.quantile(t, [.1, .5, .9]), "over_line_pct": pct(v >= LINE)}


# 長さのぶれ
z = scene_rng(4163).standard_normal((M, 12)); keep = {}
OUT["error"] = {}
for e in (.00005, .0001, .0002, .0003, .0005, .001, .002):
    keep[e] = peak(equal + e * z); OUT["error"][f"{e * 1000:g}mm"] = {**tell(*keep[e]), "at_452s_sync_mean": best_sync(period(equal + e * z), t0)[0].mean(),
        "formula_rms_at_452s": formula(t0 / period(equal) * e / (2 * equal), t0 / period(equal))}
v1, t1 = keep[.001]
OUT["error"]["1mm"]["moved_5s_range"] = 100 * half_range((np.abs(t1 - t0) > 5).mean(), M)
write_csv(RES / "by_error.csv", ["error", "sync_mean", "moved_5s_pct", "time_low10", "time_mid", "time_high10", "over_line_pct", "sync_mean_near_452s", "formula_rms_at_452s"],
          [[k, d["sync_mean"], d["moved_5s_pct"], *d["time_low10_mid_high10"], d["over_line_pct"], d["at_452s_sync_mean"], d["formula_rms_at_452s"]] for k, d in OUT["error"].items()])
re = [tell(*peak(equal + .001 * scene_rng(4163, r).standard_normal((M, 12)))) for r in range(1, 6)]
OUT["remake_1mm"] = {k: [min(r[k] for r in re), max(r[k] for r in re)] for k in ("sync_mean", "moved_5s_pct", "over_line_pct")}
OUT["remake_1mm"]["time_mid"] = [f(r["time_low10_mid_high10"][1] for r in re) for f in (min, max)]
OUT["more_rows_5000_1mm"] = tell(*peak(equal + .001 * np.random.default_rng([4163, 9]).standard_normal((5000, 12))))
# でたらめな12個の長さ（同じ範囲）でも、10分の最大はどこまで上がるか
OUT["random_lengths_same_range"] = tell(*peak(np.random.default_rng([4163, 2]).uniform(base[-1], base[0], (M, 12))))
OUT["step_check_1mm"] = {str(d): tell(*peak(equal + .001 * z[:300], dt=d)) for d in (.05, .025)}

# 別の作り
def pair_peak(L, dt=.05):
    L = np.atleast_2d(L); per = period(L); hi = np.zeros(len(L)); at = np.zeros(len(L))
    for i in range(int(round((LAST - FIRST) / dt)) + 1):
        t = FIRST + dt * i; s = pair_sync(per, t); m = s > hi + 1e-12; hi[m] = s[m]; at[m] = t
    return hi, at
v, t = pair_peak(equal); OUT["other_way_no_error"] = [t[0], v[0]]
g = np.random.Generator(np.random.MT19937(416397)); OUT["other_way_1000rows_1mm"] = tell(*pair_peak(equal + .001 * g.standard_normal((M, 12))))

# でたらめな12個（進み具合がどこも同じ割合）を、60秒の前後1.5秒で見た高さ
ph = np.random.default_rng([4163, 3]).random((20000, 12)); OUT["random12_mean"] = best_sync(period(base), start=ph * period(base))[0].mean()

# 図1：ぶれなしの10分
tt = FIRST + .025 * np.arange(len(x)); fig, ax = plt.subplots(figsize=(9, 4.3))
ax.plot(tt, x, color=ORANGE, lw=.7); ax.axhline(LINE, color=INK, ls="--", lw=1); ax.text(604, LINE + .01, "0.9の線", ha="right", va="bottom", fontsize=9)
ax.axhline(OUT["random12_mean"], color=GRAY, lw=1.2)
ax.plot([t0], [top], "o", color=ORANGE, mec=INK, ms=8); ax.annotate(f"{round_half_up(t0, 1)}秒・{round_half_up(top, 2)}", (t0, top), (t0 - 8, top + .09), ha="right", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
ax.set_ylim(0, 1); ax.set_xlim(0, 606); ax.set_xlabel("放してからの秒"); ax.set_ylabel("そろい具合")
ax.set_title("等しい間隔の列は、10分の間に0.65までしか上がらない\n（灰色の線0.33は、でたらめな12個の高さ）", fontsize=12)
save(fig, "a4163_ten_minutes.png", SOURCE)
write_csv(DATA / "ten_minutes_each_second.csv", ["second", "best_sync_in_second"], [[s, x[int((s - 10) * 40):int((s - 9) * 40)].max()] for s in range(10, 600)])

# 図2：ぶれた列の、いちばんそろう時刻
edges = np.arange(10, 601, 29.5); fig, axs = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
hh = []
for ax, e, c in zip(axs, (.0001, .001), (LIGHT, BLUE)):
    h = np.histogram(keep[e][1], edges)[0] / M * 100; hh.append(h); ax.bar(edges[:-1], h, width=29.5, align="edge", color=c, edgecolor="white")
    ax.axvline(t0, color=ORANGE, lw=2); ax.set_ylabel("列の割合（%）"); ax.set_ylim(0, h.max() * 1.25)
    mv = OUT["error"][f"{e * 1000:g}mm"]["moved_5s_pct"]
    ax.text(.01, .96, f"ぶれ{e * 1000:g}mm：5秒より動いた列は{round_half_up(mv, 1)}%", transform=ax.transAxes, va="top")
axs[0].text(t0 + 5, axs[0].get_ylim()[1] * .8, f"ぶれなし\n{round_half_up(t0, 1)}秒", fontsize=9, color=INK, va="top", ha="left") if hh[0][15:18].max() < 30 else axs[0].text(t0 + 35, axs[0].get_ylim()[1] * .8, f"ぶれなし\n{round_half_up(t0, 1)}秒", fontsize=9, color=INK, va="top")
axs[1].set_xlabel("10分の間でいちばんそろった時刻（放してからの秒）"); axs[1].set_xlim(0, 606)
axs[0].set_title("1mmぶれると、いちばんそろう時刻は10分の全体に散る")
save(fig, "a4163_time_moves.png", SOURCE)
write_csv(DATA / "time_hist.csv", ["from_s", "to_s", "pct_error_0.1mm", "pct_error_1mm"], [[edges[i], edges[i + 1], hh[0][i], hh[1][i]] for i in range(20)])

# 図3：ぶれごとの、時刻と高さ
es = list(keep); fig, axs = plt.subplots(1, 2, figsize=(9, 4)); px = np.arange(len(es)); lab = [f"{e * 1000:g}" for e in es]
axs[0].bar(px, [OUT["error"][f"{e * 1000:g}mm"]["moved_5s_pct"] for e in es], color=[PURPLE if e == .002 else BLUE if e == .001 else LIGHT for e in es], width=.7)
for i, e in enumerate(es): axs[0].text(i, OUT["error"][f"{e * 1000:g}mm"]["moved_5s_pct"] + 1.5, f"{round_half_up(OUT['error'][f'{e * 1000:g}mm']['moved_5s_pct'], 1)}", ha="center", fontsize=9)
axs[0].set_ylim(0, 110); axs[0].set_title("時刻が5秒より動いた列（%）", fontsize=11)
m = [keep[e][0].mean() for e in es]; ql = [np.quantile(keep[e][0], .1) for e in es]; qh = [np.quantile(keep[e][0], .9) for e in es]
axs[1].vlines(px, ql, qh, color=INK, lw=1); axs[1].scatter(px, m, color=[PURPLE if e == .002 else BLUE if e == .001 else LIGHT for e in es], s=60, zorder=3, edgecolor=INK, lw=.5)
axs[1].axhline(top, color=ORANGE, lw=1.5); axs[1].text(6.4, .53, "横の太い線は、ぶれなしの0.65", ha="right", va="top", fontsize=9); axs[1].axhline(LINE, color=INK, ls="--", lw=1); axs[1].text(6.4, LINE + .01, "0.9の線", ha="right", fontsize=9)
axs[1].set_ylim(0, 1); axs[1].set_title("10分の最大のそろい具合（縦線は下1割〜上1割）", fontsize=11)
for ax in axs: ax.set_xticks(px, lab); ax.set_xlabel("長さのぶれ（標準偏差、mm）")
fig.suptitle("時刻は小さなぶれで動くのに、高さはあまり動かない", fontsize=13); fig.tight_layout()
save(fig, "a4163_time_and_height.png", SOURCE)

(RES / "a4163_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
