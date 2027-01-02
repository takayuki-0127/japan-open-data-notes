"""記事4162：長さが1mmぶれた列を60秒ごとに10回見て、どこまで下がって止まり、前の回よりそろう回が何回あるかを数える"""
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
SOURCE = "出典：作成者が置いた架空のデータ（記事4162）。12個の振り子の列、長さのぶれは標準偏差1mm、8,000列"
M = 8000
ROUNDS = 10


def look(x, e=.001, rounds=ROUNDS, half=WINDOW, step=STEP):
    """60秒ごとに rounds 回見た、いちばんよいそろい具合（列×回）"""
    per = period(base + e * x)
    return np.stack([best_sync(per, 60. * k, half, step)[0] for k in range(1, rounds + 1)], 1)


def tell(a):
    up = a[:, 1:] > a[:, :-1]; n = len(a)
    return {"mean_by_round": a.mean(0), "up_count_mean": up.sum(1).mean(), "up_count_range": 1.96 * up.sum(1).std() / np.sqrt(n),
            "up_pct_by_round": 100 * up.mean(0), "first3_keep_falling_pct": pct(~up[:, 0] & ~up[:, 1]),
            "later_better_than_first_pct": pct(a[:, 1:].max(1) > a[:, 0]), "later_over_line_pct": pct((a[:, 1:] >= LINE).any(1)),
            "first_over_line_pct": pct(a[:, 0] >= LINE), "best_of_4_to_last_mean": a[:, 3:].max(1).mean()}


z = scene_rng(4162).standard_normal((M, 12)); a = look(z); main = tell(a); OUT["main"] = main
up = a[:, 1:] > a[:, :-1]
OUT["up_count_share_pct"] = 100 * np.bincount(up.sum(1), minlength=10) / M
OUT["round_over_half_pct"] = {str(k + 1): pct(a[:, k] >= .5) for k in range(ROUNDS)}
better = np.flatnonzero(a[:, 1:].max(1) > a[:, 0])
OUT["later_better_rows"] = {"rows": len(better), "first_mean": a[better, 0].mean(), "first_max": a[better, 0].max()}
# 前の回よりよくそろった回は、どのくらいの高さか（4回目から後）
late_up = a[:, 3:][up[:, 2:]]
OUT["height_of_up_rounds_4_to_10"] = {"mean": late_up.mean(), "over_0.5_pct": pct(late_up >= .5), "over_0.84_pct": pct(late_up >= .84), "rounds": late_up.size}

# 作り直し5通りと、列を増やした値
re = [tell(look(scene_rng(4162, r).standard_normal((M, 12)))) for r in range(1, 6)]
OUT["remake"] = {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in ("up_count_mean", "first3_keep_falling_pct", "later_better_than_first_pct", "later_over_line_pct", "best_of_4_to_last_mean")}
OUT["remake"]["mean_by_round"] = [[min(x["mean_by_round"][k] for x in re), max(x["mean_by_round"][k] for x in re)] for k in range(ROUNDS)]
g = np.random.default_rng([4162, 9]); big = tell(np.concatenate([look(g.standard_normal((M, 12))) for _ in range(5)]))
OUT["more_rows_40000"] = big

# 決まりを変える
u = scene_rng(4162).uniform(-np.sqrt(3), np.sqrt(3), (M, 12))
cases = {"主な場（1mm、前後1.5秒）": a, "ぶれ0.5mm": look(z, .0005), "ぶれ2mm": look(z, .002), "ぶれの形を平らにする": look(u),
         "前後0.5秒を見る": look(z, half=.5), "前後3秒を見る": look(z, half=3.)}
head = ["rule", "up_count_mean_of_9"] + [f"mean_round{k}" for k in range(1, 11)] + ["later_better_than_first_pct"]
rows = []
for name, x in cases.items():
    t = tell(x); rows.append([name, t["up_count_mean"], *t["mean_by_round"], t["later_better_than_first_pct"]])
write_csv(RES / "by_rule.csv", head, rows); OUT["by_rule"] = {r[0]: r[1:] for r in rows}
long = look(z[:4000], rounds=30); t = tell(long)
OUT["30rounds_4000rows"] = {"mean_rounds_6_to_30_min_max": [t["mean_by_round"][5:].min(), t["mean_by_round"][5:].max()],
                            "later_better_than_first_pct": t["later_better_than_first_pct"], "up_count_mean_of_29": t["up_count_mean"],
                            "up_pct_rounds_7_to_30_min_max": [t["up_pct_by_round"][5:].min(), t["up_pct_by_round"][5:].max()]}
half60 = best_sync(period(base + .002 * z))[0]
OUT["60s_2mm_vs_120s_1mm"] = [half60.mean(), a[:, 1].mean()]
# でたらめな12個（進み具合がどこも同じ割合）を、同じ見方で見た高さ
ph = np.random.default_rng([4162, 2]).random((20000, 12)); rnd = best_sync(period(base), start=ph * period(base))[0]
OUT["random12_mean"] = rnd.mean()

# 式と確かめ
OUT["formula_rms_exact"] = [formula(COUNTS * k * .001 / (2 * base)) for k in range(1, 11)]
OUT["counted_rms_exact"] = [np.sqrt((sync_at(period(base + .001 * z), 60. * k) ** 2).mean()) for k in range(1, 11)]
OUT["step_check_4000rows"] = {str(s): tell(look(z[:4000], step=s))["up_count_mean"] for s in (.02, .01)}
g = np.random.Generator(np.random.MT19937(416297)); per = period(base + .001 * g.standard_normal((M, 12)))
o = tell(np.stack([pair_best(per, 60. * k) for k in range(1, 11)], 1))
OUT["other_way_8000rows"] = {k: o[k] for k in ("mean_by_round", "up_count_mean", "later_better_than_first_pct")}
OUT["other_way_same_rows_max_gap"] = max(np.abs(pair_best(period(base + .001 * z[:1000]), 60. * k, step=STEP) - a[:1000, k - 1]).max() for k in (1, 5, 10))

# 図1：回ごとの平均
x = np.arange(1, 11); q = np.quantile(a, [.1, .9], axis=0)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.vlines(x, q[0], q[1], color=INK, lw=1); ax.plot(x, a.mean(0), color=BLUE, marker="o", lw=2, zorder=3)
ax.axhline(OUT["random12_mean"], color=GRAY, lw=1.2); ax.text(.7, .315, "でたらめな12個の高さ", color=INK, va="top", fontsize=9)
for k in (1, 2, 3, 4, 10): ax.text(k + .12, a[:, k - 1].mean() + .02, f"{round_half_up(a[:, k - 1].mean(), 2):.2f}", color=BLUE, va="bottom")
ax.set_xticks(x, [f"{k}回目\n{60 * k}秒" for k in x], fontsize=9); ax.set_ylim(0, 1); ax.set_xlim(.6, 10.75); ax.set_ylabel("60秒ごとのそろい具合")
ax.set_title("4回目ごろから、でたらめな12個の高さで止まる（縦線は下1割〜上1割）", fontsize=12)
save(fig, "a4162_mean_by_round.png", SOURCE)
write_csv(DATA / "by_round.csv", ["round", "mean", "low10", "high10", "up_from_previous_pct", "formula_rms_exact"],
          [[k, a[:, k - 1].mean(), q[0][k - 1], q[1][k - 1], "" if k == 1 else main["up_pct_by_round"][k - 2], OUT["formula_rms_exact"][k - 1]] for k in range(1, 11)])

# 図2：前の回よりそろう回の数
sh = OUT["up_count_share_pct"]; fig, ax = plt.subplots(figsize=(8, 4.2))
b = ax.bar(range(10), sh, color=BLUE, width=.7)
for i, v in enumerate(sh):
    if v > 0: ax.text(i, v + .7, f"{round_half_up(v, 1)}%", ha="center", fontsize=9)
ax.axvline(main["up_count_mean"], color=INK, ls="--", lw=1); ax.text(main["up_count_mean"] + .5, sh.max() * 1.13, f"平均{round_half_up(main['up_count_mean'], 1)}回", va="top", fontsize=10)
ax.set_xticks(range(10)); ax.set_ylim(0, sh.max() * 1.18); ax.set_xlabel("前の回よりよくそろった回の数（2〜10回目の9回のうち）"); ax.set_ylabel("列の割合（%）")
ax.set_title("ほとんどの列で、途中の何回かは前よりそろって見える")
save(fig, "a4162_up_count.png", SOURCE)
write_csv(DATA / "up_count.csv", ["up_count", "pct_of_rows"], [[i, v] for i, v in enumerate(sh)])

# 図3：平均に近い列を1つ、600秒まで
near = np.abs(a - a.mean(0)).mean(1); ok = np.flatnonzero(up.sum(1) == 3); k = int(ok[near[ok].argmin()])
tt = np.arange(0, 606.01, .1); s = sync_table(period(base + .001 * z[k]), 0., .1, len(tt))[0]
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.plot(tt, s, color=LIGHT, lw=.8)
ax.plot(60 * x, a[k], color=BLUE, marker="o", lw=0, ms=7, zorder=3)
for i in range(10): ax.text(60 * (i + 1), a[k, i] + .035, f"{round_half_up(a[k, i], 2):.2f}", ha="center", fontsize=9, color=INK, bbox=dict(fc="white", ec="none", pad=.6, alpha=.8))
ax.axhline(OUT["random12_mean"], color=GRAY, lw=1.2)
ax.set_xticks(60 * np.arange(11)); ax.set_ylim(0, 1.08); ax.set_xlim(0, 612); ax.set_xlabel("放してからの秒"); ax.set_ylabel("そろい具合")
ax.set_title("1つの列の10分。丸は60秒ごとのいちばんよい値、灰色の線はでたらめな12個の高さ\n（前よりよい回がちょうど3回の列のうち、10回とも平均に近い1列）", fontsize=11)
save(fig, "a4162_one_row.png", SOURCE)
write_csv(DATA / "one_row.csv", ["round", "best_sync"], [[i + 1, a[k, i]] for i in range(10)])

(RES / "a4162_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
