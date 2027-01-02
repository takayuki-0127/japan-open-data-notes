"""3986：最初の1輪・1割の日・5割の日で2つの年の早い遅いを決めると、林の平均の日と逆になる組の割合"""
import csv, json
from common import *

NO = 3986
MARKS = ("最初の1輪", "1割の日", "5割の日")
COLORS = (ORANGE, PURPLE, BLUE)
YEAR_SD = 3.0      # その年の日の標準偏差（日）
WATCH = 10         # 手帳に書く人が見る木の数
SRC = f"作成者が置いた架空の花の咲く林（記事{NO}、場の乱数の種{FIELD_SEED}・場面の乱数の種{NO}）"
def mean_ci(x):
    x = np.asarray(x, dtype=float).ravel()
    return {"mean": float(x.mean()), "ci": 1.96 * float(x.std(ddof=1)) / sqrt(x.size)}


def pct_ci(b):
    b = np.asarray(b, dtype=float).ravel()
    return {"mean": 100 * float(b.mean()), "ci": 196 * float(b.std(ddof=1)) / sqrt(b.size)}


def tidy(v):
    """書き出す前に、小数を四捨五入で4桁にそろえる"""
    if isinstance(v, dict): return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    if isinstance(v, np.integer): return int(v)
    return v


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def finish(out):
    out = tidy(out)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False, indent=1)
    print("共通の場の確かめ", out["field_check"]["all_equal"])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def seen(rng, pairs, n=WATCH, flowers=FLOWERS, year_sd=YEAR_SD, own=0., tree_sd=TREE_SD, stretch=0.):
    """2つの年の組。林200本のうち先頭 n 本の花だけを見る。
    返り値：林の平均の日（組, 2）、見た花の最初・1割・5割の日（組, 2, 3）。own＝木のずれのうち毎年同じ分"""
    true, mark = np.empty((pairs, 2)), np.empty((pairs, 2, 3))
    for p in range(pairs):
        fix = tree_sd * sqrt(own) * rng.standard_normal(TREES)
        for y in range(2):
            day = year_sd * rng.standard_normal(); w = np.exp(stretch * rng.standard_normal()) if stretch else 1.
            tree = fix + tree_sd * w * sqrt(1 - own) * rng.standard_normal(TREES)
            x = (tree[:n, None] + FLOWER_SD * rng.standard_normal((n, flowers))).ravel(); m = x.size
            k = (0, -(-m // 10) - 1, -(-m // 2) - 1); q = np.partition(x, k)
            true[p, y] = day + tree.mean(); mark[p, y] = day + q[list(k)]
    return true, mark


def reversed_pairs(true, x):
    return wrong_order(true[:, 0], true[:, 1], x[:, 0], x[:, 1])


def three(t, m):
    return [pct_ci(reversed_pairs(t, m[:, :, j])) for j in range(3)]


def steps(t, m):
    r = [reversed_pairs(t, m[:, :, j]).astype(float) for j in range(3)]
    return {"first_minus_tenth": pct_ci(r[0] - r[1]), "tenth_minus_half": pct_ci(r[1] - r[2])}


def main():
    out = {"field_check": field()}
    # ---- 主な値：2万組 ----
    t, m = seen(np.random.default_rng(NO), 20000); rows = []; near = abs(t[:, 0] - t[:, 1])
    for j, nm in enumerate(MARKS):
        rev = reversed_pairs(t, m[:, :, j]); e = m[:, :, j] - t; se = float(e.std()); w = np.floor(m[:, :, j])
        rows.append({"mark": nm, "reversed": pct_ci(rev), "error_sd": se, "error_mean": e.mean(), "formula": 100 / np.pi * np.arctan(se / np.sqrt(t.var())),
                     "gap_under1": 100 * rev[near < 1].mean(), "gap_1to3": 100 * rev[(near >= 1) & (near < 3)].mean(), "gap_over3": 100 * rev[near >= 3].mean(),
                     "by_day_reversed": 100 * reversed_pairs(t, w).mean(), "by_day_same": 100 * (w[:, 0] == w[:, 1]).mean()})
    out["main"] = rows; out["steps"] = steps(t, m)
    out["pairs_by_gap_pct"] = [100 * float(((near >= a) & (near < b)).mean()) for a, b in ((0, 1), (1, 3), (3, 999))]
    r3 = np.array([reversed_pairs(t, m[:, :, j]) for j in range(3)])
    out["agree"] = {"all_three_right": 100 * (~r3).all(0).mean(), "all_three_wrong": 100 * r3.all(0).mean(), "first_wrong_half_right": 100 * (r3[0] & ~r3[2]).mean(), "first_right_half_wrong": 100 * (~r3[0] & r3[2]).mean()}
    a = np.array([[v["mean"] for v in three(*seen(np.random.default_rng([NO * 100 + i, 1]), 8000))] for i in range(1, 6)])
    out["remake"] = {"low": a.min(0), "high": a.max(0)}
    # ---- 花の日を全部引いて並べる別の作り ----
    r = np.random.default_rng([NO, 77]); w = []
    for _ in range(5000):
        q = []
        for y in range(2):
            x = YEAR_SD * r.standard_normal() + one_year(r); v = np.sort(x[:WATCH].ravel()); q.append((x.mean(), v[0], v[499], v[2499]))
        w.append([(q[0][0] < q[1][0]) != (q[0][j] < q[1][j]) for j in (1, 2, 3)])
    out["all_flowers"] = {"pairs": 5000, "reversed": [pct_ci(np.array(w)[:, j]) for j in range(3)]}
    # ---- 置き方を変えた値 ----
    var = []
    for nm, k in (("年のずれ2日", dict(year_sd=2.)), ("年のずれ5日", dict(year_sd=5.)), ("木のくせが半分続く", dict(own=.5)), ("木のくせが9割続く", dict(own=.9)),
                  ("木のずれの幅も年で3割ほど変わる", dict(stretch=.3)), ("見る木50本", dict(n=50, pairs=2000)), ("見る木200本（1本50輪）", dict(n=200, flowers=50, pairs=2000)),
                  ("1本50輪", dict(flowers=50)), ("木のずれ1.5日", dict(tree_sd=1.5)), ("木のずれ5日", dict(tree_sd=5.))):
        k = {"pairs": 4000, **k}; v = three(*seen(np.random.default_rng([NO, 2]), **k))
        var.append({"setting": nm, "pairs": k["pairs"], "first": v[0]["mean"], "tenth": v[1]["mean"], "half": v[2]["mean"]})
    out["settings"] = var
    # ---- 見る木の数 ----
    trees = []
    for n, pairs in ((3, 20000), (20, 20000), (50, 20000)):
        q = seen(np.random.default_rng([NO, 3, n]), pairs, n=n)
        trees.append({"trees": n, "pairs": pairs, "reversed": three(*q), "steps": steps(*q), "error_sd": [(q[1][:, :, j] - q[0]).std() for j in range(3)]})
    trees.insert(1, {"trees": 10, "pairs": 20000, "reversed": [v["reversed"] for v in rows], "steps": out["steps"], "error_sd": [v["error_sd"] for v in rows]})
    out["by_trees"] = trees
    finish(out)
    write_csv(RES / "main.csv", [{**{k: v for k, v in r.items() if k != "reversed"}, "reversed": r["reversed"]["mean"], "ci": r["reversed"]["ci"]} for r in rows])
    write_csv(RES / "settings.csv", var)
    write_csv(DATA / "pairs_first2000.csv", [{"pair": i + 1, "true_gap": t[i, 1] - t[i, 0], "first_gap": m[i, 1, 0] - m[i, 0, 0], "tenth_gap": m[i, 1, 1] - m[i, 0, 1], "half_gap": m[i, 1, 2] - m[i, 0, 2]} for i in range(2000)])

    # ---- 図1：組ごとの本当の差と、決め方で見た差 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharex=True, sharey=True); K = 1000
    for j, ax in enumerate(axes):
        a, b = t[:K, 1] - t[:K, 0], m[:K, 1, j] - m[:K, 0, j]; bad = a * b < 0
        ax.scatter(a[~bad], b[~bad], s=5, color=LIGHT, label="前後が合った組"); ax.scatter(a[bad], b[bad], s=8, color=COLORS[j], label="逆になった組")
        ax.axhline(0, color=INK, lw=.8); ax.axvline(0, color=INK, lw=.8); ax.set_xlim(-15, 15); ax.set_ylim(-17, 17); ax.set_xticks(range(-10, 11, 5))
        ax.set_title(f"{MARKS[j]}：逆は{round_half_up(rows[j]['reversed']['mean'], 1)}%", fontsize=12); ax.set_xlabel("林の平均の日の差（日）"); ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    axes[0].set_ylabel("決め方で見た日の差（日）"); fig.tight_layout()
    save(fig, "a3986_gap_scatter.png", SRC + "。点は始めの1,000組、割合は2万組")

    # ---- 図2：外れの広がり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); bins = np.arange(-6, 6.01, .25)
    for j in range(3):
        e = (m[:, :, j] - t).ravel(); h, _ = np.histogram(e - e.mean(), bins); ax.plot((bins[:-1] + bins[1:]) / 2, 100 * h / e.size, color=COLORS[j], lw=2.3, label=f"{MARKS[j]}（標準偏差{round_half_up(rows[j]['error_sd'], 2)}日）")
    ax.set_ylim(0, None); ax.set_xlabel("決め方の日 − 林の平均の日（いつものずれを引いた残り、日）"); ax.set_ylabel("年の割合（%、4分の1日ごと）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("いつもの早さを引いても、最初の1輪がいちばん大きく外れる（見る木10本）", fontsize=12); save(fig, "a3986_error_spread.png", SRC + "。4万年分。見る木は10本")

    # ---- 図3：見る木の数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); xs = np.arange(len(trees))
    for j in range(3):
        v = [q["reversed"][j]["mean"] for q in trees]; ax.bar(xs + (j - 1) * .27, v, width=.25, color=COLORS[j], label=MARKS[j])
        ax.errorbar(xs + (j - 1) * .27, v, yerr=[q["reversed"][j]["ci"] for q in trees], fmt="none", ecolor=INK, lw=1)
        for a, b in zip(xs, v): ax.text(a + (j - 1) * .27, b + .8, f"{round_half_up(b, 1):.1f}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{q['trees']}本" + ("（主な場）" if q["trees"] == 10 else "") for q in trees]); ax.set_xlabel("見る木の数（1本500輪）"); ax.set_ylabel("前後が逆になる組（%）")
    ax.set_ylim(0, 30); ax.legend(frameon=False, fontsize=9.5); ax.set_title("見る木を増やすと、1割の日・5割の日の逆は大きく減る", fontsize=12)
    save(fig, "a3986_by_trees.png", SRC + "。2万組ずつ。黒い線は±1.96×標準誤差")


if __name__ == "__main__":
    main()
