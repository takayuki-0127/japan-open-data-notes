"""3985：咲く日が違う2種類の木を半分ずつ植えた林の、いちばん開いた割合と3割以上の日数"""
import csv, json
from common import *

NO = 3985
SEPS = (0, 4, 8, 12)
LINE = 0.3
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


def late(x, sep, share=0.5):
    """林のうしろの share の木を sep 日だけ遅くする"""
    y = x.copy()
    if sep: y[int(TREES * (1 - share)):] += sep
    return y


def curves(rng, years, sep=0., share=0.5, life=LIFE, step=STEP, **k):
    return np.array([open_share(late(one_year(rng, **k), sep, share), life, step) for _ in range(years)])


def days(c, line=LINE, step=STEP):
    return (c >= line).sum(1) * step


def split(c, line=LINE):
    """線以上の時がひと続きでなく、2つ以上に分かれた年"""
    return np.array([(np.diff(np.concatenate([[0], (r >= line).astype(int)])) == 1).sum() > 1 for r in c])


def four(rng, years, **k):
    o = [curves(rng, years, sep=s, **k) for s in SEPS]
    st = k.get("step", STEP)
    return [100 * c.max(1).mean() for c in o], [days(c, step=st).mean() for c in o]



def smooth(tree_sd, sep):
    """乱数を使わない計算：木と花が限りなく多い林の、いちばん開いた割合（%）と、線ごとの日数"""
    s = np.hypot(tree_sd, FLOWER_SD); t = np.arange(-25, 45, .001); f = lambda t: below(t / s) - below((t - LIFE) / s)
    y = (f(t) + f(t - sep)) / 2
    return {"tree_sd": tree_sd, "sep": sep, "peak": 100 * float(y.max()), **{f"days{round(100 * q)}": float((y >= q).sum() * .001) for q in (.2, .3, .4)}}


def main():
    out = {"field_check": field()}
    t = times()
    # ---- 主な値：400年ずつ ----
    rng = np.random.default_rng(NO); C = {s: curves(rng, 400, sep=s) for s in SEPS}; rows = []
    for s in SEPS:
        c = C[s]; rows.append({"sep": s, "peak": mean_ci(100 * c.max(1)), "days30": mean_ci(days(c)), "split_pct": pct_ci(split(c)),
                               "days20": days(c, .2).mean(), "days40": days(c, .4).mean(), "days50": days(c, .5).mean()})
    out["main"] = rows
    r5 = [four(np.random.default_rng([NO * 100 + i, 1]), 200) for i in range(1, 6)]
    out["remake"] = {k: {"low": np.min([r[j] for r in r5], 0), "high": np.max([r[j] for r in r5], 0)} for j, k in enumerate(("peak", "days30"))}
    out["more_years"] = [{"sep": s, "years": 1500, "peak": mean_ci(100 * c.max(1)), "days30": mean_ci(days(c)), "days40": days(c, .4).mean(), "years_reach40_pct": 100 * (c.max(1) >= .4).mean()}
                         for s in SEPS for c in [curves(np.random.default_rng([398501, 9]), 1500, sep=s)]]
    # ---- 同じ木のずれのまま、遅くする日数だけを変えて比べる ----
    grid = list(range(0, 17)); by = []; pair = []
    for sd in (1.5, 3., 5.):
        r = np.random.default_rng([NO, 6]); d = np.empty((300, len(grid))); p = np.empty_like(d); g3 = np.empty_like(d)
        for y in range(300):
            x = one_year(r, tree_sd=sd)
            for j, s in enumerate(grid):
                c = open_share(late(x, s)); d[y, j] = (c >= LINE).sum() * STEP; p[y, j] = 100 * c.max()
        for j, s in enumerate(grid): by.append({"tree_sd": sd, "sep": s, "peak": p[:, j].mean(), "days30": d[:, j].mean()})
        for s in SEPS[1:]: pair.append({"tree_sd": sd, "sep": s, "days_change": mean_ci(d[:, s] - d[:, 0]), "peak_change": mean_ci(p[:, s] - p[:, 0])})
    out["same_trees_change"] = pair
    out["longest"] = [max((b for b in by if b["tree_sd"] == sd), key=lambda b: b["days30"]) for sd in (1.5, 3., 5.)]
    # ---- 置き方を変えた値 ----
    var = []
    def add(name, seed, years=150, **k):
        a, b = four(np.random.default_rng([NO, seed]), years, **k)
        var.append({"setting": name, **{f"days30_sep{s}": v for s, v in zip(SEPS, b)}, **{f"peak_sep{s}": v for s, v in zip(SEPS, a)}})
    for sd in (1.5, 2., 4., 5.): add(f"木のずれ{sd:g}日", 2, tree_sd=sd)
    for sh, nm in ((.2, "遅い木が2割"), (.3, "遅い木が3割")): add(nm, 3, share=sh)
    for L in (4, 10): add(f"もつ日数{L}日", 4, life=L)
    for st, nm in ((.5, "刻み 半日"), (.25, "刻み 4分の1日"), (.125, "刻み 8分の1日")): add(nm, 5, years=100, step=st)
    out["settings"] = var
    # ---- 合わせた林がいちばん開いた時に、早い木・遅い木はそれぞれ何割開いているか ----
    r = np.random.default_rng([NO, 7]); part = []; pick = {}
    for s in SEPS[1:]:
        e = []
        for y in range(400):
            x = late(one_year(r), s); a, b = open_share(x[:TREES // 2]), open_share(x[TREES // 2:]); c = open_share(x); i = int(c.argmax())
            e.append((100 * a[i], 100 * b[i], 100 * a.max(), 100 * b.max(), t[i], (c >= LINE).sum() * STEP, 100 * c.max()))
        e = np.array(e); near = np.minimum(e[:, 0], e[:, 1])
        part.append({"sep": s, "early_open": mean_ci(e[:, 0]), "late_open": mean_ci(e[:, 1]), "early_own_peak": e[:, 2].mean(), "late_own_peak": e[:, 3].mean(),
                     "less_open_kind": near.mean(), "more_open_kind": np.maximum(e[:, 0], e[:, 1]).mean(), "best_on_early_side_pct": 100 * (e[:, 0] > e[:, 1]).mean()})
    out["each_kind"] = part
    out["smooth"] = [smooth(sd, s) for sd in (1.5, 3., 5.) for s in SEPS]
    finish(out)
    write_csv(RES / "settings.csv", var); write_csv(DATA / "by_gap.csv", by)
    write_csv(RES / "main.csv", [{"sep": r["sep"], "peak_pct": r["peak"]["mean"], "peak_ci": r["peak"]["ci"], "days20": r["days20"], "days30": r["days30"]["mean"],
                                  "days30_ci": r["days30"]["ci"], "days40": r["days40"], "days50": r["days50"], "split_pct": r["split_pct"]["mean"]} for r in rows])

    # ---- 図1：1年の開き方。平均に近い年を1つ選ぶ ----
    r = np.random.default_rng([NO, 8]); X = [one_year(r) for _ in range(60)]
    z = np.array([[v for s in SEPS for c in [open_share(late(x, s))] for v in (100 * c.max() / 5, (c >= LINE).sum() * STEP)] for x in X])
    goal = np.array([v for q in rows for v in (q["peak"]["mean"] / 5, q["days30"]["mean"])]); k = int(((z - goal) ** 2).sum(1).argmin()); x = X[k]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True); cv = []
    for ax, s in zip(axes.ravel(), SEPS):
        w = late(x, s); a, b, c = (100 * open_share(v) for v in (w[:TREES // 2], w[TREES // 2:], w)); cv.append(c)
        ax.plot(t, a, color=LIGHT, lw=2, label="前の半分の木（早い木）"); ax.plot(t, b, color=ORANGE, lw=1.6, label="うしろの半分の木（遅い木）")
        ax.plot(t, c, color=BLUE, lw=2.6, label="林ぜんぶ"); ax.axhline(30, color=GRAY, lw=1, ls="--", label="3割の線")
        ax.set_title("1種類（差なし）" if s == 0 else f"2種類の差 {s}日", fontsize=12)
        ax.text(0.98, 0.93, f"最大 {round_half_up(c.max(), 1)}%\n3割以上 {(c >= 30).sum() * STEP:g}日", transform=ax.transAxes, ha="right", va="top", fontsize=9.5)
        ax.set_xlim(-12, 30); ax.set_ylim(0, 100)
    for ax in axes[:, 0]: ax.set_ylabel("開いている花の割合（%）")
    for ax in axes[1]: ax.set_xlabel("早い木の、その年の日からの日数")
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("差が開くと山は低くなり、12日では谷ができる（木のずれ3日の1年）", y=1.0); fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "a3985_one_year.png", SRC + "。60年から、4つの差の値が平均にいちばん近い年を選んだ")
    write_csv(DATA / "one_year_curves.csv", [{"day": float(d), **{f"sep{s}": cv[j][i] for j, s in enumerate(SEPS)}} for i, d in enumerate(t) if -12 <= d <= 30])

    # ---- 図2：差と日数。木のずれで形が変わる ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, key, yl in ((axes[0], "days30", "3割以上開いていた日数（日）"), (axes[1], "peak", "いちばん開いた日の割合（%）")):
        for sd, col, ls, mk in ((1.5, GRAY, "--", "s"), (3., BLUE, "-", "o"), (5., GRAY, "-", "^")):
            ax.plot(grid, [b[key] for b in by if b["tree_sd"] == sd], color=col, ls=ls, marker=mk, ms=4, lw=2, label=f"木のずれ{sd:g}日" + ("（主な場）" if sd == 3 else ""))
        ax.set_ylim(0, None); ax.set_xlabel("2種類の木の、咲く日の差（日）"); ax.set_ylabel(yl); ax.set_xticks(range(0, 17, 4)); ax.legend(frameon=False, fontsize=9)
    axes[0].set_title("3割以上の日数は、ずれ5日の林では延びない", fontsize=11.5); axes[1].set_title("いちばん開いた割合は、3つとも下がる", fontsize=11.5)
    fig.tight_layout(); save(fig, "a3985_by_gap.png", SRC + "。300年の平均。同じ木のずれのまま、差だけを1日ずつ変えた")

    # ---- 図3：線の置き方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for key, nm, col, ls, mk in (("days20", "2割以上", GRAY, "--", "s"), ("days30", "3割以上（主な線）", BLUE, "-", "o"), ("days40", "4割以上", GRAY, "-", "^")):
        v = [r[key]["mean"] if key == "days30" else r[key] for r in rows]; ax.plot(SEPS, v, color=col, ls=ls, marker=mk, lw=2.3, label=nm)
        for a, b in zip(SEPS, v): ax.text(a, b + 0.6, f"{round_half_up(b, 1):.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(SEPS); ax.set_xticklabels(["1種類", "差4日", "差8日", "差12日"]); ax.set_ylabel("線以上だった日数（日）"); ax.set_ylim(0, 24)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("2割の線では延び続け、4割の線では短くなる（木のずれ3日）")
    save(fig, "a3985_by_line.png", SRC + "。400年の平均")


if __name__ == "__main__":
    main()
