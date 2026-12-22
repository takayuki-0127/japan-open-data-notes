"""記事3022：基準と関係のない木を351か所ずらして照らすと、いちばん高い相関はいくつになるか"""
import csv, json
from common import *

SRC = "作成者が置いた架空の場（乱数の種 3021）"
REMAKE = (302101, 302102, 302103)      # 場を作り直す確かめの種


def r4(v):
    return round_half_up(v, 4)


def band(x, k=100):
    """平均・幅の下・幅の上（k=100 なら%）"""
    return [r4(v) for v in mean_band(np.asarray(x, dtype=float) * k)]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def check(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


PLACES = (1, 10, 50, 100, 200, 351)


def formula(n, ks):
    """式：関係のない n 年分どうしの相関の広がり（(1−r²)の(n−4)÷2乗に比例）から、
    か所どうしが互いに関係しないと見たときの、k か所のいちばん高い相関の平均"""
    r = np.linspace(-1, 1, 200_001); d = (1 - r ** 2) ** ((n - 4) / 2); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c /= c[-1]
    return {k: float(1 - ((c[1:] ** k + c[:-1] ** k) / 2).sum() * (r[1] - r[0])) for k in ks}


def formula_below(n, share):
    """式：共有の強さが share の n 年分で、正しい位置の相関が v より低い割合を出す関数。
    相関の広がりは (1−相関²)の(n−4)÷2乗 × Σ1÷(cosh w − share×相関)の(n−1)乗 に比例（w は0から細かく足す）"""
    r = np.linspace(-1, 1, 4001); w = np.linspace(0, 12, 6001); ch = np.cosh(w); d = np.zeros(len(r))
    for i, x in enumerate(r):
        y = (ch - share * x) ** (1.0 - n); d[i] = (1 - x * x) ** ((n - 4) / 2) * (y.sum() - (y[0] + y[-1]) / 2)
    c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c /= c[-1]
    return lambda v: float(np.interp(v, r, c))


def one(f, n):
    c = corr_all(f["own"][0][:, :n], f["g"][:, :BASE]); p, top, _ = best(c); return c, p, top, float(c.std())


def times(top, sd):
    return [r4(v / sd) for v in mean_band(top)]


def main():
    f = make_field(); out = {"field_check": check(f)}; rows = []; ref = f["g"][:, :BASE]
    for n in (30, 50, 80, 120):
        c, p, top, sd = one(f, n); m = c.shape[1]; x, s = tree(f, n); d = corr_all(x, ref); t = d[np.arange(len(s)), s]
        b, tb, fm = band(top, 1), times(top, sd), formula(n, (m,))[m]
        rows.append({"years": n, "places": m, "one_place_sd": r4(sd), "formula_sd": r4(1 / np.sqrt(n - 1)), "best_mean": b[0], "best_lo": b[1], "best_hi": b[2],
                     "best_p5": r4(q_inv(top, .05)), "best_p95": r4(q_inv(top, .95)), "times": tb[0], "times_lo": tb[1], "times_hi": tb[2],
                     "formula_best_if_separate": r4(fm), "formula_times": r4(fm * np.sqrt(n - 1)), "related_true_corr": r4(t.mean())})
        if n == 50:
            keep = (c, p, top, sd, t, d.max(1))
    write(RES / "by_years.csv", rows); out["by_years"] = {str(r["years"]): r for r in rows}; out["main"] = out["by_years"]["50"]
    c, p, top, sd, t, dm = keep
    fk = formula(50, PLACES); by = []
    for k in PLACES:
        v = c[:, :k].max(1); b = band(v, 1)
        by.append({"places": k, "best_mean": b[0], "best_lo": b[1], "best_hi": b[2], "times": r4(v.mean() / sd), "times_lo": times(v, sd)[1], "times_hi": times(v, sd)[2],
                   "formula_best": r4(fk[k]), "formula_times": r4(fk[k] * 7)})
    write(RES / "by_places.csv", by); out["by_places"] = {str(r["places"]): r for r in by}
    out["compare_related"] = {"related_true_corr": band(t, 1), "related_true_p5_p95": [r4(q_inv(t, .05)), r4(q_inv(t, .95))],
                              "true_corr_below_unrelated_mean_pct": band(t < top.mean()), "unrelated_best_0.4_or_more_pct": band(top >= .4), "related_best_0.4_or_more_pct": band(dm >= .4)}
    low, zero = formula_below(50, .4), formula_below(50, 0.0)
    out["compare_related_formula"] = {"true_corr_below_unrelated_mean_pct": r4(low(fk[351]) * 100), "unrelated_best_0.4_or_more_pct": r4((1 - zero(.4) ** 351) * 100),
                                      "related_best_0.4_or_more_pct": r4((1 - low(.4) * zero(.4) ** 350) * 100)}
    third = np.histogram(p, [0, 117, 234, 351])[0]
    out["where_chosen_pct_first_mid_last_third"] = [r4(v / len(p) * 100) for v in third]
    out["example_run1"] = {"chosen_pos": int(p[0]) + 1, "corr_chosen": r4(top[0])}
    out["remake"] = {}
    for q in REMAKE:
        _, _, tp, s2 = one(make_field(q), 50); out["remake"][str(q)] = {"best_mean": r4(tp.mean()), "one_place_sd": r4(s2), "times": r4(tp.mean() / s2)}
    (RES / "a3022_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：1回目の全部の位置
    fig, ax = plt.subplots(figsize=(9, 4.4)); ax.plot(np.arange(351) + 1, c[0], color=GRAY, lw=1.1, label="それぞれの位置の相関")
    ax.axhline(0, color=INK, lw=.6)
    for z in (-sd, sd):
        ax.axhline(z, color=INK, ls=":", lw=1.1, label=f"1か所の振れ（±{r4(sd):.4f}）" if z > 0 else None)
    ax.plot(p[0] + 1, top[0], "v", color=ORANGE, ms=11, label=f"いちばん高い位置（{p[0] + 1}年目から、{r4(top[0]):.4f}）")
    ax.set(xlabel="基準の上の位置（木の1番目の輪を置く年）", ylabel="相関", ylim=(-.6, .75), title="関係のない木でも、351か所のどこかは高く出る（50年分）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3); save(fig, "a3022_one_run_positions.png", SRC + "。1回だけの例（1回目）")

    # 図2：いちばん高い相関と、関係のある木の正しい位置の相関
    e = np.round(np.arange(-.1, .8001, .02), 2); a, b = np.histogram(top, e)[0], np.histogram(t, e)[0]
    write(DATA / "corr_hist.csv", [{"from": r4(e[i]), "to": r4(e[i + 1]), "unrelated_best_runs": int(a[i]), "related_true_runs": int(b[i])} for i in range(len(a))])
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); w = e[:-1] + .01
    ax.bar(w, a / len(top) * 100, width=.02, color=ORANGE, alpha=.75, label=f"関係のない木：351か所でいちばん高い相関（平均{r4(top.mean()):.4f}）")
    ax.step(np.r_[e], np.r_[b, b[-1]] / len(t) * 100, where="post", color=BLUE, lw=2.2, label=f"関係のある木：正しい位置の相関（平均{r4(t.mean()):.4f}）")
    ax.set(xlabel="相関（0.02きざみ）", ylabel="回の割合（%）", xlim=(-.1, .8), ylim=(0, 24), title="平均はほぼ同じで、高さだけでは見分けにくい（50年分）")
    ax.legend(frameon=False, loc="upper left", fontsize=10); save(fig, "a3022_best_vs_true.png", SRC + "。10,000回、関係のある木の共有の強さは0.4")

    # 図3：見る所の数と倍率
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); i = np.arange(len(by))
    ax.bar(i, [r["times"] for r in by], width=.6, color=ORANGE, label="数えた値")
    ax.plot(i, [r["formula_times"] for r in by], "D", color=GRAY, mec=INK, ms=8, label="式の値（か所どうしが互いに関係しないと見たとき）")
    for j, r in enumerate(by):
        ax.plot([j, j], [r["times_lo"], r["times_hi"]], color=INK, lw=1.2); ax.text(j, max(r["times"], 0) + .13, f"{r['times']:.2f}倍".replace("-", "−"), ha="center", fontsize=10)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set(xticks=i, xticklabels=[f"{k}か所" for k in PLACES], xlabel="見る所の数", ylabel="いちばん高い相関÷1か所の振れ（倍）", ylim=(-.05, 3.7), title="見る所を増やすほど高く出るが、伸びはゆるくなる（50年分）")
    ax.legend(frameon=False, loc="upper left"); save(fig, "a3022_times_by_places.png", SRC)


if __name__ == "__main__":
    main()
