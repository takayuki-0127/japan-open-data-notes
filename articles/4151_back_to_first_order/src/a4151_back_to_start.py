"""4151 でたらめな動きで、始めの並びに初めて戻る行の散らばり（並びごとの割合を1行ずつ足し進める）"""
import csv, json
from common import *

NO = 4151
SRC = "出典：作成者が置いた架空の鐘の並び（記事4151。並びごとの割合を1行ずつ進めた値）"
r = round_half_up
R4 = lambda x: r(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def back(n, rule, cap, nosame=False):
    """始めの並びに戻った回の割合の累積 u（u[k] は k 行以内）と、cap 行でまだ戻らない割合"""
    T = field(n)[2][:, move_set(n, rule)]; m, K = T.shape
    if nosame:                                     # 並びと、直前の動きの組で持つ
        p = np.zeros((m, K)); cols = np.arange(K)
        for j in range(K):
            p[T[0, j], j] += 1 / K
    else:
        p = np.zeros(m); p[0] = 1
    u = np.zeros(cap + 1); tot = 0.0
    for k in range(1, cap + 1):
        if nosame:
            if k > 1:
                q = (p.sum(1, keepdims=True) - p) / (K - 1); p = q[T, cols]
            h = p[0].sum(); p[0] = 0
        else:
            p = p[T].mean(1); h = p[0]; p[0] = 0
        tot += h; u[k] = tot
    return u, float(p.sum())


def drawn(seed, runs=20000):
    rng = np.random.default_rng([seed, 1]); T = field()[2]; x = np.zeros(runs, int); al = np.arange(runs); f = np.zeros(runs, int); k = 0
    while len(al):
        k += 1; x = T[x, rng.integers(12, size=len(x))]; h = x == 0; f[al[h]] = k; al = al[~h]; x = x[~h]
    return f


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    U, rows = {}, []
    for n, rule, ns, cap in ((6, "all", 0, 20000), (6, "two", 0, 20000), (6, "one", 0, 20000), (6, "all", 1, 12000), (5, "all", 0, 5000), (7, "all", 0, 20000)):
        u, left = back(n, rule, cap, ns); U[n, rule, ns] = u; a = math.factorial(n); at = lambda k: R4(100 * u[k])
        rows.append({"bells": n, "rule": {"all": "全部の動き", "two": "2組以上だけ", "one": "1組だけ"}[rule], "same_move_again": "続けない" if ns else "続けてよい", "mean_formula": a, "rows_stepped": cap,
                     "mean_up_to_cut": R4((1 - u[:-1]).sum()), "left_at_cut_pct": float(f"{100 * left:.3g}"), "within_2_pct": at(2), "within_4_pct": at(4), "within_12_pct": at(12), "within_60_pct": at(60), "median_row": int(np.argmax(u >= .5)),
                     "within_mean_pct": at(a), "not_back_1000_pct": R4(100 * (1 - u[1000])), "p90_row": int(np.argmax(u >= .9))})
    wcsv(RES / "by_rule.csv", rows); out["main"] = rows[0]; out["rules"] = rows[1:]
    u = U[6, "all", 0]; each = np.diff(u)
    wcsv(DATA / "back_by_row.csv", [{"row": k, "just_this_row_pct": R4(100 * each[k - 1]), "within_pct": R4(100 * u[k])} for k in range(1, 61)])
    wcsv(DATA / "back_by_row_long.csv", [{"row": k, "within_pct": R4(100 * u[k])} for k in (100, 200, 300, 414, 500, 720, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000)])
    K = np.arange(1, len(u)); mean = float((each * K).sum())
    out["share_of_rows"] = {"from_first_12_rows_pct": R4(100 * (each[:12] * K[:12]).sum() / mean), "from_over_2000_rows_pct": R4(100 * (each[2000:] * K[2000:]).sum() / mean), "over_2000_runs_pct": R4(100 * (1 - u[2000]))}
    # 始めの12行で戻らなかった回だけの、残りの行
    out["after_12_rows_not_back"] = {"mean_more_rows": R4((1 - u[12:-1]).sum() / (1 - u[12])), "median_more_rows": int(np.argmax(u >= 1 - (1 - u[12]) / 2) - 12)}
    # 打ち切って、戻らない回を除く
    cuts = [{"cut_row": c, "left_out_pct": R4(100 * (1 - u[c])), "mean_of_returned": R4((each[:c] * K[:c]).sum() / u[c])} for c in (100, 500, 1000, 2000, 5000, 10000)]
    wcsv(RES / "cut_short.csv", cuts); out["cut_short"] = cuts
    # 引いて数えた値
    d = []
    for s in [NO] + [NO * 100 + i for i in range(1, 6)]:
        f = drawn(s); d.append({"run": "主な値" if s == NO else f"作り直し{s - NO * 100}", "within_12_pct": R4(100 * (f <= 12).mean()), "median": float(np.median(f)), "mean": R4(f.mean()), "mean_half": R4(half_width(f)), "longest": int(f.max())})
    wcsv(RES / "drawn.csv", d); out["drawn"] = d[0]; out["drawn_remake"] = {k: [min(x[k] for x in d[1:]), max(x[k] for x in d[1:])] for k in ("within_12_pct", "median", "mean", "longest")}
    with open(RES / "a4151_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); med = rows[0]["median_row"]
    ax.plot(K[:10000], u[1:10001] * 100, color=BLUE, lw=2.4); ax.set_xscale("log"); ax.set_xlim(1, 10000); ax.set_ylim(0, 100)
    ax.axvline(720, color=INK, ls=":", lw=1.4); ax.text(760, 5, "平均720行\n（式どおり）")
    for k, t, dx, dy, ha in ((12, f"12行以内に{r(100 * u[12], 1)}%", .9, 7, "center"), (med, f"真ん中の値{med}行", .92, 3, "right"), (720, f"平均の720行までに{r(100 * u[720], 1)}%", .92, 3, "right")):
        ax.plot(k, u[k] * 100, "o", color=BLUE, ms=7); ax.text(k * dx, u[k] * 100 + dy, t, ha=ha)
    ax.set_xticks([1, 2, 4, 12, 60, 414, 1000, 10000]); ax.set_xticklabels(["1", "2", "4", "12", "60", "414", "1,000", "10,000"]); ax.minorticks_off()
    ax.set_xlabel("始めの並びに戻るまでの行（右へ行くほど目もりがつまる）"); ax.set_ylabel("戻った回の割合（%）"); ax.set_title("5回に1回は12行以内に戻り、半分は414行までに戻る")
    save(fig, "a4151_cumulative.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.0)); X = np.arange(1, 25); ax.bar(X, each[:24] * 100, .72, color=BLUE)
    for x in range(1, 13):
        ax.text(x, each[x - 1] * 100 + .15, f"{r(100 * each[x - 1], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(X); ax.set_ylim(0, 9.5); ax.set_xlabel("ちょうど何行目で初めて戻るか"); ax.set_ylabel("割合（%）"); ax.set_title("戻りやすいのは2行目。そのあとは急に減る（12行目まで数字を付けた）")
    save(fig, "a4151_by_row.png", SRC)
    # 図3
    lab = ["全部の動き（主）", "2組以上だけ", "1組だけ", "直前と同じ動きを続けない"]; z = rows[:4]; col = [BLUE, GREEN, PURPLE, LIGHT]; Y = np.arange(4)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    for ax, key, t, fm, top in ((axes[0], "within_12_pct", "12行以内に戻る回（%）", "{:.1f}%", 38), (axes[1], "median_row", "真ん中の値（行）", "{:.0f}行", 860)):
        v = [x[key] for x in z]; ax.barh(Y, v, .6, color=col); ax.set_xlim(0, top); ax.set_title(t, fontsize=12)
        for y, a in zip(Y, v):
            ax.text(a + top * .012, y, fm.format(r(a, 1)), va="center")
    axes[0].set_yticks(Y); axes[0].set_yticklabels(lab); axes[1].axvline(720, color=INK, ls=":", lw=1.3); axes[1].text(730, 3.42, "平均720行", fontsize=9.5, va="bottom")
    fig.suptitle("平均はどの決まりでも720行。早く戻る回と真ん中の値は決まりで動く", fontsize=13); fig.tight_layout()
    save(fig, "a4151_rules.png", SRC)


main()
