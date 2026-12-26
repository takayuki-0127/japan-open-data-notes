"""3789 全部柄の違う10組・20組・40組をまぜた山から組を作ると、机に並ぶ片方は、いちばん多いとき平均何枚ずつか（靴下の片割れ）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の靴下の山（乱数の種 3789）"
SIZES = (10, 20, 40)
RULES = {"共通の場": {}, "相手が少し近くにかたまる（強さ0.3）": dict(near=.3), "相手がかなり近くにかたまる（強さ0.6）": dict(near=.6), "どの組も1枚目が全部先に出る": dict(left_first=True)}


def fs(k):
    """場の種：主な場は 3789、作り直しは 378901〜378905"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "band_low": lo, "band_high": hi}


def spread(v):
    """回ごとの幅：10%点・真ん中・90%点と、いちばん小さい値・大きい値"""
    v = np.asarray(v)
    return {"q10": int(q_inv(v, .1)), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "min": int(v.min()), "max": int(v.max())}


def place(main, again):
    """主な値が、作り直し5通りのいちばん小さい値〜大きい値のどこにあるか"""
    lo, hi = min(again), max(again)
    return {"main": main, "remake_values": again, "remake_min": lo, "remake_max": hi, "place": "下に外れる" if main < lo else "上に外れる" if main > hi else "範囲の中"}


def write_csv(path, rows):
    """小数は四捨五入で4桁。名前にコンマが入れば引用符で囲む"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([round_half_up(x, 4) if isinstance(x, float) else x for x in r.values()])


def write_json(path, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def whisker(ax, x, b):
    ax.plot([x, x], [b["band_low"], b["band_high"]], color=INK, lw=1.2)


def exact_peak(n):
    d, avg = peak_exact(n)
    return float((d * np.arange(len(d))).sum()), float(avg.max()), d


def lacking(order, miss):
    """始めから miss 枚がなくなっている山（取り出す靴下だけ True の表）"""
    R, N = order.shape; key = np.random.default_rng([3789, 2]).random((R, N)); t = np.ones((R, N), bool)
    t[np.arange(R)[:, None], np.argsort(key, 1)[:, :miss]] = False
    return t


def by_hand(order, runs=300):
    """別の作り：1枚ずつ、机の片方を集合で持って進める。いちばん多い枚数［回］"""
    out = []
    for row in order[:runs].tolist():
        desk, top = set(), 0
        for s in row:
            desk ^= {s // 2}; top = max(top, len(desk))
        out.append(top)
    return out


def main():
    out = {}; order = {n: draw_order(pairs=n) for n in SIZES}; path = {n: desk_path(order[n]) for n in SIZES}; peak = {n: path[n].max(1) for n in SIZES}
    again = {n: [float(desk_path(draw_order(fs(k), n)).max(1).mean()) for k in range(1, 6)] for n in SIZES}
    out["main"] = {n: {**band(peak[n]), "exact": exact_peak(n)[0], "top_of_mean_curve": exact_peak(n)[1], **spread(peak[n])} for n in SIZES}
    out["remake"] = {n: place(float(peak[n].mean()), again[n]) for n in SIZES}
    ex = {n: exact_peak(n) for n in (5, 10, 20, 40, 80)}
    out["exact"] = {n: {"peak": e[0], "top_of_mean_curve": e[1], "peak_per_pair": e[0] / n} for n, e in ex.items()}
    out["ratio"] = {f"{a}/{b}": {"counted": float(peak[a].mean() / peak[b].mean()), "exact": ex[a][0] / ex[b][0]} for a, b in ((20, 10), (40, 20))}
    out["over_mean_curve_pct"] = {n: float((peak[n] > ex[n][1]).mean() * 100) for n in SIZES}
    out["exact_just12_pct"] = float(ex[20][2][12] * 100)
    out["by_hand_same"] = {n: by_hand(order[n]) == peak[n][:300].tolist() for n in SIZES}

    # 決まりを1つ変える
    rules = {}
    for name, kw in RULES.items():
        rules[name] = {n: band(desk_path(draw_order(pairs=n, **kw)).max(1)) for n in SIZES}
    out["rules_by_size"] = rules
    allr = []
    def row(name, pk, first, comp, left):
        allr.append({"rule": name, "peak": pk, "first_time_at_peak": first, "compare": comp, "pairs_after_losing_10": left})
    for name, kw in RULES.items():
        o = draw_order(**kw); d = desk_path(o); row(name, float(d.max(1).mean()), float(d.argmax(1).mean() + 1), float(fold(o)["compare"].mean()), float(pairs_left(o, 10).mean()))
    o = order[20]; f = fold(o, seek="new"); row("あとから置いた物から見比べる", float(f["peak"].mean()), allr[0]["first_time_at_peak"], float(f["compare"].mean()), allr[0]["pairs_after_losing_10"])
    f = fold(o, take=lacking(o, 5)); row("始めから5枚がなくなっている", float(f["peak"].mean()), "", float(f["compare"].mean()), "")
    out["rules_all"] = allr; out["miss5_peak"] = band(f["peak"])

    # 描く1回：最多12枚・初めてなるのが18枚目の、いちばん番号の小さい回
    d = path[20]; pick = int(np.nonzero((peak[20] == 12) & (d.argmax(1) + 1 == 18))[0][0]); out["drawn_run"] = pick + 1
    write_json(RES / "a3789_main.json", out)
    write_csv(RES / "by_size.csv", [{"pairs": n, "counted_peak": out["main"][n]["mean"] if n in SIZES else "", "exact_peak": e[0], "top_of_mean_curve": e[1]} for n, e in ex.items()])
    write_csv(RES / "rules.csv", allr)
    write_csv(RES / "rules_by_size.csv", [{"rule": r, **{f"peak_{n}_pairs": v[n]["mean"] for n in SIZES}} for r, v in rules.items()])
    write_csv(DATA / "peak_counts.csv", [{"pairs": n, "peak": k, "runs": int((peak[n] == k).sum()), "exact_pct": float(ex[n][2][k] * 100)} for n in SIZES for k in range(peak[n].min(), peak[n].max() + 1)])
    avg = peak_exact(20)[1]
    write_csv(DATA / "desk_20_pairs.csv", [{"taken": t + 1, "mean_desk": float(d[:, t].mean()), "formula_desk": float(avg[t]), "drawn_run_desk": int(d[pick, t])} for t in range(40)])

    # 図1：組の数ごと
    fig, ax = plt.subplots(figsize=(7.6, 4.4)); x = np.arange(3); m = [out["main"][n] for n in SIZES]
    ax.bar(x, [b["mean"] for b in m], color=BLUE, width=.5, label="回ごとの、いちばん多い枚数の平均")
    for i, (n, b) in enumerate(zip(SIZES, m)):
        whisker(ax, i, b); ax.text(i, b["mean"] + .7, f"{r1(b['mean'])}枚", ha="center")
        ax.plot([i - .33, i + .33], [b["top_of_mean_curve"]] * 2, ":", color=INK, lw=1.8, label="枚数を平均してからの山（式）" if i == 0 else None)
        ax.plot([i - .33, i + .33], [n, n], "-", color=BROWN, lw=1.8, label="1枚目が全部先に出るとき（組の数ちょうど）" if i == 0 else None)
    ax.set_xticks(x, [f"{n}組（{2 * n}枚）" for n in SIZES]); ax.set_ylabel("机に並ぶ片方（枚）"); ax.set_ylim(0, 44); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("机に並ぶ片方の、いちばん多い枚数"); save(fig, "a3789_by_size.png", SRC + "。20,000回の平均")

    # 図2：回ごとの散らばり
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, n in zip(axes, SIZES):
        k = np.arange(peak[n].min(), peak[n].max() + 1); ax.bar(k, [(peak[n] == i).mean() * 100 for i in k], color=LIGHT, width=.85, label="回の割合"); ax.axvline(peak[n].mean(), color=BLUE, lw=2, label="平均")
        ax.set_title(f"{n}組：平均{r1(peak[n].mean())}枚"); ax.set_xlabel("いちばん多い枚数（枚）"); ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0].set_ylabel("回の割合（%）"); axes[2].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout(); save(fig, "a3789_spread.png", SRC + "。20,000回")

    # 図3：平均の道筋と1回の道筋
    fig, ax = plt.subplots(figsize=(8, 4.4)); t = np.arange(1, 41)
    ax.step(t, d[pick], where="mid", color=LIGHT, lw=2.4, label=f"{pick + 1:,}回目（最多12枚・18枚目の、番号がいちばん小さい回）")
    ax.plot(t, d.mean(0), color=BLUE, lw=2.2, label="枚数ごとの平均"); ax.axhline(peak[20].mean(), color=INK, ls="--", lw=1.2, label=f"回ごとの、いちばん多い枚数の平均 {r1(peak[20].mean())}枚")
    ax.set_xlabel("取り出した枚数（枚目）"); ax.set_ylabel("机に並ぶ片方（枚）"); ax.set_xlim(0, 41); ax.set_ylim(0, 17); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("平均の山は、回ごとの最多の平均より低い（20組）"); save(fig, "a3789_path.png", SRC)

    # 図4：決まりを変える
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); names = list(RULES); short = ["でたらめ\n（共通の場）", "少し近くに\n（強さ0.3）", "かなり近くに\n（強さ0.6）", "1枚目が\n全部先"]; w = .26
    for j, n in enumerate(SIZES):
        for i, r in enumerate(names):
            v = rules[r][n]["mean"] / n * 100; ax.bar(i + (j - 1) * w, v, width=w * .92, color=BLUE if i == 0 else BROWN if i == 3 else GRAY); ax.text(i + (j - 1) * w, v + 1.5, f"{n}組\n{r1(rules[r][n]['mean'])}枚", ha="center", fontsize=8.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, BROWN)], labels=["共通の場", "相手が近くにかたまる", "ちょうど組の数になる例"], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xticks(range(4), short); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("組の数に対する割合（%）"); ax.set_title("取り出す順が変わると、いちばん多い枚数はどう動くか"); save(fig, "a3789_rules.png", SRC + "。それぞれ20,000回の平均")


if __name__ == "__main__":
    main()
