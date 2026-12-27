"""記事3864：次に動ける手がいちばん多く残る手を選ぶ人と、でたらめに選ぶ人の、残る駒と1個だけ残せる割合"""
import csv, json
from common import *

NO, N_PLAY = 3864, 50_000
SRC = "出典：作成者が置いた架空の盤（全部の局面の数え上げ"
TIES = ("同じ割合で選ぶ", "着く穴が真ん中に近い方", "着く穴が端に近い方", "番号の若い穴へ", "番号の大きい穴へ")


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def summary(p):
    k = np.arange(len(p)); return {"mean_left": float(p @ k), "one_pct": float(p[1] * 100), "pct_1_to_10": (p[1:11] * 100).tolist()}


def choose_table(bd, score, tie=None):
    """動いたあとの盤の点数 score がいちばん高い手を選ぶ人の、残る駒の数の割合［盤×（0〜穴の数）］。
    tie は跳び方ごとの値で、同点なら小さい方を選ぶ（それでも同じなら同じ割合）。None なら同点は同じ割合"""
    s_all = np.arange(1 << bd.n, dtype=np.int64); k_all = pegs(s_all); v = np.eye(bd.n + 1)[k_all]
    for k in range(2, bd.n):
        s = s_all[k_all == k]; ok = can_jump(bd, s); live = ok.any(1); s, ok = s[live], ok[live]
        if not len(s):
            continue
        z = np.where(ok, score[s[:, None] ^ bd.look], -np.inf); pick = ok & (z == z.max(1, keepdims=True))
        if tie is not None:
            q = np.where(pick, tie, np.inf); pick &= q == q.min(1, keepdims=True)
        i, j = np.nonzero(pick); new = np.zeros((len(s), bd.n + 1)); np.add.at(new, i, v[s[i] ^ bd.look[j]])
        v[s] = new / pick.sum(1, keepdims=True)
    return v


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); st = {n: bd.start(h) for n, h in STARTS.items()}; every = np.arange(1 << bd.n, dtype=np.int64)
    even, most = left_table(bd), left_table(bd, "most"); solvable = route_table(bd)[:, 1] > 0
    four = lambda v: {n: summary(v[s]) for n, s in st.items()}
    out["even"], out["most"] = four(even), four(most)
    out["fewer_left"] = {n: out["even"][n]["mean_left"] - out["most"][n]["mean_left"] for n in STARTS}

    # 先まで見る：ahead[k]＝その盤から k−1 手うまく動いたあとに、動ける手がいちばん多くていくつになるか。途中で止まる盤は、早く止まるほど低い点
    n1 = count_jumps(bd, every).astype(float); ahead = {1: n1}
    for k in (2, 3):
        a = np.full(1 << bd.n, -float(k - 1))
        for j in range(bd.jumps):
            i = np.flatnonzero((every & bd.look[j]) == bd.need[j]); a[i] = np.maximum(a[i], ahead[k - 1][i ^ bd.look[j]])
        ahead[k] = a
    look = {k: choose_table(bd, ahead[k]) for k in ahead}
    out["another_count_same"] = bool(all(np.allclose(look[1][s], most[s], rtol=0, atol=1e-12) for s in st.values()))
    out["look_ahead"] = {f"{k}手先": four(v) for k, v in look.items()}

    # 同点の決め方
    p = np.array(bd.holes, float); xy = np.c_[p[:, 1] - p[:, 0] / 2, p[:, 0] * np.sqrt(3) / 2]; d = np.round(((xy - xy.mean(0)) ** 2).sum(1), 6)[bd.c]
    number = (bd.c * 100 + bd.a).astype(float)
    ties = dict(zip(TIES, (None, d, -d, number, -number)))
    out["ties"] = {n: four(choose_table(bd, n1, t)) for n, t in ties.items()}
    out["ties_look2"] = {n: four(choose_table(bd, ahead[2], t)) for n, t in ties.items()}
    out["ties_range"] = {n: {"mean_min": min(x[n]["mean_left"] for x in out["ties"].values()), "mean_max": max(x[n]["mean_left"] for x in out["ties"].values()),
                             "one_min": min(x[n]["one_pct"] for x in out["ties"].values()), "one_max": max(x[n]["one_pct"] for x in out["ties"].values())} for n in STARTS}

    # 同点をどう決めても出ない終わり方：同じ割合で選ぶ表で割合が0の終わり方は、どの同点の決め方でも起きない
    out["left_possible_any_tie"] = {k: {n: [i + 1 for i, v in enumerate(x["pct_1_to_10"]) if v > 0] for n, x in d.items()} for k, d in out["look_ahead"].items()}

    # 手遅れになる手（全部の遊びのうち、その手で1個だけにできなくなった割合）
    out["too_late_at_jump_pct"] = {n: {r: (turning_point(bd, s, solvable, r) * 100).tolist() for r in ("most", "even")} for n, s in st.items()}

    # 遊んで照らす
    out["play"] = []
    for seed in [NO] + [NO * 100 + i for i in range(1, 6)]:
        for n, h in STARTS.items():
            x = pegs(play(bd, np.full(N_PLAY, st[n]), [seed, h], "most")); m, lo, hi = mean_band(x)
            out["play"].append({"seed": seed, "start": n, "mean_left": m, "low": lo, "high": hi, "one_pct": float((x == 1).mean() * 100)})
    out["play_bands"] = {"bands": len(out["play"]), "count_value_outside": sum(not r["low"] <= out["most"][r["start"]]["mean_left"] <= r["high"] for r in out["play"])}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = [["でたらめ", "なし", n, x["mean_left"], x["one_pct"]] for n, x in out["even"].items()]
    rows += [["1手先が多い手", t, n, x["mean_left"], x["one_pct"]] for t, y in out["ties"].items() for n, x in y.items()]
    rows += [["2手先が多い手", t, n, x["mean_left"], x["one_pct"]] for t, y in out["ties_look2"].items() for n, x in y.items()]
    rows += [["3手先が多い手", "同じ割合で選ぶ", n, x["mean_left"], x["one_pct"]] for n, x in out["look_ahead"]["3手先"].items()]
    wcsv(RES / "choices_by_start.csv", ["手の選び方", "同点の決め方", "始めの空き", "残る駒の平均", "1個_%"], rows)
    wcsv(RES / "too_late_by_jump.csv", ["始めの空き", "手の選び方", "何手目", "その手で手遅れになった割合_%"],
         [[n, {"most": "手の多い手", "even": "でたらめ"}[r], i + 1, float(c)] for n, x in out["too_late_at_jump_pct"].items() for r, y in x.items() for i, c in enumerate(y)])
    wcsv(DATA / "play_check.csv", ["乱数の種", "始めの空き", "残る駒の平均", "平均の幅の下", "平均の幅の上", "1個_%"], [[r["seed"], r["start"], r["mean_left"], r["low"], r["high"], r["one_pct"]] for r in out["play"]])

    # 図1：始めの盤と、2つの物差し
    names = list(STARTS); x = np.arange(4)
    fig = plt.figure(figsize=(11, 6.8)); g = fig.add_gridspec(2, 4, height_ratios=[1, 1.5], hspace=0.25, wspace=0.32)
    for i, n in enumerate(names):
        ax = fig.add_subplot(g[0, i]); draw_board(ax, bd, st[n], INK, number=True, size=175); ax.set_title(f"{n}（穴{STARTS[n]}）", fontsize=11.5)
    for c, key, lab, top, unit, title in ((0, "mean_left", "残る駒の平均（個）", 5.6, "個", "残る駒は4つとも減る"), (2, "one_pct", "1個だけ残せる割合（%）", 17.5, "%", "1個だけ残せる割合は、2つで0%へ下がる")):
        ax = fig.add_subplot(g[1, c:c + 2])
        for o, y, col, nm in ((-0.2, out["even"], LIGHT, "でたらめに選ぶ"), (0.2, out["most"], BROWN, "手の多い手を選ぶ")):
            val = [y[n][key] for n in names]; ax.bar(x + o, val, 0.38, color=col, label=nm)
            for i, a in enumerate(val):
                ax.text(i + o, a + top * 0.012, f"{round_half_up(a, 2):.2f}{unit}" if a else "0%", ha="center", fontsize=8.5)
        ax.set(ylim=(0, top), ylabel=lab); ax.set_xticks(x, names, fontsize=9); ax.set_title(title, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_left_and_one.png", SRC + f"。手の数が同点なら同じ割合で選ぶ。記事{NO}）", y=0.05)

    # 図2：同点の決め方
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6)); mk = ("o", "^", "v", "s", "D")
    for ax, key, lab, top in ((axes[0], "mean_left", "残る駒の平均（個）", 5), (axes[1], "one_pct", "1個だけ残せる割合（%）", 56)):
        for i, n in enumerate(names):
            ax.plot([i - 0.4, i + 0.4], [out["even"][n][key]] * 2, color=LIGHT, lw=4, label="でたらめに選ぶ" if i == 0 else None, zorder=1)
        for q, (t, m) in enumerate(zip(TIES, mk)):
            ax.scatter(x + (q - 2) * 0.15, [out["ties"][t][n][key] for n in names], marker=m, s=58, color=BROWN if q == 0 else "white", edgecolor=BROWN, linewidth=1.4, label="同点は" + t, zorder=3, clip_on=False)
        ax.set(ylim=(0, top), ylabel=lab); ax.set_xticks(x, names, fontsize=9.5)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right"); fig.suptitle("手の数が同点のときの決め方で、角の側の2つは1個だけ残せる割合が0〜50%と動く", fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_ties.png", SRC + f"。記事{NO}）")

    # 図3：先まで見る
    fig, axes = plt.subplots(1, 2, figsize=(11, 4)); kinds = [("でたらめ", out["even"], LIGHT, ""), ("1手先", out["most"], BROWN, ""), ("2手先", out["look_ahead"]["2手先"], BROWN, "//"), ("3手先", out["look_ahead"]["3手先"], BROWN, "xx")]
    for ax, key, lab, top in ((axes[0], "mean_left", "残る駒の平均（個）", 5.6), (axes[1], "one_pct", "1個だけ残せる割合（%）", None)):
        top = top or max(y[n][key] for _, y, _, _ in kinds for n in names) * 1.3
        for q, (nm, y, col, ht) in enumerate(kinds):
            val = [y[n][key] for n in names]; ax.bar(x + (q - 1.5) * 0.2, val, 0.18, color=col if not ht else "white", edgecolor=col, hatch=ht, label=nm if q == 0 else nm + "の手の多さで選ぶ")
            for i, a in enumerate(val):
                ax.text(i + (q - 1.5) * 0.2, a + top * 0.012, f"{round_half_up(a, 1):.1f}" if a else "0", ha="center", fontsize=8)
        ax.set(ylim=(0, top), ylabel=lab); ax.set_xticks(x, names, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right"); fig.suptitle("何手先の手の数を見るかで、2つの物差しはこう動く（同点は同じ割合）", fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_look_ahead.png", SRC + f"。記事{NO}）")
    print(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
