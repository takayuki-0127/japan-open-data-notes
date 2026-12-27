"""記事3862：始めに空ける穴を4通りに替えて、でたらめに動かしたときに残る駒の数を比べる"""
import csv, json
from common import *

NO, N_PLAY = 3862, 200_000
SRC = "出典：作成者が置いた架空の盤（全部の局面の数え上げ"
RULE = {"even": "でたらめ（手を同じ割合）", "piece": "動ける駒を同じ割合で選ぶ", "most": "手の多い手を選ぶ",
        "least": "手の少ない手を選ぶ", "centre": "真ん中に近い穴へ動く"}
COL = dict(zip(STARTS, (BLUE, ORANGE, GREEN, PURPLE)))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def summary(p):
    k = np.arange(len(p)); m = float(p @ k)
    return {"mean_left": m, "one_pct": float(p[1] * 100), "two_or_less_pct": float(p[:3].sum() * 100),
            "sd": float(np.sqrt(p @ k ** 2 - m ** 2)), "pct_1_to_10": (p[1:11] * 100).tolist()}


def spread(d):
    """4つの始めの、いちばん多い値と少ない値の差と比"""
    m = [x["mean_left"] for x in d.values()]; o = [x["one_pct"] for x in d.values()]
    return {"mean_max_minus_min": max(m) - min(m), "mean_max_over_min": max(m) / min(m), "one_max_over_min": max(o) / min(o) if min(o) > 0 else None}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); k = np.arange(bd.n + 1); st = {n: bd.start(h) for n, h in STARTS.items()}
    tab = {r: left_table(bd, r) for r in RULE}; v = tab["even"]
    out["main"] = {n: summary(v[s]) for n, s in st.items()}; out["spread"] = spread(out["main"])
    out["same_kind_holes_equal"] = bool(all(np.allclose(v[bd.start(h)], v[bd.start(SAME[h])], rtol=0, atol=1e-12) for h in range(15)))
    out["rules"] = {RULE[r]: {n: summary(tab[r][s]) for n, s in st.items()} for r in RULE}
    out["rules_spread"] = {n: spread(d) for n, d in out["rules"].items()}

    # 内側だけにある、4手で止まる道（10個残る）
    stuck = {}
    for n, s in st.items():
        a = after(bd, s, "even", 4); b, p = a[4]; stuck[n] = float(p[~can_jump(bd, b).any(1)].sum() * 100)
    q = v[st["真ん中の内側"]].copy(); q[10] = 0; q /= q.sum(); m = float(q @ k)
    e = out["main"]["辺の真ん中"]["mean_left"]
    out["stop_at_4_jumps_pct"] = stuck
    out["inner_without_10_left"] = {"mean_left": m, "one_pct": float(q[1] * 100), "gap_to_edge": m - e, "gap_to_edge_with_all": out["main"]["真ん中の内側"]["mean_left"] - e}

    # 角のとなり：始めの1手ごと（作りどおりの確かめ）
    s = st["角のとなり"]; solvable = route_table(bd)[:, 1] > 0; out["next_to_corner_first_jump"] = []
    for j in np.flatnonzero(can_jump(bd, [s])[0]):
        t = s ^ int(bd.look[j]); out["next_to_corner_first_jump"].append({"from": int(bd.a[j]), "over": int(bd.b[j]), "to": int(bd.c[j]), "still_solvable": bool(solvable[t]), **summary(v[t])})
    good = next(d for d in out["next_to_corner_first_jump"] if d["still_solvable"])
    out["good_first_jump_equals_corner"] = bool(np.allclose(good["pct_1_to_10"], out["main"]["角"]["pct_1_to_10"], rtol=0, atol=1e-10))

    # 遊んで照らす
    out["play"] = []
    for seed in [NO] + [NO * 100 + i for i in range(1, 6)]:
        for n, h in STARTS.items():
            x = pegs(play(bd, np.full(N_PLAY, st[n]), [seed, h])); a, lo, hi = mean_band(x)
            out["play"].append({"seed": seed, "start": n, "mean_left": a, "low": lo, "high": hi, "one_pct": float((x == 1).mean() * 100)})
    m0 = {n: out["main"][n]["mean_left"] for n in STARTS}; seeds = sorted({d["seed"] for d in out["play"]})
    one = {(d["seed"], d["start"]): d["one_pct"] for d in out["play"]}
    out["play_bands"] = {"bands": len(out["play"]), "count_value_outside": sum(not d["low"] <= m0[d["start"]] <= d["high"] for d in out["play"]),
                         "corner_above_edge_one_pct": sum(one[s, "角"] > one[s, "辺の真ん中"] for s in seeds), "seeds": len(seeds)}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "left_share_by_start.csv", ["残る駒の数"] + [f"{n}_%" for n in STARTS], [[i] + [float(v[s, i] * 100) for s in st.values()] for i in range(1, 11)])
    wcsv(RES / "rules_by_start.csv", ["手の選び方", "始めの空き", "残る駒の平均", "1個_%", "2個以下_%", "標準偏差"],
         [[r, n, d["mean_left"], d["one_pct"], d["two_or_less_pct"], d["sd"]] for r, x in out["rules"].items() for n, d in x.items()])
    wcsv(DATA / "play_check.csv", ["乱数の種", "始めの空き", "残る駒の平均", "平均の幅の下", "平均の幅の上", "1個_%"],
         [[d["seed"], d["start"], d["mean_left"], d["low"], d["high"], d["one_pct"]] for d in out["play"]])

    # 図1：4つの始めの盤と、残る駒の平均・1個だけの割合
    names = list(STARTS); x = np.arange(4)
    fig = plt.figure(figsize=(10.5, 6.8)); g = fig.add_gridspec(2, 4, height_ratios=[1, 1.45], hspace=0.28, wspace=0.3)
    for i, n in enumerate(names):
        ax = fig.add_subplot(g[0, i]); draw_board(ax, bd, st[n], INK, number=True, size=175); ax.set_title(f"{n}（穴{STARTS[n]}）", color=COL[n], fontsize=11.5)
    for c, key, lab, top, unit in ((0, "mean_left", "残る駒の平均（個）", 5, "個"), (2, "one_pct", "1個だけ残る割合（%）", 0.85, "%")):
        ax = fig.add_subplot(g[1, c:c + 2]); val = [out["main"][n][key] for n in names]; ax.bar(x, val, color=[COL[n] for n in names], width=0.62)
        for i, a in enumerate(val):
            ax.text(i, a + top * 0.015, f"{round_half_up(a, 3):.3f}{unit}", ha="center", fontsize=9.5)
        ax.set(ylim=(0, top), ylabel=lab); ax.set_xticks(x, names, fontsize=9)
    save(fig, f"a{NO}_start_boards.png", SRC + f"。手はでたらめに選ぶ。記事{NO}）", y=0.04)

    # 図2：残る駒の数の割合
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True); r = np.arange(1, 11)
    for ax, n in zip(axes, names):
        p = v[st[n], 1:11] * 100; ax.bar(r, p, color=COL[n], width=0.75); ax.set_title(n, fontsize=11.5); ax.set(xlabel="残る駒の数（個）", xticks=r, ylim=(0, 60))
        ax.tick_params(axis="x", labelsize=8.5)
        mm = out["main"][n]["mean_left"]; ax.axvline(mm, color=INK, lw=1, ls="--"); ax.text(9.9, 54, f"平均 {round_half_up(mm, 2):.2f}個", ha="right", fontsize=9.5)
        if n == "真ん中の内側":
            ax.annotate(f"4手で止まる\n{round_half_up(p[9], 2):.2f}%", (10, p[9]), (8.4, 20), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    axes[0].set_ylabel("割合（%）"); fig.tight_layout()
    save(fig, f"a{NO}_left_share.png", SRC + f"。手はでたらめに選ぶ。記事{NO}）")

    # 図3：手の選び方を替えると、1個だけ残る割合の順が入れかわる
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, q, top in zip(axes, ("even", "piece", "most"), (0.85, 0.85, 17)):
        val = [out["rules"][RULE[q]][n]["one_pct"] for n in names]; ax.bar(x, val, color=[COL[n] for n in names], width=0.62)
        for i, a in enumerate(val):
            ax.text(i, a + top * 0.015, f"{round_half_up(a, 2):.2f}%" if a else "0%", ha="center", fontsize=9)
        ax.set(ylim=(0, top)); ax.set_xticks(x, ["角", "角の\nとなり", "辺の\n真ん中", "真ん中の\n内側"], fontsize=9); ax.set_title(RULE[q], fontsize=11)
    axes[0].set_ylabel("1個だけ残る割合（%）"); fig.suptitle("手の多い手を選ぶと、辺の真ん中は0%になる（縦の目盛りは右だけ違う）", fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_order_changes.png", SRC + f"。記事{NO}）")
    print(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
