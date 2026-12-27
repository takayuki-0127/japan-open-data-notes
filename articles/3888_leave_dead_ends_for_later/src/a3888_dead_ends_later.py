"""3888 行き止まりになる点を後回しにする人は、でたらめになぞる人より、描き切る割合を何ポイント上げるのか（一筆書きの図）

12点14線の10枚と、7個の点を全部結んだ図で、2人のなぞり方を全部たどって比べる。
ほかの点と線の図、何手先まで見るかを変えた人、行き止まりへ自分から入った回の割合も数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grid_board, full_board, all_figures, two_ends, trace_all, trace_random, left_mean, ones, odd_points, same_shape,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の点と線の図（記事3888）"
NO = 3888
r4 = lambda x: round_half_up(x, 4)
SETS = [("9点10線", 3, 3, "square", 10), ("12点12線", 3, 4, "square", 12), ("12点13線", 3, 4, "square", 13), ("12点14線", 3, 4, "square", 14),
        ("12点15線", 3, 4, "square", 15), ("縦2横6の12点13線", 2, 6, "square", 13), ("16点18線", 4, 4, "square", 18), ("16点20線", 4, 4, "square", 20),
        ("右下への斜めも引ける12点14線", 3, 4, "triangle", 14)]


def can_walk(b, rest, at, k):
    """いまの点から、あと k 本続けてなぞれるか"""
    if k == 0:
        return np.ones(len(rest), dtype=bool)
    out = np.zeros(len(rest), dtype=bool)
    for j in range(b.width):
        line = b.slot[at, j]; go = ~out & (line >= 0) & ((rest >> np.maximum(line, 0) & 1) == 1)
        if go.any():
            out[go] = can_walk(b, rest[go] ^ (np.int64(1) << line[go]), b.goal[at[go], j], k - 1)
    return out


def trace_look(b, figs, start, look):
    """look 手先まで見る人のなぞり方を全部たどる。通ったあと何本続けられるか（look 本まで）を比べ、いちばん長い線から同じ割合で選ぶ。
    look＝0 はでたらめ、1 は行き止まりの後回し。残る線の数ごとの割合の表と、ほかに続く線があるのに行き止まりへ入った割合を返す"""
    figs = np.asarray(figs, dtype=np.int64); out = np.zeros((len(figs), int(ones(figs).max()) + 1)); slip = np.zeros(len(figs))
    who, at, rest, weight = np.arange(len(figs)), np.array(start, dtype=np.int64), figs.copy(), np.ones(len(figs))
    while len(who):
        slot = b.slot[at]; ok = (slot >= 0) & ((rest[:, None] >> np.maximum(slot, 0) & 1) == 1); end = ~ok.any(axis=1)
        np.add.at(out, (who[end], ones(rest[end])), weight[end])
        i, j = np.nonzero(ok)
        if not len(i):
            break
        nxt, goal = rest[i] ^ (np.int64(1) << slot[i, j]), b.goal[at[i], j]
        far = np.full(ok.shape, -1); reach = np.zeros(len(i), dtype=np.int64); up = np.ones(len(i), dtype=bool)
        for k in range(1, max(look, 1) + 1):
            up[up] = can_walk(b, nxt[up], goal[up], k); reach[up] = k
        far[i, j] = reach; best = far.max(axis=1)
        take = np.ones(len(i), dtype=bool) if look == 0 else reach == best[i]
        n = np.bincount(i[take], minlength=len(who))
        w = weight[i] / np.maximum(n[i], 1) * take
        np.add.at(slip, who[i], w * ((reach == 0) & (best[i] > 0)))
        i, w, nxt, goal = i[take], w[take], nxt[take], goal[take]
        key = (who[i] * b.n + goal) << b.size | nxt
        key, first, back = np.unique(key, return_index=True, return_inverse=True)
        who, at, rest, weight = who[i][first], goal[first], nxt[first], np.bincount(back, weights=w, minlength=len(key))
    return out, slip


def both_ends(b, f, s, t, look):
    """2つの端から始めた表と、行き止まりへ入った割合の平均"""
    x, y = trace_look(b, f, s, look), trace_look(b, f, t, look)
    return (x[0] + y[0]) / 2, (x[1] + y[1]) / 2


def pair_row(name, a, c, slip):
    d = 100 * (c[:, 0] - a[:, 0])
    return {"figure_kind": name, "figures": len(a), "random_finish_pct": r4(100 * a[:, 0].mean()), "later_finish_pct": r4(100 * c[:, 0].mean()), "gain_points": r4(d.mean()),
            "gain_lowest_figure": r4(d.min()), "gain_highest_figure": r4(d.max()), "figures_up": int((d > 1e-9).sum()), "figures_same": int((abs(d) <= 1e-9).sum()), "figures_down": int((d < -1e-9).sum()),
            "random_left_mean": r4(left_mean(a).mean()), "later_left_mean": r4(left_mean(c).mean()), "random_walked_into_avoidable_dead_end_pct": r4(100 * slip.mean())}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def draw_lines(ax, xy, lines, odd, title):
    for x, y in lines:
        ax.plot(xy[[x, y], 0], xy[[x, y], 1], color=INK, lw=2 if len(lines) < 20 else 1.2, zorder=1)
    ax.scatter(xy[~odd, 0], xy[~odd, 1], s=22, color=INK, zorder=2)
    ax.scatter(xy[odd, 0], xy[odd, 1], s=130, facecolor="white", edgecolor=INK, lw=1.8, zorder=3)
    ax.set_title(title, fontsize=10.5); ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.12)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, keep, same = [], {}, True
    for nm, h, w, kind, use in SETS:
        b = grid_board(h, w, kind); f, s, t = two_ends(b, all_figures(b, use))
        a, slip = both_ends(b, f, s, t, 0); c, _ = both_ends(b, f, s, t, 1)
        same &= np.allclose(a, (trace_all(b, f, s) + trace_all(b, f, t)) / 2) and np.allclose(c, (trace_all(b, f, s, "later") + trace_all(b, f, t, "later")) / 2)
        rows.append(pair_row(nm, a, c, slip)); keep[nm] = (b, f, s, t, a, c, slip)
    for n in (5, 7):
        b = full_board(n); f = np.array([(1 << b.size) - 1]); s = np.array([0]); a, slip = trace_look(b, f, s, 0); c, _ = trace_look(b, f, s, 1)
        same &= np.allclose(a, trace_all(b, f, s)) and np.allclose(c, trace_all(b, f, s, "later"))
        rows.append(pair_row(f"全部結んだ{n}点", a, c, slip)); keep[f"全部結んだ{n}点"] = (b, f, s, s, a, c, slip)
    pick = {r["figure_kind"]: r for r in rows}; two = ["12点14線", "全部結んだ7点"]
    out["main"] = {k: pick[k] for k in two}; out["by_kind"] = rows; out["two_ways_of_tracing_agree"] = bool(same)

    b, f, s, t, a, c, slip = keep["12点14線"]; sh = same_shape(3, 4, f); shapes, sample = [], []
    for i in sorted(int(np.nonzero(sh == z)[0][0]) for z in range(sh.max() + 1)):
        shapes.append({"example_figure": i + 1, "figures_in_shape": int((sh == sh[i]).sum()), "random_finish_pct": r4(100 * a[i, 0]), "later_finish_pct": r4(100 * c[i, 0]),
                       "gain_points": r4(100 * (c[i, 0] - a[i, 0])), "random_walked_into_avoidable_dead_end_pct": r4(100 * slip[i])}); sample.append(i)
    out["shapes_12_14"] = shapes

    look_rows = []
    for nm, most in (("12点14線", 10), ("16点18線", 6), ("全部結んだ5点", 4), ("全部結んだ7点", 3)):
        b, f, s, t = keep[nm][:4]
        for k in range(0, most + 1):
            x = both_ends(b, f, s, t, k)[0]; look_rows.append({"figure_kind": nm, "looks_ahead": k, "finish_pct": r4(100 * x[:, 0].mean()), "lowest_figure": r4(100 * x[:, 0].min()), "left_mean": r4(left_mean(x).mean())})
    out["by_looks_ahead"] = look_rows

    nine, b9 = [], full_board(9)
    for q in range(6):
        seed = [NO, 1] if q == 0 else [NO * 100 + q, 1]; n = 100_000; rng = np.random.default_rng(seed); g = np.full(n, (1 << 36) - 1); r = {"seed": f"{seed[0]}と{seed[1]}", "times_each": n}
        for rule in ("random", "later"):
            left = ones(trace_random(b9, g, np.zeros(n), rng, rule)); p = 100 * (left == 0).mean(); hw = 1.96 * (p * (100 - p) / n) ** 0.5
            r.update({rule + "_finish_pct": r4(p), rule + "_low95": r4(p - hw), rule + "_high95": r4(p + hw)})
        r["gain_points"] = r4(r["later_finish_pct"] - r["random_finish_pct"]); nine.append(r)
    out["nine_points_all_joined"] = nine
    with open(RES / "a3888_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_kind.csv", rows); write_csv(RES / "by_looks_ahead.csv", look_rows); write_csv(RES / "nine_points.csv", nine)
    write_csv(DATA / "figures_16_18_gain.csv", [{"figure": i + 1, "random_finish_pct": r4(100 * x), "later_finish_pct": r4(100 * y)} for i, (x, y) in enumerate(zip(keep["16点18線"][4][:, 0], keep["16点18線"][5][:, 0]))])

    # 図1：使った図の形と、上がったポイント
    b, f = keep["12点14線"][:2]; fig, ax = plt.subplots(1, 4, figsize=(13, 3.1)); fig.subplots_adjust(left=0.01, right=0.99); xy = np.array(b.xy, dtype=float)
    for z, (i, r) in enumerate(zip(sample, shapes)):
        lines = [e for j, e in enumerate(b.lines) if int(f[i]) >> j & 1]; g = r["gain_points"]
        draw_lines(ax[z], xy, lines, odd_points(b, f[i:i + 1])[0], f"12点14線（同じ形が{r['figures_in_shape']}枚）\n{r['random_finish_pct']:.1f}→{r['later_finish_pct']:.1f}%")
    ang = np.pi / 2 + 2 * np.pi * np.arange(7) / 7; r = pick["全部結んだ7点"]
    draw_lines(ax[3], np.c_[np.cos(ang), np.sin(ang)], full_board(7).lines, np.zeros(7, bool), f"全部結んだ7点（1枚）\n{r['random_finish_pct']:.1f}→{r['later_finish_pct']:.1f}%")
    fig.suptitle("比べた図と、描き切る割合（でたらめ→行き止まりの後回し）", y=1.1, fontsize=13)
    save(fig, "a3888_figures.png", SRC + "。12点14線は形ごとに、並べ上げた順で始めの1枚。白い大きい丸は、集まる線が奇数の点")

    # 図2：図の種類ごとの2人の割合
    order = ["全部結んだ7点", "全部結んだ5点", "右下への斜めも引ける12点14線", "16点20線", "12点13線", "16点18線", "12点14線", "12点12線", "12点15線", "縦2横6の12点13線", "9点10線"]
    fig, ax = plt.subplots(figsize=(9.8, 6.2)); y = np.arange(len(order))
    ax.barh(y - 0.19, [pick[k]["random_finish_pct"] for k in order], height=0.36, color=BLUE, label="でたらめになぞる人")
    ax.barh(y + 0.19, [pick[k]["later_finish_pct"] for k in order], height=0.36, color=ORANGE, label="行き止まりを後回しにする人")
    for i, k in enumerate(order):
        g = pick[k]["gain_points"]; ax.text(102, i, f"+{g:.1f}ポイント" if g else "差なし", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([f"{k}（{pick[k]['figures']:,}枚）" for k in order]); ax.invert_yaxis(); ax.set_xlim(0, 121); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("描き切る割合（%）")
    ax.set_title("後回しの効き目は、試した図の種類で0から約18ポイントまで違う"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=2)
    save(fig, "a3888_by_kind.png", SRC, y=-0.03)

    # 図3：何手先まで見るか
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for a, nm in zip(ax, ("12点14線", "16点18線", "全部結んだ5点", "全部結んだ7点")):
        rs = [r for r in look_rows if r["figure_kind"] == nm]; k = [r["looks_ahead"] for r in rs]; v = [r["finish_pct"] for r in rs]
        a.bar(k, v, color=[BLUE, ORANGE] + [GRAY] * (len(k) - 2), width=0.75); a.set_title(nm, fontsize=12); a.set_xlabel("何手先まで見るか"); a.set_xticks(k); a.tick_params(axis="x", labelsize=8.5); a.set_ylim(0, 118)
        for x, u in zip(k, v):
            a.text(x, u + 1.5, f"{u:.1f}", ha="center", fontsize=8.5, rotation=90 if len(k) > 8 else 0)
    ax[0].set_ylabel("描き切る割合（%）")
    for c0, lab in ((BLUE, "でたらめ（0手先）"), (ORANGE, "行き止まりの後回し（1手先）"), (GRAY, "2手先から")):
        ax[0].bar(0, 0, color=c0, label=lab)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.suptitle("もっと先まで見る人の、描き切る割合", y=1.0); fig.tight_layout()
    save(fig, "a3888_looks_ahead.png", SRC, y=-0.09)


if __name__ == "__main__":
    main()
