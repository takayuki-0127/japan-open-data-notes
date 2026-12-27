"""3887 一筆で描けると分かっている図を、正しい始めの点からでたらめになぞると、描き切れるのは何%で、何本残るのか（一筆書きの図）

12点14線の10枚と16点18線の264枚で、起こりうるなぞり方を全部たどり、残る線の数ごとの割合を出す。
点の並びと線の数を変えた図、でたらめに1回ずつなぞった確かめも並べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grid_board, all_figures, two_ends, trace_all, trace_random, left_mean, ones, odd_points, same_shape,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, GRAY, INK, GREEN, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の点と線の図（記事3887）"
NO = 3887
r4 = lambda x: round_half_up(x, 4)
SETS = [("9点10線", 3, 3, "square", 10), ("12点12線", 3, 4, "square", 12), ("12点13線", 3, 4, "square", 13), ("12点14線", 3, 4, "square", 14),
        ("12点15線", 3, 4, "square", 15), ("縦2横6の12点13線", 2, 6, "square", 13), ("16点18線", 4, 4, "square", 18), ("16点20線", 4, 4, "square", 20),
        ("右下への斜めも引ける12点14線", 3, 4, "triangle", 14)]


def both_ends(b, f, s, t):
    """2つの端から始めた表の平均（図ごと、残る線の数ごとの割合）"""
    return (trace_all(b, f, s) + trace_all(b, f, t)) / 2


def summary(name, b, f, tab):
    p, left = tab[:, 0], left_mean(tab); miss = p < 1 - 1e-12; seen = np.nonzero(tab.sum(axis=0) > 0)[0]
    r = {"figure_kind": name, "figures": len(f), "finish_pct": r4(100 * p.mean()), "finish_pct_lowest_figure": r4(100 * p.min()), "finish_pct_highest_figure": r4(100 * p.max()),
         "left_mean_all": r4(left.mean()), "left_mean_when_missed_pooled": "", "left_mean_when_missed_by_figure": "", "left_when_missed_share_of_lines_pct": "", "fewest_left_when_missed": "", "most_left": int(seen.max())}
    if miss.any():
        pooled = left.sum() / (1 - p).sum()
        r.update({"left_mean_when_missed_pooled": r4(pooled), "left_mean_when_missed_by_figure": r4((left[miss] / (1 - p[miss])).mean()),
                  "left_when_missed_share_of_lines_pct": r4(100 * pooled / int(ones(f[0]))), "fewest_left_when_missed": int(seen[seen > 0].min())})
    return r


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def draw_board(ax, b, fig, title, left=0):
    """図を1枚描く。奇数の点は大きい丸、left に立てた線は描き残し"""
    xy = np.array(b.xy, dtype=float); odd = odd_points(b, [fig])[0]
    for i, (x, y) in enumerate(b.lines):
        if int(fig) >> i & 1:
            miss = int(left) >> i & 1
            ax.plot(xy[[x, y], 0], xy[[x, y], 1], color=BROWN if miss else INK, lw=3.5 if miss else 2, ls=(0, (1.2, 1)) if miss else "-", zorder=1)
    ax.scatter(xy[~odd, 0], xy[~odd, 1], s=22, color=INK, zorder=2)
    ax.scatter(xy[odd, 0], xy[odd, 1], s=130, facecolor="white", edgecolor=INK, lw=1.8, zorder=3)
    ax.set_title(title, fontsize=11); ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.12)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, keep = [], {}
    for nm, h, w, kind, use in SETS:
        b = grid_board(h, w, kind); f, s, t = two_ends(b, all_figures(b, use)); tab = both_ends(b, f, s, t)
        rows.append(summary(nm, b, f, tab)); keep[nm] = (b, f, s, t, tab)
    pick = {r["figure_kind"]: r for r in rows}; two = ["12点14線", "16点18線"]
    out["main"] = {k: pick[k] for k in two}; out["by_kind"] = rows

    dist = []
    for k in range(0, 21):
        r = {"lines_left": k}
        for nm in ("12点14線", "16点18線", "16点20線", "右下への斜めも引ける12点14線"):
            tab = keep[nm][4]; r[nm + "_pct"] = r4(100 * tab[:, k].mean()) if k < tab.shape[1] else 0.0
        dist.append(r)
    out["left_distribution"] = [r for r in dist if any(v for k, v in r.items() if k != "lines_left")]

    shape_rows, votes, sample = [], {}, []
    for nm, h in (("12点14線", 3), ("16点18線", 4)):
        b, f, s, t, tab = keep[nm]; sh = same_shape(h, 4, f); n = int(sh.max()) + 1; first = [int(np.nonzero(sh == z)[0][0]) for z in range(n)]
        q = 100 * tab[:, 0]; votes[nm] = {"shapes": n, "finish_pct_one_vote_per_shape": r4(np.mean([q[i] for i in first]))}
        for i in sorted(first):
            shape_rows.append({"figure_kind": nm, "example_figure": i + 1, "figures_in_shape": int((sh == sh[i]).sum()), "finish_pct": r4(q[i]),
                               "left_mean_when_missed": r4(left_mean(tab)[i] / (1 - tab[i, 0])), "most_left": int(np.nonzero(tab[i] > 0)[0].max())})
            if nm == "12点14線":
                sample.append((i, int((sh == sh[i]).sum()), float(q[i])))
    out["by_shape_vote"] = votes; out["shapes_12_14"] = [r for r in shape_rows if r["figure_kind"] == "12点14線"]

    check = []
    for nm in two:
        b, f, s, t, tab = keep[nm]
        for q in range(6):
            seed = [NO, len(f)] if q == 0 else [NO * 100 + q, len(f)]; rng = np.random.default_rng(seed); n = 200_000
            i = rng.integers(0, len(f), n); left = ones(trace_random(b, f[i], np.where(rng.random(n) < 0.5, s[i], t[i]), rng)); p = 100 * (left == 0).mean(); hw = 1.96 * (p * (100 - p) / n) ** 0.5
            check.append({"figure_kind": nm, "seed": f"{seed[0]}と{seed[1]}", "times": n, "finish_pct": r4(p), "finish_low95": r4(p - hw), "finish_high95": r4(p + hw), "left_mean_when_missed": r4(left[left > 0].mean())})
    out["random_check"] = check
    with open(RES / "a3887_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_kind.csv", rows); write_csv(RES / "left_distribution.csv", dist); write_csv(RES / "random_check.csv", check)
    write_csv(DATA / "by_shape.csv", shape_rows)

    # 図1：12点14線の3つの形。下の段は、その図で起きる描き残しの1例
    b, f, s, t, tab = keep["12点14線"]; fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), gridspec_kw={"hspace": 0.35}); fig.subplots_adjust(left=0.01, right=0.99)
    for j, (i, c, p) in enumerate(sample):
        draw_board(ax[0, j], b, f[i], f"同じ形が{c}枚・描き切る割合{p:.1f}%")
        rng = np.random.default_rng([NO, 7]); rest = 0
        while rest == 0:
            rest = int(trace_random(b, f[i:i + 1], s[i:i + 1], rng)[0])
        draw_board(ax[1, j], b, f[i], f"止まった回の例：{int(ones(rest))}本残る", rest)
    fig.suptitle("12点14線の一筆で描ける図は10枚、形は3つ（白い大きい丸＝正しい始めの点）", y=0.99, fontsize=13)
    save(fig, "a3887_three_shapes.png", SRC + "。形ごとに並べ上げた順で始めの1枚。下の段の茶色の点線は描き残した線（でたらめになぞって、始めに止まった回）", y=0.08)

    # 図2：残る線の数の分かれ方
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, nm in zip(ax, two):
        v = 100 * keep[nm][4].mean(axis=0); xs = [k for k in range(len(v)) if v[k] > 0]
        for k in xs:
            a.bar(k, v[k], color=GREEN if k == 0 else BLUE, width=1.1); a.text(k, v[k] + 1, f"{v[k]:.1f}", ha="center", fontsize=9)
        a.bar(0, 0, color=GREEN, label="描き切れた"); a.bar(0, 0, color=BLUE, label="途中で止まった")
        a.set_title(f"{nm}（{pick[nm]['figures']}枚）", fontsize=12); a.set_xticks(xs); a.set_xlabel("残る線の数（本）"); a.set_ylim(0, 82); a.legend(frameon=False)
    ax[0].set_ylabel("割合（%）"); fig.suptitle("でたらめになぞったときに残る線の数", y=1.0); fig.tight_layout()
    save(fig, "a3887_lines_left.png", SRC + "。なぞり方を全部たどった値")

    # 図3：図の種類ごとの描き切る割合（図ごとの点）
    fig, ax = plt.subplots(figsize=(9.6, 4.9)); order = sorted(rows, key=lambda r: -r["finish_pct"])
    for y, r in enumerate(order):
        p = 100 * keep[r["figure_kind"]][4][:, 0]; ax.barh(y, r["finish_pct"], color=BLUE if r["figure_kind"] in two else GRAY, height=0.55, zorder=1)
        ax.scatter(np.unique(p.round(6)), np.full(len(np.unique(p.round(6))), y), s=20, color=LIGHT, edgecolor=INK, lw=0.5, zorder=3)
        ax.text(102, y, f"{r['finish_pct']:.1f}%", va="center", fontsize=10)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{r['figure_kind']}（{r['figures']:,}枚）" for r in order]); ax.invert_yaxis(); ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("描き切る割合（%）"); ax.set_title("描き切る割合は、点の並びと線の数で大きく変わる")
    ax.barh(0, 0, color=BLUE, label="主な2つの図"); ax.barh(0, 0, color=GRAY, label="ほかの図"); ax.scatter([], [], s=20, color=LIGHT, edgecolor=INK, lw=0.5, label="図1枚ずつの値（同じ値は重ねた）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    save(fig, "a3887_by_kind.png", SRC, y=-0.06)


if __name__ == "__main__":
    main()
