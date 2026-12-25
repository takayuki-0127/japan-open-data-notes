"""3586 いちばん大きい番号から直した見込みと、番号の平均の2倍で出した見込みとで、本当の枚数に近いほうになる回は、見えた札が5枚・10枚・40枚のとき、何%対何%なのか？（通し番号）

共通の場（場の種3585）の見えた番号をそのまま使う。同じ札から2つの見込みを出し、外れの小さいほうを数える。
この場面だけの乱数は引かない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, field_check, rounded, FIELD_EXPECTED, TOTAL, from_max, from_mean, miss, mean_band, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, BROWN, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3586）。番号札2,000枚の架空の場（乱数の種 3585）、100,000回"
NS = (2, 3, 5, 10, 20, 40)
REDO = range(358501, 358506)
EPS = 1e-12                  # これより小さい差は、計算の端数とみなして同点にする


def r4(v): return round_half_up(v, 4)
def P(v): return [r4(100 * t) for t in mean_band(v)]


def compare(x, n, total=TOTAL, detail=False):
    s = x[:, :n]; a, b = miss(from_max(s), total), miss(from_mean(s), total); hi = b < a - EPS; lo = a < b - EPS
    d = {"cards": n, "total": total, "max_nearer_pct": P(lo), "mean_nearer_pct": P(hi), "tie_pct": P(np.abs(a - b) <= EPS),
         "miss_max_pct": P(a), "miss_mean_pct": P(b)}
    if detail:
        e = from_max(s); raw = miss(s.max(1), total)
        d.update({"when_mean_nearer": {"miss_max_pct": P(a[hi]), "miss_mean_pct": P(b[hi]), "from_max_over_pct": P(e[hi] > total), "from_mean_over_pct": P(from_mean(s)[hi] > total)},
                  "when_max_nearer": {"miss_max_pct": P(a[lo]), "miss_mean_pct": P(b[lo]), "from_max_over_pct": P(e[lo] > total), "from_mean_over_pct": P(from_mean(s)[lo] > total)},
                  "median_miss_max_pct": r4(100 * q_inv(a, .5)), "median_miss_mean_pct": r4(100 * q_inv(b, .5)),
                  "raw_max_miss_pct": P(raw), "raw_max_nearer_than_mean_pct": P(raw < b - EPS), "raw_max_nearer_than_fixed_pct": P(raw < a - EPS)})
    return d


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def flat(d):
    o = {}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        elif not isinstance(v, dict):
            o[k] = v
    return o


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    x = draw_field(); rows = [compare(x, n, detail=True) for n in NS]
    out["by_cards"] = rows; wcsv(RES / "by_cards.csv", [flat(r) for r in rows])
    redo = []
    for s in REDO:
        y = draw_field(s); d = {"seed": s}
        for n in (5, 10, 40):
            c = compare(y, n); d[f"n{n}_max_nearer_pct"] = c["max_nearer_pct"][0]; d[f"n{n}_mean_nearer_pct"] = c["mean_nearer_pct"][0]
        redo.append(d)
    out["remake"] = {"runs": redo, "range": {k: [min(r[k] for r in redo), max(r[k] for r in redo)] for k in redo[0] if k != "seed"}}
    out["totals"] = []
    for N in (500, 10000):
        y = draw_field(total=N); out["totals"] += [compare(y, n, N) for n in (5, 10, 40)]

    a, b = 100 * miss(from_max(x[:, :10])), 100 * miss(from_mean(x[:, :10]))
    out["run1"] = {"max": int(x[0, :10].max()), "from_max": r4(from_max(x[:1, :10])[0]), "from_mean": r4(from_mean(x[:1, :10])[0]), "miss_max_pct": r4(a[0]), "miss_mean_pct": r4(b[0])}
    # 2つの外れの差の大きさで分ける
    out["gap_n10"] = {"mean_nearer_by_5pt_or_more_pct": P(a - b >= 5), "max_nearer_by_5pt_or_more_pct": P(b - a >= 5)}
    K = 1000
    with open(DATA / "first1000_runs.csv", "w", encoding="utf-8") as f:
        f.write("run,miss_from_max_pct,miss_from_mean_pct\n")
        for i in range(K):
            f.write(f"{i + 1},{r4(a[i])},{r4(b[i])}\n")

    # ---- 図1：近いほうになる回 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); w = .38
    for j, (k, col, lab) in enumerate((("max_nearer_pct", BLUE, "最大から直した見込みのほうが近い"), ("mean_nearer_pct", ORANGE, "平均の2倍のほうが近い"))):
        xs = np.arange(len(NS)) + (j - .5) * w * 1.06; v = [r[k][0] for r in rows]
        ax.bar(xs, v, width=w, color=col, label=lab)
        for xi, vv in zip(xs, v):
            ax.text(xi, vv + 1.5, f"{vv:.1f}", ha="center", fontsize=9.5)
    ax.axhline(50, color=INK, lw=.8, ls="--"); ax.text(-.62, 51.2, "半分", fontsize=8.5, color=INK, ha="left")
    ax.set_xticks(range(len(NS))); ax.set_xticklabels([f"{n}枚" for n in NS]); ax.set_xlim(-.65, 5.6); ax.set_ylim(0, 106)
    ax.set_xlabel("見えた札の枚数"); ax.set_ylabel("本当の枚数に近かった回（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("枚数を増やしても、平均の2倍のほうが近い回は残る")
    save(fig, "a3586_nearer_by_cards.png", SRC + "。同点（0.1%未満）は入れていない")

    # ---- 図2：同じ回の2つの外れ ----
    fig, ax = plt.subplots(figsize=(6.6, 5.8)); aa, bb = a[:K], b[:K]; m = bb < aa; L = 60
    ax.scatter(aa[~m], bb[~m], s=9, color=BLUE, alpha=.55, lw=0, label="最大からのほうが近い回"); ax.scatter(aa[m], bb[m], s=9, color=ORANGE, alpha=.75, lw=0, label="平均の2倍のほうが近い回")
    ax.plot([0, L], [0, L], color=INK, lw=1, label="外れが同じ線"); out_n = int(((aa > L) | (bb > L)).sum())
    out["scatter"] = {"runs": K, "outside_axis": out_n, "mean_nearer_runs": int(m.sum())}
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal"); ax.set_xlabel("最大から直した見込みの外れ（%）"); ax.set_ylabel("平均の2倍の外れ（%）")
    ax.legend(frameon=True, framealpha=.9, edgecolor="none", fontsize=9, loc="lower right", markerscale=2); ax.set_title("10枚：同じ回の2つの外れ（はじめの1,000回）")
    save(fig, "a3586_scatter.png", SRC + f"のうち、はじめの1,000回。軸の外は{out_n}回")

    # ---- 図3：近いほうで分けたときの外れ（10枚） ----
    r = rows[NS.index(10)]; fig, ax = plt.subplots(figsize=(8.4, 4.3))
    g = [("全部の回", r["miss_max_pct"][0], r["miss_mean_pct"][0]), (f"最大からのほうが近い回\n（{r['max_nearer_pct'][0]}%）", r["when_max_nearer"]["miss_max_pct"][0], r["when_max_nearer"]["miss_mean_pct"][0]),
         (f"平均の2倍のほうが近い回\n（{r['mean_nearer_pct'][0]}%）", r["when_mean_nearer"]["miss_max_pct"][0], r["when_mean_nearer"]["miss_mean_pct"][0])]
    for j, (col, lab) in enumerate(((BLUE, "最大から直した見込みの外れ"), (ORANGE, "平均の2倍の外れ"))):
        xs = np.arange(3) + (j - .5) * w * 1.06; v = [t[1 + j] for t in g]; ax.bar(xs, v, width=w, color=col, label=lab)
        for xi, vv in zip(xs, v):
            ax.text(xi, vv + .35, f"{vv:.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([t[0] for t in g]); ax.set_ylabel("外れの平均（%）"); ax.set_ylim(0, 24); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("10枚：平均の2倍のほうが近い回は、最大からの外れが大きめの回", pad=10)
    save(fig, "a3586_miss_split.png", SRC)
    (RES / "a3586_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
