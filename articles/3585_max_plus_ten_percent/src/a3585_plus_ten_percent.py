"""3585 全部で2,000枚の番号札のうち10枚が見えたとき、いちばん大きい番号に1割を足した見込みが、本当の枚数に届かない回は何%あるのか？（通し番号）

共通の場（場の種3585）の見えた番号をそのまま使う。この場面だけの乱数は引かない。
届かない割合は式で出る。くり返しで数えた値と照らし、届かない回の不足と、足す割合を変えたときの外れを並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, field_check, rounded, FIELD_EXPECTED, TOTAL, RUNS, chance_max_at_most, from_max, miss,
                    mean_band, q_inv, round_half_up, RES, DATA, save, BLUE, BROWN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3585）。番号札2,000枚の架空の場（乱数の種 3585）、100,000回"
NS = (5, 10, 20, 40)
REDO = range(358501, 358506)


def r4(v): return round_half_up(v, 4)
def P(v): return [r4(100 * t) for t in mean_band(v)]


def largest_short(a, total):
    """最大の番号×（1＋a）が total より小さい、いちばん大きい番号"""
    return int(np.ceil(total / (1 + a) - 1e-9)) - 1


def f_short(n, a, total=TOTAL):
    """式：届かない割合（%）"""
    return 100 * chance_max_at_most(largest_short(a, total), n, total)


def f_parts(n, a, total=TOTAL):
    """全部の番号を足した計算：届かない回だけの不足の平均、外れの平均、向きを残した平均（どれも%）"""
    m = np.arange(0, total + 1, dtype=float); c = np.ones(total + 1)
    for i in range(n):
        c *= np.clip(m - i, 0, None) / (total - i)
    p = np.diff(c, prepend=0.); e = m * (1 + a) / total - 1; s = e < -1e-12
    return 100 * float((-e * p)[s].sum() / p[s].sum()), 100 * float((np.abs(e) * p).sum()), 100 * float((e * p).sum())


def rule(top, n, a, total=TOTAL):
    """最大の番号 top に割合 a を足す決まりを、回ごとに数える"""
    est = top * (1 + a); short = est < total; gap = 1 - est[short] / total
    fs = f_parts(n, a, total)
    return {"cards": n, "add_pct": r4(100 * a), "short_pct": P(short), "formula_short_pct": r4(f_short(n, a, total)),
            "gap_when_short_pct": P(gap), "exact_gap_when_short_pct": r4(fs[0]),
            "miss_pct": P(miss(est, total)), "exact_miss_pct": r4(fs[1]), "over_pct": P(est / total - 1), "exact_over_pct": r4(fs[2]),
            "gap_q50_pct": r4(100 * q_inv(gap, .5)), "gap_q90_pct": r4(100 * q_inv(gap, .9)),
            "short_by_10pct_or_more_pct": P(est <= .9 * total)}


def flat(d):
    o = {}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    x = draw_field(); top = {n: x[:, :n].max(1) for n in NS}
    out["main"] = rule(top[10], 10, .1); out["main"]["largest_short_card"] = largest_short(.1, TOTAL)

    # 足す割合の決め方3つ（1割・1÷枚数・届かない回が1割以下になる、0.1%きざみのいちばん小さい割合）
    need = {n: next(k / 1000 for k in range(0, 3000) if f_short(n, k / 1000) <= 10) for n in NS}
    out["need_add_pct"] = {str(n): r4(100 * need[n]) for n in NS}
    rows = []
    for n in NS:
        for name, a in (("1割", .1), ("1÷枚数", 1 / n), ("届かない回を1割以下に", need[n])):
            rows.append({"rule": name, **rule(top[n], n, a)})
    out["rules"] = rows
    wcsv(RES / "rules.csv", [flat(r) for r in rows])

    # 作り直し5通り
    redo = []
    for s in REDO:
        y = draw_field(s); redo.append({"seed": s, **{f"n{n}_short_pct": r4(100 * (y[:, :n].max(1) * 1.1 < TOTAL).mean()) for n in NS},
                                        "gap_when_short_pct": rule(y[:, :10].max(1), 10, .1)["gap_when_short_pct"][0],
                                        "miss_pct": r4(100 * miss(y[:, :10].max(1) * 1.1).mean())})
    out["remake"] = {"runs": redo, "range": {k: [min(r[k] for r in redo), max(r[k] for r in redo)] for k in redo[0] if k != "seed"}}

    # 全体の枚数を変える
    out["totals"] = []
    for N in (100, 500, 10000):
        t = draw_field(total=N)[:, :10].max(1); out["totals"].append({"total": N, **rule(t, 10, .1, N)})

    # 足す割合を0〜70%で動かす（計算）
    grid = np.arange(0, 71)
    sweep = [{"add_pct": int(g), **{f"short_n{n}": r4(f_short(n, g / 100)) for n in NS}, **{f"miss_n{n}": r4(f_parts(n, g / 100)[1]) for n in NS}} for g in grid]
    wcsv(DATA / "sweep_add.csv", sweep)
    out["lowest_miss_add"] = {str(n): {"add_pct": (b := min(sweep, key=lambda r: r[f"miss_n{n}"]))["add_pct"], "miss_pct": b[f"miss_n{n}"], "short_pct": b[f"short_n{n}"]} for n in NS}
    out["n10_add"] = [{k: s[k] for k in ("add_pct", "short_n10", "miss_n10")} for s in sweep if s["add_pct"] in (0, 5, 7, 10, 15, 20, 25, 26, 30)]
    with open(DATA / "first20_runs.csv", "w", encoding="utf-8") as f:
        f.write("run,max_of_10,plus_10pct,short\n")
        for i in range(20):
            f.write(f"{i + 1},{top[10][i]},{r4(top[10][i] * 1.1)},{int(top[10][i] * 1.1 < TOTAL)}\n")

    # ---- 図1：1割を足した見込みの分布 ----
    est = top[10] * 1.1; bins = np.arange(0, 2241, 40); h = np.histogram(est, bins)[0] / RUNS * 100
    assert est.max() <= 2240
    wcsv(DATA / "hist_plus10.csv", [{"from": int(a), "to": int(a) + 40, "share_pct": r4(v)} for a, v in zip(bins, h)])
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.bar(bins[:-1] + 20, h, width=38, color=[BROWN if b < 2000 else LIGHT for b in bins[:-1]])
    ax.axvline(2000, color=INK, lw=1.6)
    ax.bar(0, 0, color=BROWN, label="本当の枚数に届かない回"); ax.bar(0, 0, color=LIGHT, label="届いた回"); ax.plot([], [], color=INK, label="本当の枚数 2,000枚")
    ax.set_xlim(800, 2260); ax.set_xlabel("最大の番号に1割を足した見込み（枚）"); ax.set_ylabel("回の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title(f"10枚の最大に1割を足すと、届かない回は{out['main']['short_pct'][0]}%")
    save(fig, "a3585_distribution.png", SRC + "。800枚より小さい見込みは軸の外")

    # ---- 図2：見る枚数ごとの届かない割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); w = .36
    for j, (nm, col, lab) in enumerate((("1割", BROWN, "最大に1割を足す（どの枚数でも同じ割合）"), ("1÷枚数", BLUE, "最大に「1÷枚数」を足す"))):
        rr = [r for r in rows if r["rule"] == nm]; xs = np.arange(4) + (j - .5) * w * 1.08
        ax.bar(xs, [r["short_pct"][0] for r in rr], width=w, color=col, label=lab)
        for xi, r in zip(xs, rr):
            ax.plot([xi - w / 2, xi + w / 2], [r["formula_short_pct"]] * 2, color=INK, ls=":", lw=1.8)
            ax.text(xi, r["short_pct"][0] + 1.3, f"{r['short_pct'][0]:.1f}%", ha="center", fontsize=9.5)
    ax.plot([], [], color=INK, ls=":", lw=1.8, label="式の値")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}枚" for n in NS]); ax.set_xlabel("見えた札の枚数"); ax.set_ylabel("本当の枚数に届かない回（%）")
    ax.set_ylim(0, 78); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("同じ1割でも、届かない回は見えた枚数で大きく動く")
    save(fig, "a3585_by_cards.png", SRC)

    # ---- 図3：足す割合を動かす ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4)); st = {5: ":", 10: "-", 20: "--", 40: "-."}
    for ax, key, yl, tt in ((axes[0], "short", "本当の枚数に届かない回（%）", "多く足すほど、届かない回は減る"), (axes[1], "miss", "外れの平均（%）", "外れは途中でいちばん小さく、あとは増える")):
        for n in NS:
            ax.plot(grid, [s[f"{key}_n{n}"] for s in sweep], color=BROWN, ls=st[n], lw=2.4 if n == 10 else 1.5, label=f"{n}枚")
        ax.axvline(10, color=GRAY, lw=1); ax.text(10.8, ax.get_ylim()[1] * .965, "1割", color=INK, fontsize=9)
        ax.set_xlim(0, 70); ax.set_ylim(0, None); ax.set_xlabel("最大の番号に足す割合（%）"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[0].legend(frameon=False, fontsize=9.5, title="見えた札")
    fig.tight_layout()
    save(fig, "a3585_add_sweep.png", "出典：作成者が置いた架空のデータ（記事3585）。番号札2,000枚の架空の場を、全部の番号を足して計算した値")
    (RES / "a3585_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
