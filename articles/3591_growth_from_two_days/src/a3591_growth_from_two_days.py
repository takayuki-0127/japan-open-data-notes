"""3591 1,500番から2,000番へ増えた2つの日に5枚ずつ見て、見込みの差で増えた分を出すと、増えたのに「減った」と出る回と、増えた分を2倍より多く見る回は、それぞれ何%あるのか？（通し番号）

2つの日を別々の乱数で見る。どちらも最大から直した見込みを出し、その差を増えた分とする。
"""
import json
from common import *

NO = 3591                                 # 記事の番号（場面の乱数の種）
REMAKES = [(358500 + i, 100 + i) for i in range(1, 6)]      # 作り直し5通り（場の種、場面の乱数の番号）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空のデータ（%s）"


def rng(k):
    return np.random.default_rng([NO, k])


def B(v):
    """平均と幅［平均, 下, 上］"""
    return list(mean_band(v))


def P(v):
    """割合・外れを%で［平均, 下, 上］"""
    return [100 * t for t in mean_band(v)]


def span(vals):
    return [float(min(vals)), float(max(vals))]


def r2(v, nd=2):
    return "%.*f" % (nd, round_half_up(v, nd))


def bars(q):
    """幅つきの図のための、上下の長さ"""
    q = np.asarray(q, float).reshape(-1, 3); return np.array([q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]])


def cell(v):
    """名前の中にコンマがあるときは、引用符で囲む"""
    return '"%s"' % v if isinstance(v, str) and "," in v else str(v)


def wcsv(path, rows):
    """値が［平均, 下, 上］の列は、_low・_high の列に分けて書く"""
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if isinstance(v, list): q[k], q[k + "_low"], q[k + "_high"] = v
            else: q[k] = v
        out.append(q)
    ks = list(out[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in out:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else "" if r[k] is None else cell(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


OLD, NEW, SEE = 1500, 2000, 5             # 1つ目の日の枚数、2つ目の日の枚数、1日に見る枚数


def raw_max(x):
    return x.max(1).astype(float)


def gap_of(k=0, a=OLD, b=NEW, n=SEE, est=from_max):
    """2つの日を別々に見て、見込みの差を出す"""
    return est(pick_cards(rng(1000 + k).random((RUNS, n)), b)) - est(pick_cards(rng(k).random((RUNS, n)), a))


def measure(d, t):
    return {"down_pct": P(d < 0), "same_pct": P(d == 0), "over_twice_pct": P(d > 2 * t), "within_half_pct": P(np.abs(d - t) <= t / 2), "mean_growth": B(d), "q10": float(q_inv(d, .1)), "q50": float(q_inv(d, .5)), "q90": float(q_inv(d, .9))}


def share_of_max(total, n):
    """いちばん大きい番号が 1〜total のそれぞれになる割合（式）"""
    v = np.arange(0, total + 1, dtype=float); c = np.ones(total + 1)
    for i in range(n): c *= np.clip(v - i, 0, None) / (total - i)
    return np.diff(c)


def by_sum(a=OLD, b=NEW, n=SEE, est=from_max):
    """計算：2つの日の最大の番号の組を全部足して、減ったと出る割合、2倍より多く見る割合、±5割に入る割合を出す（最大から直した見込みか、直さない最大）"""
    m = 1 if est is raw_max else 1 + 1 / n                                  # 最大の番号に掛ける数
    pa, pb = share_of_max(a, n), share_of_max(b, n); va, vb = np.arange(1, a + 1), np.arange(1, b + 1); f = np.cumsum(pb)
    down = float((pa * np.concatenate([[0.], f])[va - 1]).sum())            # 2つ目の日の最大のほうが小さい
    line = np.floor(va + 2 * (b - a) / m + 1e-9).astype(int)      # この番号より大きいと、差が2倍を超える
    up_to = np.concatenate([[0.], f]); low = np.ceil(va + .5 * (b - a) / m - 1e-9).astype(int); high = np.floor(va + 1.5 * (b - a) / m + 1e-9).astype(int)
    half = float((pa * (up_to[np.minimum(high, b)] - up_to[np.minimum(low - 1, b)])).sum())
    return 100 * down, 100 * float((pa * (1 - f[np.minimum(line, b) - 1])).sum()), 100 * half


def main():
    out = start_results(); d = gap_of(); M = measure(d, NEW - OLD); s = by_sum(); out["main"] = {**M, "down_by_sum_pct": s[0], "over_twice_by_sum_pct": s[1], "within_half_by_sum_pct": s[2]}
    rem = []
    for _, k in REMAKES:
        q = measure(gap_of(k), NEW - OLD); rem.append({"remake": k, **{t: q[t][0] for t in ("down_pct", "over_twice_pct", "within_half_pct", "mean_growth")}})
    out["remake"] = {t: span([q[t] for q in rem]) for t in rem[0] if t != "remake"}
    def row(name, a=OLD, b=NEW, n=SEE, est=from_max):
        q = {"name": name, "old": a, "new": b, "cards": n, **measure(gap_of(0, a, b, n, est), b - a)}
        q["down_by_sum_pct"], q["over_twice_by_sum_pct"], q["within_half_by_sum_pct"] = (None,) * 3 if est is from_mean else by_sum(a, b, n, est)
        return q
    cards = [row("%d枚ずつ" % n, n=n) for n in (3, 5, 10, 20, 40)]; grow = [row("増えた分%d枚" % (b - OLD), b=b) for b in (1600, 1750, 2000, 2500, 3000)]
    size = [row("札500枚（375→500）", 375, 500), row("札10,000枚（7,500→10,000）", 7500, 10000)]; how = [row("平均の2倍", est=from_mean), row("平均の2倍・20枚ずつ", n=20, est=from_mean), row("直さない最大の番号", est=raw_max)]
    out.update(by_cards=cards, by_growth=grow, by_total=size, by_estimate=how); finish(out, "a3591_main.json")
    wcsv(RES / "other_settings.csv", cards + grow + size + how); wcsv(RES / "remake.csv", rem)
    a, b = pick_cards(rng(0).random((RUNS, SEE)), OLD), pick_cards(rng(1000).random((RUNS, SEE)), NEW); wcsv(DATA / "first_1000_runs.csv", [{"run": i + 1, "max_day1": int(a[i].max()), "max_day2": int(b[i].max()), "growth": float(d[i])} for i in range(1000)])

    src = SRC % "乱数の種 3591"
    # 図1：差の分布
    edges = np.arange(-1900, 2450, 100); h = 100 * np.histogram(d, edges)[0] / RUNS; assert d.min() >= edges[0] and d.max() < edges[-1]
    fig, ax = plt.subplots(figsize=(9.2, 4.9)); ax.bar(edges[:-1], h, 100, align="edge", color=LIGHT, edgecolor="white", lw=.6); top = h.max()
    for v, t in ((0, ""), (500, "本当の増えた分\n500枚"), (1000, "")):
        ax.axvline(v, color=INK, lw=1.8 if v == 500 else 1.1, ls="-" if v == 500 else "--")
        if t: ax.text(v - 15, top * 1.22, t, fontsize=10, va="top", ha="right")
    ax.text(-60, top * .75, "「減った」と出る回\n%s%%" % r2(M["down_pct"][0]), ha="right", fontsize=11, color=BLUE); ax.text(1060, top * .75, "2倍より多く見る回\n%s%%" % r2(M["over_twice_pct"][0]), fontsize=11, color=BLUE)
    ax.set_xlim(-1300, 2100); ax.set_ylim(0, top * 1.25); ax.set_xticks(range(-1000, 2001, 500)); ax.set_xticklabels([format(v, ",") for v in range(-1000, 2001, 500)]); ax.set_xlabel("見込みの差で出した、増えた分（枚）"); ax.set_ylabel("回の割合（%、100枚きざみ）")
    ax.set_title("5枚ずつでは、増えた分の見込みが両側に大きく散る"); save(fig, "a3591_growth_spread.png", src + "。100,000回。破線は0枚と1,000枚（2倍）")

    # 図2：枚数と増えた分
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True)
    for ax, rows, lab, xl, t in ((axes[0], cards, [q["cards"] for q in cards], "1日に見る枚数", "増えた分は500枚"), (axes[1], grow, [format(q["new"] - q["old"], ",") for q in grow], "本当の増えた分（枚）", "見るのは5枚ずつ")):
        w = np.arange(len(rows))
        for dx, k, st, name in ((-.2, "down_pct", dict(color=BLUE), "「減った」と出る回"), (.2, "over_twice_pct", dict(color="white", edgecolor=BLUE, lw=1.5), "2倍より多く見る回")):
            q = [r[k] for r in rows]; ax.bar(w + dx, [v[0] for v in q], .38, label=name, **st)
            for i, v in zip(w, q): ax.text(i + dx, v[0] + .7, r2(v[0], 1 if v[0] >= .1 else 2) if v[0] else "0", ha="center", fontsize=9)
        ax.set_xticks(w); ax.set_xticklabels(lab); ax.set_xlabel(xl); ax.set_title(t, fontsize=12); ax.set_ylim(0, 42)
    axes[0].set_ylabel("100,000回のうちの割合（%）"); axes[1].legend(frameon=False, fontsize=10); fig.suptitle("見る枚数が少ないほど、増えた分が小さいほど、両側に外れやすい", y=1.0); fig.tight_layout(); save(fig, "a3591_cards_and_growth.png", src)

    # 図3：見込みの出し方
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3)); use = [(cards[1], BLUE, "最大から\n直した"), (how[0], ORANGE, "平均の\n2倍"), (how[2], BROWN, "直さない\n最大")]
    for ax, k, t, fmt in ((axes[0], "down_pct", "「減った」と出る回（%）", "%"), (axes[1], "over_twice_pct", "2倍より多く見る回（%）", "%"), (axes[2], "mean_growth", "増えた分の平均（枚）", "枚")):
        for i, (q, c, _) in enumerate(use): v = q[k]; ax.bar(i, v[0], .6, color=c, yerr=bars(v), error_kw=EB); ax.text(i, v[2] + (.35 if fmt == "%" else 9), r2(v[0], 2 if fmt == "%" else 1) + fmt, ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels([u[2] for u in use], fontsize=9.5); ax.set_title(t, fontsize=11.5); ax.set_ylim(0, 27 if fmt == "%" else 640)
    axes[2].axhline(500, color=INK, lw=1.2); axes[2].text(2.4, 507, "本当の500枚", fontsize=9, ha="right"); fig.suptitle("直さない最大は、2倍より多く見る回が減るが、平均が少なく出る", y=1.02); fig.tight_layout(); save(fig, "a3591_estimates.png", src + "。5枚ずつ、100,000回")


if __name__ == "__main__":
    main()
