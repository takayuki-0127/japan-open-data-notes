"""記事3316：10台の動く割合を1日ごとに見たときの、低い方から1割の日"""
import csv, json, resource, time
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3309）"
SEEDS = [330901, 330902, 330903, 330904, 330905]
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def remake(rows):
    """作り直しの値と、いちばん小さい値・大きい値"""
    OUT["remake"] = {"runs": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}}


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def wait_list(W, who=None):
    """数える時間の中で止まった回の、直し待ち（分）"""
    m = (W["stop"] >= WARM) & (W["stop"] < END)
    if who is not None:
        m = m & np.isin(W["who"], who)
    return (W["begin"] - W["stop"])[m]


def wait_mean(W, who=None):
    return boot_band(lambda s, c: s / c, *waits(W, who))


def wait_times(A, B, who=None):
    """待ちの平均の比 A÷B"""
    return boot_band(lambda a, b, c, d: a / b / (c / d), *waits(A, who), *waits(B, who))


def bar_err(ax, x, t, **k):
    ax.errorbar(x, t[0], yerr=[[t[0] - t[1]], [t[2] - t[0]]], ecolor=INK, elinewidth=1, capsize=3, fmt="none", **k)



def low_line(D, q=.1, reps=500):
    """D［日×回］をまとめて低い順に並べた分位点と、回を選び直した幅"""
    g = np.random.default_rng(1); n = D.shape[1]; z = [q_inv(D[:, g.integers(0, n, n)], q) for _ in range(reps)]
    return [float(q_inv(D, q)), float(np.quantile(z, .025)), float(np.quantile(z, .975))]


def swing(D):
    """1日の振れ（標準偏差）と幅"""
    return pack(boot_band(lambda a, b: np.sqrt(b - a * a), D.mean(0), (D ** 2).mean(0)))


def row(D):
    m, l, s = mean_band(D.mean(0)), low_line(D), swing(D)
    return {"mean": m[0], "mean_low": m[1], "mean_high": m[2], "tenth": l[0], "low": l[1], "high": l[2], "swing": s[0], "swing_low": s[1], "swing_high": s[2]}


def main():
    t0 = time.time(); check(); W = watch(*make_field(10)); D = daily_pct(W); low = np.sort(D, None)[:D.size // 10]
    OUT["main"] = {"days": int(D.size), "mean": pack(mean_band(D.mean(0))), "tenth": low_line(D), "gap_mean_tenth": float(D.mean() - q_inv(D, .1)), "q05": float(q_inv(D, .05)), "q50": float(q_inv(D, .5)), "q90": float(q_inv(D, .9)), "lowest": float(D.min()), "highest": float(D.max()),
                   "mean_of_low_tenth_days": float(low.mean()), "swing": swing(D), "under_70_pct": pack(mean_band(100 * (D < 70).mean(0))), "under_mean_pct": float(100 * (D < D.mean()).mean()), "next_day_link": float(np.corrcoef(D[:-1].ravel(), D[1:].ravel())[0, 1])}
    after = D[1:][D[:-1] <= q_inv(D, .1)]; OUT["main"]["low_again_next_day_pct"] = float(100 * (after <= q_inv(D, .1)).mean())
    d0 = 100 - 100 * inside(W["stop"], W["back"], 0, DAY).sum(0) / (10 * DAY); OUT["first_day_all_running"] = {"mean": pack(mean_band(d0)), "tenth": low_line(d0[None]), "days": RUNS}
    e = np.arange(46, 101, 1.); h = np.histogram(D, e)[0]; write_csv(DATA / "days_by_pct.csv", [{"from": float(a), "to": float(a + 1), "days": int(n)} for a, n in zip(e[:-1], h)])
    write_csv(DATA / "first_run_days.csv", [{"day": i + 1, "up_pct": float(v)} for i, v in enumerate(D[:, 0])]); print("主", round(time.time() - t0), flush=True)
    # ---- 何日ならすか ----
    av = []
    for k in (1, 2, 3, 5, 7, 14, 21, 42):
        z = D[:DAYS // k * k].reshape(DAYS // k, k, RUNS).mean(1); l = low_line(z); av.append({"days": k, "tenth": l[0], "low": l[1], "high": l[2], "swing": float(z.std())})
    OUT["by_days"] = av; write_csv(RES / "by_days.csv", av)
    # ---- 台の数・時間の形 ----
    X = {10: D}; nn = []
    for n in (1, 2, 5, 8, 10, 15): X[n] = D if n == 10 else daily_pct(watch(*make_field(n))); nn.append({"machines": n, "formula_mean": by_formula(n)["up"], **row(X[n])})
    OUT["by_machines"] = nn; write_csv(RES / "by_machines.csv", nn)
    sh = [{"shape": nm, **row(daily_pct(watch(*make_field(10, **k))))} for nm, k in (("右に長い形（主）", {}), ("直す時間がいつも6分", dict(fix_shape=always)), ("直す時間が2分と22分", dict(fix_shape=two_kinds)), ("動く時間が30〜90分", dict(run_shape=even_half)))]
    OUT["by_shape"] = sh; write_csv(RES / "by_shape.csv", sh); print("置き方", round(time.time() - t0), flush=True)
    re = []
    for s in SEEDS: z = daily_pct(watch(*make_field(10, seed=s))); re.append({"seed": s, "mean": float(z.mean()), "tenth": float(q_inv(z, .1)), "mean_of_low_tenth_days": float(np.sort(z, None)[:z.size // 10].mean()), "swing": float(z.std()), "under_70_pct": float(100 * (z < 70).mean())})
    remake(re); M = OUT["main"]
    # ---- 図1：日の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.9)); ax.bar(e[:-1] + .5, 100 * h / D.size, 1, color=BLUE, edgecolor="w", lw=.4); top = 100 * h.max() / D.size
    ax.axvline(M["tenth"][0], color=INK, ls=":", lw=1.6, label="低い方から1割の線 %s%%" % say(M["tenth"][0], 1)); ax.axvline(M["mean"][0], color=INK, lw=1.3, label="平均 %s%%" % say(M["mean"][0], 1)); ax.set(xlabel="1日の動く割合（%、1ポイント刻み）", ylabel="日の割合（%）", ylim=(0, top * 1.12), xlim=(46, 100)); ax.legend(frameon=False, loc="upper left"); ax.set_title("平均は約8割でも、低い方から1割の日は約7割"); save(fig, "a3316_days.png", SRC + "。10台、16,800日（42日×400回）")
    # ---- 図2：台の数 ----
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8)); xs = np.arange(len(nn))
    for z, k, lo, hi in ((ax[0], "tenth", "low", "high"), (ax[1], "swing", "swing_low", "swing_high")):
        z.bar(xs, [r[k] for r in nn], .6, color=BLUE)
        for i, r in enumerate(nn): bar_err(z, i, (r[k], r[lo], r[hi])); z.text(i, (r[k] - 6.5) if k == "tenth" else r[hi] + .18, say(r[k], 1), ha="center", fontsize=10, color="w" if k == "tenth" else INK)
        z.set_xticks(xs, ["%d台" % r["machines"] for r in nn]); z.set_xlabel("受け持つ台の数")
    ax[0].plot(xs, [r["mean"] for r in nn], ls="none", marker="D", ms=7, markerfacecolor="w", markeredgecolor=INK, label="平均"); ax[0].set(ylim=(0, 112), ylabel="動く割合（%）"); ax[0].set_title("棒は低い方から1割の線"); ax[0].legend(frameon=False, loc="upper right"); ax[1].set(ylim=(0, 9.5), ylabel="1日の振れ（標準偏差、ポイント）"); ax[1].set_title("1日の振れは、2台より先で大きくなる"); fig.tight_layout(); save(fig, "a3316_by_machines.png", SRC + "。42日×400回。細い線は95%の幅")
    # ---- 図3：何日ならすか ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); xs = np.arange(len(av)); ax.bar(xs, [r["tenth"] for r in av], .62, color=BLUE)
    for i, r in enumerate(av): bar_err(ax, i, (r["tenth"], r["low"], r["high"])); ax.text(i, r["tenth"] - 6, say(r["tenth"], 1), ha="center", color="w", fontsize=10)
    ax.axhline(M["mean"][0], color=INK, lw=1.2, label="全部の日の平均 %s%%" % say(M["mean"][0], 1)); ax.set_xticks(xs, ["%d日" % r["days"] for r in av]); ax.set(ylim=(0, 98), xlabel="何日を1つにまとめて平均するか", ylabel="低い方から1割の線（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("長くならすほど、低い日は見えなくなる"); save(fig, "a3316_by_days.png", SRC + "。10台。5日は、はじめの40日を8つに分けた値。細い線は95%の幅")
    finish("a3316_main.json", t0)


if __name__ == "__main__":
    main()
