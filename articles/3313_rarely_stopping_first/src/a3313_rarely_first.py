"""記事3313：あまり止まらない台から直す決まりと、止まった順に直す決まり"""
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


OFTEN, RARE, HALF = 40.0, 120.0, 5       # よく止まる台・あまり止まらない台の動く時間の平均（分）、よく止まる台の数


def three(a=OFTEN, b=RARE, m=HALF, seed=FIELD_SEED, **k):
    """同じ機械・同じ乱数で、止まった順・あまり止まらない台から・よく止まる台から の3通り"""
    T, R = make_field(10, run=[a] * m + [b] * (10 - m), seed=seed, **k); late = np.array([1] * m + [0] * (10 - m))
    return watch(T, R), watch(T, R, rule="rank", rank=late), watch(T, R, rule="rank", rank=1 - late)


def passed(W):
    """先に止まって待っている台を追い越して直した回の割合（%）"""
    s = W["stop"]; later = np.minimum.accumulate(s[::-1], 0)[::-1]; m = (s[:-1] >= WARM) & (s[:-1] < END)
    return float(100 * ((later[1:] < s[:-1]) & m).sum() / m.sum())


def look(W, who):
    w = wait_list(W, who)
    return {"up": pack(mean_band(running_pct(W, who))), "wait": pack(wait_mean(W, who)), "wait_q90": float(q_inv(w, .9)), "wait_q99": float(q_inv(w, .99)), "stops_per_day": float(waits(W, who)[1].mean() / DAYS)}


def main():
    t0 = time.time(); check(); A, B, C = three(); O, L = list(range(HALF)), list(range(HALF, 10)); every = list(range(10))
    names = (("order", A), ("rare_first", B), ("often_first", C)); grp = (("often", O), ("rare", L), ("all", every))
    OUT["main"] = {n: {g: look(W, w) for g, w in grp} | {"hand_busy": pack(mean_band(busy_pct(W))), "passed_pct": passed(W)} for n, W in names}
    u = [running_pct(W) for W in (A, B, C)]
    OUT["main"] |= {"gain": pack(mean_band(u[1] - u[0])), "gain_often_first": pack(mean_band(u[2] - u[0])), "runs_gain_plus_pct": float(100 * (u[1] > u[0]).mean()),
                    "often_wait_times": pack(wait_times(B, A, O)), "rare_wait_times": pack(wait_times(B, A, L)), "gain_often_up": pack(mean_band(running_pct(B, O) - running_pct(A, O))), "gain_rare_up": pack(mean_band(running_pct(B, L) - running_pct(A, L))),
                    "gain_machine_minutes_per_day": pack(mean_band((u[1] - u[0]) / 100 * 10 * DAY))}
    f = by_formula_mixed([OFTEN] * HALF + [RARE] * HALF); OUT["formula_order"] = {"all": float(f.mean()), "often": float(f[0]), "rare": float(f[-1]), "often_wait": float(OFTEN / f[0] * 100 - OFTEN - FIX), "rare_wait": float(RARE / f[-1] * 100 - RARE - FIX)}
    write_csv(DATA / "runs_up.csv", [{"run": i + 1, "order": float(u[0][i]), "rare_first": float(u[1][i]), "often_first": float(u[2][i])} for i in range(RUNS)])
    line = np.arange(0, 61, 2.); tail = {(n, g): [float(100 * (wait_list(W, w) > x).mean()) for x in line] for n, W in names[:2] for g, w in grp[:2]}
    write_csv(DATA / "wait_over.csv", [{"minutes": float(x), **{"%s_%s_pct" % (g, n): tail[n, g][i] for n, g in tail}} for i, x in enumerate(line)])
    print("主", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    rows = []
    for nm, a, b, m, k in (("20分5台と180分5台", 20., 180., 5, {}), ("20分3台と100分7台", 20., 100., 3, {}), ("30分5台と90分5台", 30., 90., 5, {}), ("40分5台と120分5台（主）", 40., 120., 5, {}), ("80分5台と240分5台", 80., 240., 5, {}), ("10台とも60分", 60., 60., 5, {}),
                           ("主で、直す時間がいつも6分", 40., 120., 5, dict(fix_shape=always)), ("主で、直す時間が2分と22分", 40., 120., 5, dict(fix_shape=two_kinds)), ("主で、動く時間が平均の0.5〜1.5倍", 40., 120., 5, dict(run_shape=even_half))):
        X = (A, B, C) if nm.endswith("（主）") else three(a, b, m, **k); v = [running_pct(W) for W in X]; o = list(range(m)); g, h, q = mean_band(v[1] - v[0]), mean_band(v[2] - v[0]), wait_times(X[1], X[0], o)
        rows.append({"setting": nm, "order_up": float(v[0].mean()), "rare_first_gain": g[0], "gain_low": g[1], "gain_high": g[2], "often_first_gain": h[0], "often_low": h[1], "often_high": h[2], "often_wait_times": q[0], "times_low": q[1], "times_high": q[2], "hand_busy_order": float(busy_pct(X[0]).mean())})
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows); print("置き方", round(time.time() - t0), flush=True)
    re = []
    for s in SEEDS:
        X = three(seed=s); v = [running_pct(W) for W in X]; w = [np.divide(*[z.sum() for z in waits(W, O)]) for W in X]
        re.append({"seed": s, "order_up": float(v[0].mean()), "rare_first_up": float(v[1].mean()), "gain": float((v[1] - v[0]).mean()), "gain_often_first": float((v[2] - v[0]).mean()), "often_wait_order": float(w[0]), "often_wait_rare_first": float(w[1]), "often_wait_times": float(w[1] / w[0])})
    remake(re); M = OUT["main"]
    # ---- 図1：3通りの決まり ----
    sty = {"order": dict(color=BLUE), "rare_first": dict(color=PURPLE), "often_first": dict(color="w", edgecolor=INK, lw=1.2)}; lab = {"order": "止まった順", "rare_first": "あまり止まらない台から", "often_first": "よく止まる台から"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for z, key, yl, top, nd in ((ax[0], "up", "動く割合（%）", 118, 1), (ax[1], "wait", "直し待ちの平均（分）", 27, 1)):
        for j, n in enumerate(lab):
            for i, g in enumerate(("often", "rare", "all")):
                t = M[n][g][key]; x = i + (j - 1) * .27; z.bar(x, t[0], .25, label=lab[n] if i == 0 else None, **sty[n]); bar_err(z, x, t); z.text(x, t[2] + top * .012, say(t[0], nd), ha="center", fontsize=9)
        z.set_xticks(range(3), ["よく止まる5台\n（平均40分）", "あまり止まらない5台\n（平均120分）", "10台ぜんぶ"]); z.set(ylim=(0, top), ylabel=yl); z.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3 if key == "up" else 1, columnspacing=1, handlelength=1.4)
    ax[0].set_title("動く割合：10台ぜんぶの差は1ポイント前後"); ax[1].set_title("直し待ち：後に回した台が長く待つ"); fig.tight_layout(); save(fig, "a3313_three_rules.png", SRC + "。直す時間は平均6分。42日×400回。細い線は95%の幅")
    # ---- 図2：置き方ごとの差 ----
    fig, ax = plt.subplots(figsize=(10.5, 5.8)); Y = np.arange(len(rows))[::-1]
    for y, r in zip(Y, rows):
        for v, lo, hi, dy, kw, nm in ((r["rare_first_gain"], r["gain_low"], r["gain_high"], .16, dict(color=PURPLE), "あまり止まらない台から"), (r["often_first_gain"], r["often_low"], r["often_high"], -.16, dict(markerfacecolor="w", markeredgecolor=INK), "よく止まる台から")):
            ax.errorbar(v, y + dy, xerr=[[v - lo], [hi - v]], fmt="o", ms=7, ecolor=INK, elinewidth=1, capsize=3, label=nm if y == Y[0] else None, **kw); right = v >= 0
            ax.text(hi + .07 if right else lo - .07, y + dy, "%s%s" % ("+" if v >= 0 else "−", say(abs(v), 2)), va="center", ha="left" if right else "right", fontsize=9)
    ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_yticks(Y, [r["setting"] for r in rows]); lim = max(r["gain_high"] for r in rows) + .6; ax.set_xlim(min(r["often_low"] for r in rows) - .6, lim); ax.set_ylim(-.6, len(rows) - .1)
    ax.set_xlabel("10台の動く割合の、止まった順との差（ポイント）"); ax.legend(frameon=False, loc="lower left", fontsize=9.5); ax.set_title("どちらの台を先にするかで、差の向きが変わる"); save(fig, "a3313_by_setting.png", SRC + "。直す時間は平均6分。横の細い線は95%の幅")
    # ---- 図3：待ちの長い方 ----
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for z, g, tt in ((ax[0], "often", "よく止まる5台（平均40分）"), (ax[1], "rare", "あまり止まらない5台（平均120分）")):
        for n, ls in (("order", "-"), ("rare_first", "--")): z.plot(line, tail[n, g], color=sty[n]["color"], ls=ls, lw=2, label=lab[n])
        z.set(xlabel="待った時間（分）", xlim=(0, 60), ylim=(0, 80)); z.set_title(tt); z.legend(frameon=False)
    ax[0].set_ylabel("その時間より長く待った止まりの割合（%）"); fig.tight_layout(); save(fig, "a3313_wait_over.png", SRC + "。直す時間は平均6分。42日×400回")
    finish("a3313_main.json", t0)


if __name__ == "__main__":
    main()
