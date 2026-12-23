"""記事3315：短くたびたび止まる台と、歩く時間"""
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


WALK, CUT, N8 = .4, 3, 8                 # 隣の台まで歩く時間（分）、動く時間・直す時間を何分の1にするか、台の数


def pair(n=N8, walk=WALK, cut=CUT, rule="order", walk_short=None, seed=FIELD_SEED, **k):
    """60分・6分の台と、どちらも cut 分の1の台"""
    return (watch(*make_field(n, seed=seed, **k), walk=walk, rule=rule), watch(*make_field(n, run=RUN / cut, fix=FIX / cut, seed=seed, **k), walk=walk if walk_short is None else walk_short, rule=rule))


def day(W):
    """1日480分の手の使い方（分）"""
    a = inside(W["go"], W["begin"]).sum(0) / DAYS; b = inside(W["begin"], W["back"]).sum(0) / DAYS
    return {"walk": pack(mean_band(a)), "fix": pack(mean_band(b)), "spare": pack(mean_band(DAY - a - b))}


def look(W):
    return {"up": pack(mean_band(running_pct(W))), "wait": pack(wait_mean(W)), "hand_busy": pack(mean_band(busy_pct(W))), "stops_per_day": float(waits(W)[1].mean() / DAYS), "walk_once": float((W["begin"] - W["go"])[(W["stop"] >= WARM) & (W["stop"] < END)].mean()), "day": day(W)}


def main():
    t0 = time.time(); check(); A, B = pair(); Z = pair(walk=0.); gap = lambda X: mean_band(running_pct(X[0]) - running_pct(X[1]))
    f = by_formula(N8); OUT["formula_no_walk"] = {"long": f, "short": by_formula(N8, run=RUN / CUT, fix=FIX / CUT)}
    OUT["main"] = {"long": look(A), "short": look(B), "gap": pack(gap((A, B))), "no_walk": {"long": look(Z[0]), "short": look(Z[1]), "gap": pack(gap(Z))}, "loss_long": pack(mean_band(running_pct(Z[0]) - running_pct(A))), "loss_short": pack(mean_band(running_pct(Z[1]) - running_pct(B)))}
    S = watch(*make_field(N8), walk=WALK * CUT); OUT["same_by_scale"] = {"up_60_6_walk_1.2": pack(mean_band(running_pct(S)))}; del S
    write_csv(DATA / "runs_up.csv", [{"run": i + 1, "long": float(a), "short": float(b)} for i, (a, b) in enumerate(zip(running_pct(A), running_pct(B)))]); print("主", round(time.time() - t0), flush=True)
    # ---- 歩く時間 ----
    wk = []
    for w in (0., .1, .2, .4, .6, .8, 1.):
        X = (A, B) if w == WALK else Z if w == 0 else pair(walk=w); g = gap(X); a, b = (mean_band(running_pct(x)) for x in X)
        wk.append({"walk": w, "long": a[0], "long_low": a[1], "long_high": a[2], "short": b[0], "short_low": b[1], "short_high": b[2], "gap": g[0], "low": g[1], "high": g[2]})
    OUT["by_walk"] = wk; write_csv(RES / "by_walk.csv", wk); del Z, X; print("歩く時間", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    rows = []
    for nm, kind, k in (("8台・3分の1・0.4分（主）", "order", None), ("3台", "order", dict(n=3)), ("5台", "order", dict(n=5)), ("12台", "order", dict(n=12)), ("2分の1（30分・3分）", "order", dict(cut=2)), ("6分の1（10分・1分）", "order", dict(cut=6)),
                        ("直す時間にばらつきなし", "order", dict(fix_shape=always)), ("動く時間が平均の0.5〜1.5倍", "order", dict(run_shape=even_half)), ("歩く時間も3分の1", "order", dict(walk_short=WALK / CUT)), ("近い台から直す", "near", dict(rule="near"))):
        X = (A, B) if k is None else pair(**k); g = gap(X); rows.append({"setting": nm, "rule": kind, "long": float(running_pct(X[0]).mean()), "short": float(running_pct(X[1]).mean()), "gap": g[0], "low": g[1], "high": g[2], "wait_long": wait_mean(X[0])[0], "wait_short": wait_mean(X[1])[0]}); del X
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows); print("置き方", round(time.time() - t0), flush=True)
    re = []
    for s in SEEDS:
        X = pair(seed=s); a, b = (running_pct(x) for x in X); w = [np.divide(*[z.sum() for z in waits(x)]) for x in X]; re.append({"seed": s, "long": float(a.mean()), "short": float(b.mean()), "gap": float((a - b).mean()), "wait_long": float(w[0]), "wait_short": float(w[1])})
    remake(re); M = OUT["main"]
    # ---- 図1：歩く時間と動く割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 5)); X = [r["walk"] for r in wk]
    for k, c, ls, mk, nm in (("long", BLUE, "--", "o", "60分動いて6分で直る台"), ("short", ORANGE, "-", "s", "20分動いて2分で直る台")):
        ax.errorbar(X, [r[k] for r in wk], yerr=[[r[k] - r[k + "_low"] for r in wk], [r[k + "_high"] - r[k] for r in wk]], color=c, ls=ls, marker=mk, lw=2, ecolor=INK, elinewidth=1, capsize=3, label=nm)
    for r in wk:
        if r["walk"] in (0., .4, 1.):
            ax.text(r["walk"] + .015, r["long"] + 2.2, say(r["long"], 1), color=BLUE, fontsize=9.5)
            ax.text(r["walk"] + .015, r["short"] - 5.2, say(r["short"], 1), color=ORANGE, fontsize=9.5)
    ax.set(ylim=(0, 100), xlim=(-.03, 1.09), xlabel="隣の台まで歩く時間（分）", ylabel="8台の動く割合（%）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("歩く時間が0分なら同じ、長いほど差が開く"); save(fig, "a3315_by_walk.png", SRC + "。輪に並んだ8台を止まった順に直す。42日×400回。細い線は95%の幅")
    # ---- 図2：1日の手の使い方 ----
    fig, ax = plt.subplots(figsize=(9.6, 3.9)); parts = (("fix", "直す"), ("walk", "歩く"), ("spare", "手が空く"))
    for y, (k, c) in ((1, ("long", BLUE)), (0, ("short", ORANGE))):
        x = 0
        for p, nm in parts:
            v = M[k]["day"][p][0]; kw = {"fix": dict(color=c), "walk": dict(color="w", edgecolor=INK, hatch="///"), "spare": dict(color="w", edgecolor=INK)}[p]; ax.barh(y, v, .52, left=x, lw=1, **kw)
            ax.text(x + v / 2, y, "%s\n%s分" % (nm, say(v, 1)), ha="center", va="center", fontsize=10, color="w" if p == "fix" else INK, bbox=dict(fc="w", ec="none", pad=1.5) if p == "walk" else None); x += v
    ax.set_yticks((1, 0), ("60分動いて\n6分で直る台", "20分動いて\n2分で直る台")); ax.set(xlim=(0, 480), xlabel="1日480分の、手の使い方（分）"); ax.set_xticks(range(0, 481, 60)); ax.set_title("短くたびたび止まる台では、歩く時間が増える")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="直す（60分・6分の台）"), Patch(color=ORANGE, label="直す（20分・2分の台）"), Patch(fc="w", ec=INK, hatch="///", label="歩く"), Patch(fc="w", ec=INK, label="手が空く")], frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.47, -.2)); save(fig, "a3315_hand_in_a_day.png", SRC + "。8台、隣の台まで0.4分。42日×400回の1日の平均", y=-.13)
    # ---- 図3：置き方ごとの差 ----
    fig, ax = plt.subplots(figsize=(10, 5.4)); Y = np.arange(len(rows))[::-1]
    for y, r in zip(Y, rows):
        ax.barh(y, r["gap"], .58, color=GREEN if r["rule"] == "near" else ORANGE); ax.errorbar(r["gap"], y, xerr=[[r["gap"] - r["low"]], [r["high"] - r["gap"]]], ecolor=INK, elinewidth=1, capsize=3, fmt="none"); ax.text(max(r["high"], 0) + .25, y, ("−" if r["gap"] < 0 else "") + say(abs(r["gap"]), 2), va="center", fontsize=9.5)
    ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_yticks(Y, [r["setting"] for r in rows]); ax.set_xlim(-.6, max(r["high"] for r in rows) + 2); ax.set_xlabel("動く割合が低くなる分（ポイント、60分・6分の台との差）"); ax.legend(handles=[Patch(color=ORANGE, label="止まった順に直す"), Patch(color=GREEN, label="近い台から直す")], frameon=False, loc="lower right"); ax.set_title("差は、台の数と何分の1かで大きく変わる"); save(fig, "a3315_by_setting.png", SRC + "。書いていない所は8台・3分の1・隣まで0.4分。細い線は95%の幅")
    finish("a3315_main.json", t0)


if __name__ == "__main__":
    main()
