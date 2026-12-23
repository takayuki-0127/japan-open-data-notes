"""記事3314：直す時間がいつも6分のときと、2分と22分のときの直し待ち"""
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


SHAPES = {"always": always, "two_kinds": two_kinds, "long_tail": long_tail}
LAB = {"always": "いつも6分", "two_kinds": "8割が2分・2割が22分", "long_tail": "右に長い形"}


def no_wait(n, shape):
    """式：待たずに済む止まりの割合（%）。手が空いてから次に空くまでの続けて直す回数の、はじめの1回だけが待たない"""
    q = by_formula(n, shape=shape); return float((100 - q["busy"]) * (n / RUN) / (q["busy"] / 100 / FIX))


def look(W):
    w = wait_list(W); s, c = waits(W); m = (W["stop"] >= WARM) & (W["stop"] < END); z = ((W["begin"] <= W["stop"]) & m).sum(0)
    return {"wait": pack(wait_mean(W)), "up": pack(mean_band(running_pct(W))), "hand_busy": pack(mean_band(busy_pct(W))), "no_wait_pct": pack(boot_band(lambda a, b: 100 * a / b, z, c)), "median": float(q_inv(w, .5)), "q90": float(q_inv(w, .9)), "q99": float(q_inv(w, .99)), "over_30_pct": float(100 * (w > 30).mean()), "stops_per_day": float(c.mean() / DAYS)}


def main():
    t0 = time.time(); check(); W = {k: watch(*make_field(10, fix_shape=f)) for k, f in SHAPES.items()}; A, B = W["always"], W["two_kinds"]
    OUT["main"] = {k: look(x) for k, x in W.items()} | {"times": pack(wait_times(B, A)), "wait_diff": pack(boot_band(lambda a, b, c, d: a / b - c / d, *waits(B), *waits(A))), "up_diff": pack(mean_band(running_pct(A) - running_pct(B)))}
    M = OUT["main"]; M["q90_times"] = M["two_kinds"]["q90"] / M["always"]["q90"]; M["q99_times"] = M["two_kinds"]["q99"] / M["always"]["q99"]
    OUT["formula"] = {k: by_formula(10, shape=k) | {"no_wait_pct": no_wait(10, k)} for k in SHAPES}; OUT["formula"]["times"] = OUT["formula"]["two_kinds"]["wait"] / OUT["formula"]["always"]["wait"]
    line = np.arange(0, 91, 2.); tail = {k: [float(100 * (wait_list(x) > v).mean()) for v in line] for k, x in W.items()}
    write_csv(DATA / "wait_over.csv", [{"minutes": float(v), **{k + "_pct": tail[k][i] for k in tail}} for i, v in enumerate(line)]); del W, A, B
    # ---- 台の数（式と、数えた値） ----
    rows = []
    for n in (2, 3, 5, 8, 10, 12, 15, 20, 30):
        a, b = by_formula(n, shape="always"), by_formula(n, shape="two_kinds"); r = {"machines": n, "formula_always": a["wait"], "formula_two": b["wait"], "formula_diff": b["wait"] - a["wait"], "formula_times": b["wait"] / a["wait"], "formula_busy_always": a["busy"], "formula_busy_two": b["busy"]}
        X = [watch(*make_field(n, fix_shape=f)) for f in (always, two_kinds)]; q = wait_times(X[1], X[0]); w = [wait_list(x) for x in X]
        rows.append(r | {"counted_always": wait_mean(X[0])[0], "counted_two": wait_mean(X[1])[0], "counted_times": q[0], "low": q[1], "high": q[2], "q90_always": float(q_inv(w[0], .9)), "q90_two": float(q_inv(w[1], .9))}); del X, w
    OUT["by_machines"] = rows; write_csv(RES / "by_machines.csv", rows); print("台の数", round(time.time() - t0), flush=True)
    # ---- 動く時間の形 ----
    sh = []
    for nm, f in (("右に長い形（主）", long_tail), ("30〜90分のどこも同じ", even_half), ("いつも60分", always)):
        X = [watch(*make_field(10, run_shape=f, fix_shape=g)) for g in (always, two_kinds)]; a, b = (wait_mean(x)[0] for x in X); q = wait_times(X[1], X[0]) if a > 1e-6 else (None,) * 3
        sh.append({"run_shape": nm, "always": a, "two_kinds": b, "times": q[0], "low": q[1], "high": q[2]})
    OUT["by_run_shape"] = sh; write_csv(RES / "by_run_shape.csv", [{k: "" if v is None else v for k, v in r.items()} for r in sh])
    re = []
    for s in SEEDS:
        X = [watch(*make_field(10, seed=s, fix_shape=f)) for f in (always, two_kinds)]; a, b = (np.divide(*[z.sum() for z in waits(x)]) for x in X); w = [wait_list(x) for x in X]
        re.append({"seed": s, "always": float(a), "two_kinds": float(b), "times": float(b / a), "up_diff": float((running_pct(X[0]) - running_pct(X[1])).mean()), "q90_always": float(q_inv(w[0], .9)), "q90_two": float(q_inv(w[1], .9)), "no_wait_always": float(100 * (w[0] <= 0).mean()), "no_wait_two": float(100 * (w[1] <= 0).mean())})
    remake(re)
    # ---- 図1：平均・90%点・待たない割合 ----
    sty = {"always": dict(color="w", edgecolor=BLUE, lw=1.8), "long_tail": dict(color=BLUE), "two_kinds": dict(color=ORANGE)}; fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw={"width_ratios": [2, 1.15]})
    for j, k in enumerate(sty):
        for i, t in enumerate((M[k]["wait"], M[k]["q90"])):
            v = t[0] if i == 0 else t; x = i + (j - 1) * .27; ax[0].bar(x, v, .25, label=LAB[k] if i == 0 else None, **sty[k]); ax[0].text(x, v + .8, say(v, 1), ha="center", fontsize=10)
            if i == 0: bar_err(ax[0], x, t)
        t = M[k]["no_wait_pct"]; ax[1].bar(j, t[0], .6, **sty[k]); bar_err(ax[1], j, t); ax[1].text(j, t[0] + .9, say(t[0], 1), ha="center", fontsize=10)
    ax[0].set_xticks((0, 1), ("待ちの平均", "待ちの90%点")); ax[0].set(ylim=(0, 41), ylabel="直し待ち（分）"); ax[0].legend(frameon=False, loc="upper left", title="直す時間（どれも平均6分）", alignment="left"); ax[0].set_title("待ちは、2分と22分の方が長い")
    ax[1].set_xticks(range(3), ("いつも\n6分", "右に\n長い形", "2分と\n22分")); ax[1].set(ylim=(0, 41), ylabel="待たずに済む止まりの割合（%）"); ax[1].set_title("待たずに済む回も多い"); fig.tight_layout(); save(fig, "a3314_wait_and_no_wait.png", SRC + "。10台、動く時間は平均60分。42日×400回。細い線は95%の幅")
    # ---- 図2：台の数 ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8)); N = [r["machines"] for r in rows]
    ax[0].plot(N, [r["formula_times"] for r in rows], color=GRAY, lw=2, label="式の値"); ax[0].errorbar(N, [r["counted_times"] for r in rows], yerr=[[r["counted_times"] - r["low"] for r in rows], [r["high"] - r["counted_times"] for r in rows]], fmt="o", ms=6, color=ORANGE, ecolor=INK, elinewidth=1, capsize=3, label="数えた値")
    ax[0].axhline(1, color=INK, ls=":", lw=1.2, label="1倍（同じ）"); ax[0].set(ylim=(0, 3), xlabel="受け持つ台の数", ylabel="待ちの平均の倍（2分と22分 ÷ いつも6分）"); ax[0].set_title("倍は、台が増えるほど1に近づく")
    for r in rows:
        if r["machines"] in (2, 5, 10, 15, 20, 30): ax[0].text(r["machines"] + .3, r["counted_times"] + .13, say(r["counted_times"], 2), fontsize=9)
    ax[1].plot(N, [r["counted_always"] for r in rows], color=BLUE, marker="o", markerfacecolor="w", lw=1.8, label="いつも6分"); ax[1].plot(N, [r["counted_two"] for r in rows], color=ORANGE, marker="s", ms=5, ls="--", lw=1.8, label="8割が2分・2割が22分")
    ax[1].set(ylim=(0, 125), xlabel="受け持つ台の数", ylabel="直し待ちの平均（分、数えた値）"); ax[1].set_title("待ちそのものは、どちらも長くなる")
    for z in ax: z.legend(frameon=False, loc="upper right" if z is ax[0] else "upper left"); z.set_xticks((2, 5, 10, 15, 20, 30)); z.set_xlim(0, 32)
    fig.tight_layout(); save(fig, "a3314_by_machines.png", SRC + "。動く時間は平均60分、直す時間は平均6分。42日×400回")
    # ---- 図3：待ちの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for k, kw in (("always", dict(color=BLUE, ls="--", marker="o", markerfacecolor="w", markevery=5)), ("long_tail", dict(color=BLUE)), ("two_kinds", dict(color=ORANGE))): ax.plot(line, tail[k], lw=2, label=LAB[k], **kw)
    ax.set(xlabel="待った時間（分）", ylabel="その時間より長く待った止まりの割合（%）", xlim=(0, 90), ylim=(0, 85)); ax.legend(frameon=False, title="直す時間（どれも平均6分）", alignment="left"); ax.set_title("2分と22分では、待つ回は減るが、長い待ちが増える"); save(fig, "a3314_wait_over.png", SRC + "。10台、動く時間は平均60分。42日×400回")
    finish("a3314_main.json", t0)


if __name__ == "__main__":
    main()
