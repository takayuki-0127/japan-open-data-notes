"""3311 30台のうち6台だけが6倍よく止まるとき、その6台を1人に集めるか、3人に2台ずつ散らすか（機械の受け持ち）

3つの持ち場は10台ずつで、手伝い合わない。どちらの割り振りも、同じ番号の機械に同じ乱数を当てる。
式の値と数えた値を並べ、止まりやすさ・直す時間・よく止まる台の数を変えて、向きが逆になる所を探す。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の機械の持ち場（乱数の種 3309）"
REMAKE = tuple(330901 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


MANY, SHORT = 6, 10.0                    # よく止まる台の数（30台のうち）と、その動く時間の平均（分）


def posts(many, short, gather):
    """30台を10台ずつ3つの持ち場へ。持ち場ごとの、動く時間の平均の並び"""
    return [[short] * m + [RUN] * (10 - m) for m in ((many, 0, 0) if gather else (many // 3,) * 3)]


def thirty(gr, seed=FIELD_SEED, **k):
    """3つの持ち場を別々に流す。持ち場ごとに別の機械（番号をずらした乱数）"""
    return [watch(*make_field(10, run=g, seed=seed + 100000 * (j + 1), **k)) for j, g in enumerate(gr)]


def up30(X):
    return sum(running_pct(W) for W in X) / 3


def wait_cols(X, gr=None, v=None):
    """待ちの合計と回数（回ごと）。v を渡すと、動く時間の平均が v の台だけ"""
    if v is None: z = [waits(W) for W in X]
    else: z = [waits(W, [i for i in range(10) if g[i] == v]) for W, g in zip(X, gr) if v in g]
    return sum(a for a, _ in z), sum(b for _, b in z)


def pair(a, b):
    """集める・散らすの待ちの平均と、その比"""
    f = lambda p, q: p / q
    return {"gather": boot_band(f, *a), "scatter": boot_band(f, *b), "times": boot_band(lambda p, q, r, s: p / q / (r / s), *a, *b)}


def formula(many=MANY, short=SHORT, fix=FIX):
    g, s = (float(np.mean([by_formula_mixed(x, fix=fix).mean() for x in posts(many, short, t)])) for t in (True, False))
    return {"often_machines": many, "often_run_mean": float(short), "fix_mean": float(fix), "gather": g, "scatter": s, "diff": g - s}


def formula_wait(many, short, gather, v):
    """式：動く時間の平均が v の台の、待ちの平均（分）。1台ごとの待ち＝動く時間の平均÷動く割合−動く時間の平均−直す時間を、止まりの回数で重みを付けて平均する"""
    z = [(u / 100 / r, r / (u / 100) - r - FIX) for g in posts(many, short, gather) for u, r in zip(by_formula_mixed(g), g) if v is None or r == v]
    return float(sum(c * w for c, w in z) / sum(c for c, _ in z))


def border(f, lo, hi):
    """差が0になる所を挟みうちで探す"""
    a = f(lo) > 0
    for _ in range(60):
        z = (lo + hi) / 2; lo, hi = (z, hi) if (f(z) > 0) == a else (lo, z)
    return float(z)


def counted(seed=FIELD_SEED, many=MANY, short=SHORT, fix=FIX, **k):
    A, B = (thirty(posts(many, short, t), seed, fix=fix, **k) for t in (True, False)); a, b = up30(A), up30(B)
    return A, B, {"gather": mean_band(a), "scatter": mean_band(b), "diff": mean_band(a - b)}


def flat(name, d):
    return {"way": name, "gather": d["gather"][0], "scatter": d["scatter"][0], "diff": d["diff"][0], "low": d["diff"][1], "high": d["diff"][2]}


def main():
    out = {"field_check": checked()}
    gA, gB = posts(MANY, SHORT, True), posts(MANY, SHORT, False)
    A, B, d = counted()
    of = lambda t, v: float(np.mean([a for g in posts(MANY, SHORT, t) for a, b in zip(by_formula_mixed(g), g) if b == v]))
    ups = lambda X, gr, v: mean_band(sum(running_pct(W, [i for i in range(10) if g[i] == v]) * g.count(v) for W, g in zip(X, gr) if v in g) / sum(g.count(v) for g in gr))
    out["main"] = {"running_pct": d, "formula": formula(), "wait_all": pair(wait_cols(A), wait_cols(B)),
                   "wait_often": pair(wait_cols(A, gA, SHORT), wait_cols(B, gB, SHORT)), "wait_other24": pair(wait_cols(A, gA, RUN), wait_cols(B, gB, RUN)),
                   "running_often": {"gather": ups(A, gA, SHORT), "scatter": ups(B, gB, SHORT), "formula_gather": of(True, SHORT), "formula_scatter": of(False, SHORT)},
                   "running_other24": {"gather": ups(A, gA, RUN), "scatter": ups(B, gB, RUN), "formula_gather": of(True, RUN), "formula_scatter": of(False, RUN)},
                   "each_post": [{"way": w, "post": "アイウ"[j], "often_machines": g.count(SHORT), "running_pct": mean_band(running_pct(W)), "busy_pct": mean_band(busy_pct(W)), "wait": boot_band(lambda p, q: p / q, *waits(W))}
                                 for w, X, gr in (("集める", A, gA), ("散らす", B, gB)) for j, (W, g) in enumerate(zip(X, gr))],
                   "stops_per_day": {"gather": float(wait_cols(A)[1].mean() / DAYS), "scatter": float(wait_cols(B)[1].mean() / DAYS)}}
    # ほかの24台の待ちを、集めた持ち場の4台と、ほかの持ち場の20台に分ける
    out["main"]["wait_other_same_post"] = boot_band(lambda p, q: p / q, *waits(A[0], [6, 7, 8, 9]))
    out["main"]["wait_other_other_posts"] = boot_band(lambda p, q: p / q, *(waits(A[1])[i] + waits(A[2])[i] for i in (0, 1)))
    fw = {k: {"gather": formula_wait(MANY, SHORT, True, v), "scatter": formula_wait(MANY, SHORT, False, v)} for k, v in (("other24", RUN), ("often", SHORT), ("all", None))}
    out["main"]["formula_wait"] = {k: d | {"times": d["gather"] / d["scatter"]} for k, d in fw.items()}
    # ---- 式：止まりやすさ・よく止まる台の数・直す時間 ----
    often = [formula(m, s) for m in (3, 6, 9) for s in (3, 6, 10, 12, 15, 17, 18, 20, 30, 45)]
    fixes = [formula(fix=x) for x in (2, 3, 4, 5, 6, 8, 12, 20)]
    out["border"] = {**{f"often{m}_run_mean": border(lambda s: formula(m, s)["diff"], 3., 50.) for m in (3, 6, 9)},
                     "fix_mean_at_6_times": border(lambda x: formula(fix=x)["diff"], 3., 8.)}
    # ---- 数えた値：向きが逆になる置き方と、時間の形 ----
    ways = [flat("主な場（6倍・直す時間 平均6分）", d)]
    for nm, k in (("3倍よく止まる（平均20分）", dict(short=20.)), ("2倍よく止まる（平均30分）", dict(short=30.)), ("6倍・直す時間 平均3分", dict(fix=3.)),
                  ("6倍・直す時間 いつも6分", dict(fix_shape=always)), ("6倍・直す時間 2分と22分", dict(fix_shape=two_kinds)), ("6倍・動く時間が平均の0.5〜1.5倍", dict(run_shape=even_half))):
        ways.append(flat(nm, counted(**k)[2]))
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        P, Q, e = counted(seed=s); w = pair(wait_cols(P, gA, RUN), wait_cols(Q, gB, RUN)); o = pair(wait_cols(P, gA, SHORT), wait_cols(Q, gB, SHORT)); al = pair(wait_cols(P), wait_cols(Q))
        remake.append({"seed": s, "gather": e["gather"][0], "scatter": e["scatter"][0], "diff": e["diff"][0], "low": e["diff"][1], "high": e["diff"][2], "other24_times": w["times"][0], "often_times": o["times"][0], "all_times": al["times"][0]})
    out |= {"by_often": often, "by_repair_time": fixes, "ways": ways, "remake": remake}
    json.dump(out, open(RES / "a3311_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_often.csv", often); write_csv(RES / "by_repair_time.csv", fixes); write_csv(RES / "ways.csv", ways); write_csv(RES / "remake.csv", remake)
    a, b = up30(A), up30(B); write_csv(DATA / "running_by_run.csv", [{"run": i + 1, "gather_pct": float(a[i]), "scatter_pct": float(b[i])} for i in range(RUNS)])

    # ---- 図1：よく止まる6台とほかの24台 ----
    m = out["main"]; fig, ax = plt.subplots(1, 2, figsize=(10, 4.4)); w = .36
    sets = ((ax[0], [m["running_often"], m["running_other24"], m["running_pct"]], "動く割合（%）", 100, 1.5), (ax[1], [m["wait_often"], m["wait_other24"], m["wait_all"]], "直し待ちの平均（分）", 40, .6))
    for x, rows, yl, top, up in sets:
        for s, key, c, nm in ((-w / 2, "scatter", BLUE, "2台ずつ散らす"), (w / 2, "gather", ORANGE, "6台を1人に集める")):
            v = [r[key] for r in rows]; p = np.arange(3) + s; x.bar(p, [q[0] for q in v], w, color=c, label=nm)
            x.errorbar(p, [q[0] for q in v], yerr=[[q[0] - q[1] for q in v], [q[2] - q[0] for q in v]], fmt="none", ecolor=INK, lw=1, capsize=2)
            for i, q in enumerate(v): x.text(p[i], q[2] + up, f"{round_half_up(q[0], 1):.1f}", ha="center", fontsize=9)
        x.set_xticks(range(3)); x.set_xticklabels(["よく止まる6台", "ほかの24台", "30台ぜんたい"]); x.set_ylim(0, top); x.set_ylabel(yl)
    ax[0].set_title("動く割合", fontsize=12); ax[1].set_title("直し待ちの平均", fontsize=12); ax[1].legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout(); save(fig, "a3311_often_and_other.png", SRC + "。よく止まる台は平均10分、ほかは平均60分で止まり、直す時間はどちらも平均6分", y=-.01)

    # ---- 図2：向きが逆になる所 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    def bars(x, rows, lab, main_i, xl, tt):
        v = [r["diff"] for r in rows]; x.bar(range(len(v)), v, color=[ORANGE if q > 0 else BLUE for q in v], width=.66); x.axhline(0, color=INK, lw=1, ls="--")
        for i, q in enumerate(v): x.text(i, q + (.14 if q > 0 else -.14), f"{round_half_up(q, 2):+.2f}".replace("-", "−"), ha="center", va="bottom" if q > 0 else "top", fontsize=9, fontweight="bold" if i == main_i else "normal")
        x.set_xticks(range(len(v))); x.set_xticklabels(lab, fontsize=9.5); x.set_xlabel(xl); x.set_title(tt, fontsize=11.5)
    r = [q for q in often if q["often_machines"] == MANY and q["often_run_mean"] in (3, 6, 10, 15, 20, 30, 45)]
    bars(ax[0], r, [f"{q['often_run_mean']:.0f}分" + ("\n（主）" if q["often_run_mean"] == 10 else "") for q in r], 2, "よく止まる6台の、動く時間の平均", "止まりやすさを変える（直す時間 平均6分）")
    bars(ax[1], fixes, [f"{q['fix_mean']:.0f}分" + ("\n（主）" if q["fix_mean"] == 6 else "") for q in fixes], 4, "直す時間の平均", "直す時間を変える（よく止まる台は平均10分）")
    ax[0].set_ylim(-3.2, 6.6); ax[0].set_ylabel("動く割合の差：集める−散らす（ポイント）")
    ax[0].bar(0, 0, color=ORANGE, label="集める方が高い"); ax[0].bar(0, 0, color=BLUE, label="散らす方が高い"); ax[0].legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout(); save(fig, "a3311_where_it_flips.png", SRC + "。どちらも式の値", y=-.01)

    # ---- 図3：よく止まる台の数ごとの境 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); g = np.linspace(8, 50, 85)
    for many, ls in ((3, ":"), (6, "-"), (9, "--")):
        ax.plot(g, [formula(many, s)["diff"] for s in g], color=INK, ls=ls, lw=1.8, label=f"よく止まる台が{many}台"); z = out["border"][f"often{many}_run_mean"]
        ax.plot(z, 0, "o", color="white", mec=INK, ms=7, zorder=5); ax.annotate(f"{many}台：{round_half_up(z, 1):.1f}分", (z, 0), {3: (z - 3.2, -.62), 6: (z + 1.0, 1.05), 9: (z + 1.0, .55)}[many], fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.6))
    ax.axhline(0, color=INK, lw=.8); ax.set_xlim(8, 50); ax.set_ylim(-1, 5); ax.set_xlabel("よく止まる台の、動く時間の平均（分）。左ほどよく止まる")
    ax.set_ylabel("動く割合の差：集める−散らす（ポイント）"); ax.set_title("差が0になる境は、よく止まる台の数で動く"); ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a3311_border_by_count.png", SRC + "。式の値。丸は差が0になる所。0より上は集める方、下は散らす方が高い", y=-.01)


if __name__ == "__main__":
    main()
