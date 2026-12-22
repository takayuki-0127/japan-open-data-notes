"""2857 同じ物が続けて使われることが多いと、前へ戻す並べ方の探す回数は、使う回数の割合だけから式で出した値より何割少なくなるのか？（前に戻す並べ方）

毎回5割で「直前10回に使った物のどれか1回と同じ物」、残りは共通の場の割合から引く。種2857、60,000回×100回、最初の10,000回を除く。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

R = lambda x, n=4: c.round_half_up(x, n)


def B(v):
    """回ごとの値の平均と幅（平均、下、上）"""
    return [R(z) for z in c.mean_band(v)]


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして1,000回引き直した幅（2.5〜97.5%）。引き直しの種は1"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return [R(z) for z in (a.mean() / b.mean(), *np.quantile(r, [.025, .975]))]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2857、乱数の種 2857）"
USES, SKIP = 60_000, 10_000
SETS = ((.5, 10), (.3, 10), (.7, 10), (.5, 1), (.5, 50), (0, 10))


def near_field(cp_share, w, seed=2857, uses=USES):
    """割合 cp_share で、直前 w 回に使った物のどれか1回と同じ物。そうでなければ共通の場の割合で引いた物のまま"""
    F = c.make_field(seed=seed, uses=uses); x = F["x"]; g = np.random.default_rng([seed, 2]); r = np.arange(x.shape[1])
    for t in range(1, uses):
        cp = g.random(len(r)) < cp_share; b = g.integers(1, w + 1, len(r)); ok = cp & (b <= t)
        x[t, ok] = x[t - b[ok], r[ok]]
    return F


def in_last(x, w=10):
    """直前 w 回のどこかに同じ物がある割合（回ごと、%）"""
    hit = np.zeros((len(x) - SKIP, x.shape[1]), bool)
    for b in range(1, w + 1):
        hit |= x[SKIP:] == x[SKIP - b:len(x) - b]
    return hit.mean(0) * 100


def main():
    t0 = time.time(); out = start(); p = c.shares(); f = c.front_mean(p)
    out["formula_front"] = R(f); out["formula_sorted"] = R(c.sorted_mean(p)); S = {}; keep = {}
    for s, w in SETS:
        F = near_field(s, w); x = F["x"]; kf = c.run_rule(F, "front")[SKIP:]; k = kf.mean(0); kc = c.run_rule(F, "count")[SKIP:].mean(0)
        cnt = np.bincount(x[SKIP:].ravel(), minlength=100); e = c.front_mean(cnt / cnt.sum()); name = f"same{int(s * 100)}_last{w}"
        S[name] = {"same_share": s, "last": w, "front": B(k), "less_pct": B((1 - k / f) * 100), "formula_from_counts": R(e), "less_pct_from_counts": R((1 - k.mean() / e) * 100),
                   "top10_share_pct": R(cnt[:10].sum() / cnt.sum() * 100), "count_order": B(kc), "count_minus_front": B(kc - k), "in_last10_pct": B(in_last(x)),
                   "median_front": int(c.q_inv(kf, .5)), "within10_pct": B((kf <= 10).mean(0) * 100)}
        if w == 1:
            S[name]["formula_last1"] = R((1 - s) * f + s)
        keep[name] = (k, kc, np.bincount(kf.ravel(), minlength=101)[1:] / kf.size)
    out["settings"] = S; out["main"] = S["same50_last10"]
    out["remake"] = {}
    for sd in (285701, 285702):
        k = c.run_rule(near_field(.5, 10, seed=sd), "front")[SKIP:].mean(0); out["remake"][str(sd)] = {"front": B(k), "less_pct": B((1 - k / f) * 100)}
    dump(2857, out)
    wcsv(RES / "settings.csv", ["same_share", "last", "front", "front_lo", "front_hi", "less_pct", "less_lo", "less_hi", "count_order", "in_last10_pct", "median_front"],
         [[v["same_share"], v["last"], *v["front"], *v["less_pct"], v["count_order"][0], v["in_last10_pct"][0], v["median_front"]] for v in S.values()])
    k0, k5 = keep["same0_last10"], keep["same50_last10"]
    wcsv(DATA / "runs_mean.csv", ["run", "front_same50", "count_same50", "front_same0", "count_same0"], [[i + 1, *(R(v[i]) for v in (k5[0], k5[1], k0[0], k0[1]))] for i in range(c.RUNS)])
    wcsv(DATA / "position_cumulative.csv", ["position", "same0_pct", "same50_pct"], [[i + 1, R(a * 100), R(b * 100)] for i, (a, b) in enumerate(zip(np.cumsum(k0[2]), np.cumsum(k5[2])))])

    # 図1：同じ物を使う割合と探す回数（①と③）
    fig, ax = plt.subplots(figsize=(8, 4.4)); ks = ["same0_last10", "same30_last10", "same50_last10", "same70_last10"]; xx = [0, 3, 5, 7]
    a = [S[k]["front"][0] for k in ks]; b = [S[k]["count_order"][0] for k in ks]
    ax.axhline(f, color=GRAY, ls="--", lw=1.3); ax.text(7.35, f + .4, f"割合だけの式 {R(f, 2):.2f}番目", ha="right", va="bottom", fontsize=9, color=INK)
    ax.plot(xx, a, "o-", color=BLUE, lw=2, label="前へ戻す"); ax.plot(xx, b, "s-", color=ORANGE, lw=2, label="使った回数の順")
    for u, v, w, da, db in zip(xx, a, b, ((.12, .9), (.12, .9), (-.12, -1), (-.12, -1)), (-1, -1, 1, 1)):
        ax.text(u + da[0], v + da[1], f"{R(v, 2):.2f}", va="center", ha="left" if da[0] > 0 else "right", fontsize=9, color=BLUE)
        ax.text(u - (.12 if u == 3 else 0), w + db, f"{R(w, 2):.2f}", va="center", ha="right" if u == 3 else "center", fontsize=9, color=ORANGE)
    ax.set_xticks(xx); ax.set_xticklabels(["0割", "3割", "5割（主）", "7割"]); ax.set_xlim(-.4, 7.5); ax.set_ylim(0, 28)
    ax.set_xlabel("直前10回のどれかと同じ物を使う割合"); ax.set_ylabel("探す回数の平均（番目）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("続けて使うほど、前へ戻す並べ方だけが少なくなる"); save(fig, "a2857_mean_by_share.png", SRC)

    # 図2：近さを変える
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = ["same50_last1", "same50_last10", "same50_last50", "same0_last10"]
    y = [S[k]["front"][0] for k in ks]; ax.bar(range(4), y, .55, color=[LIGHT, BLUE, LIGHT, GRAY])
    for i, k in enumerate(ks):
        ax.text(i, y[i] + .4, f"{R(y[i], 2):.2f}番目\n式より{R(S[k]['less_pct'][0], 1):.1f}%少ない" if i < 3 else f"{R(y[i], 2):.2f}番目\n式と差なし", ha="center", fontsize=9)
    ax.axhline(f, color=INK, ls="--", lw=1); ax.text(-.42, f + .3, f"割合だけの式 {R(f, 2):.2f}番目", fontsize=9, va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels(["直前1回と同じ物\n（5割）", "直前10回のどれか\n（5割、主）", "直前50回のどれか\n（5割）", "続けて使わない"]); ax.set_ylim(0, 30); ax.set_ylabel("探す回数の平均（番目）")
    ax.set_title("前に使ったのが近いほど、式より少なくなる"); save(fig, "a2857_mean_by_window.png", SRC)

    # 図3：探した番目の積み上げ
    fig, ax = plt.subplots(figsize=(8, 4.2)); g = np.arange(1, 101)
    ax.plot(g, np.cumsum(k5[2]) * 100, color=BLUE, lw=2, label="5割で直前10回のどれかと同じ物"); ax.plot(g, np.cumsum(k0[2]) * 100, color=GRAY, lw=2, label="続けて使わない")
    ax.axvline(10, color=INK, lw=1, ls="--")
    for k, col, dy in (("same50_last10", BLUE, 18), ("same0_last10", INK, -7)):
        v = S[k]["within10_pct"][0]; ax.text(11.5, v + dy, f"10番以内 {R(v, 1):.1f}%", fontsize=9, color=col)
    ax.set_xlim(0, 100); ax.set_ylim(0, 102); ax.set_xlabel("見つかった番目（前から）"); ax.set_ylabel("その番目までに見つかった割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("続けて使う場では、前のほうで見つかる使い方が増える"); save(fig, "a2857_position_cumulative.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
