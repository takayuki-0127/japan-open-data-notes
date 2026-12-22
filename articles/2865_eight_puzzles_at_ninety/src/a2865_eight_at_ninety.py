"""2865 1つずつの解ける割合が9割の謎を8つ続けると、全部解ける組は何%で、謎を10個に増やすと何ポイント下がるのか？（謎解きの催し）

共通の場（乱数の種2865、1,000組×500回）。時間を気にしない（制限時間なし・ヒントなし）で、全部を自力で解ける組の割合を数え、
0.9の掛け算と、腕前の山で足し上げた式の両方と比べる。作り直しは種 286501〜286503。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空の謎解きの催し（記事2865、共通の場の乱数の種 2865）"
R = c.round_half_up
N, LIM = c.N, c.LIMIT


def pct(x, nd=4):
    """組ごとの0/1の、催しごとの割合（%）の平均と幅"""
    return dict(zip(("mean", "lo", "hi"), (R(100 * v, nd) for v in c.mean_band(c.per_run(x)))))


def pdiff(a, b, nd=4):
    """割合の差（ポイント）。同じ乱数の催しごとの差から幅を出す"""
    return dict(zip(("mean", "lo", "hi"), (R(100 * v, nd) for v in c.mean_band(c.per_run(a) - c.per_run(b)))))


def avg(x, nd=4):
    return dict(zip(("mean", "lo", "hi"), (R(v, nd) for v in c.mean_band(c.per_run(x)))))


def one_run(x, nd=4):
    """催し1回（1,000組）の割合（%）の10%点・90%点"""
    return {"q10": R(100 * c.q_inv(c.per_run(x), .1), nd), "q90": R(100 * c.q_inv(c.per_run(x), .9), nd)}


def base(F, n=N, mean=c.MEAN, p=c.P, sp=c.SKILL_P, st=c.SKILL_T, sd=c.SD_T, limit=LIM):
    """順に解いて、時間内に全部解けたか（組ごと）"""
    return c.all_done(c.play(c.own_time(F, n, mean, st, sd), c.can_solve(F, n, p, sp), limit=limit), limit)


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def flat(d, name):
    return {f"{name}": d["mean"], f"{name}_lo": d["lo"], f"{name}_hi": d["hi"]}


def head():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def main():
    t0 = time.time(); out = head(); F = c.make_field()
    S = c.can_solve(F, c.MAX_N); K = np.cumprod(S, axis=1).astype(bool)      # K[:, n-1]＝1〜n番目を全部解けるか
    prod = lambda n, p=c.P: 100 * p ** n
    form = lambda n, p=c.P, sp=c.SKILL_P: 100 * c.all_solved_no_limit(n, p, sp)
    a, b = K[:, 7], K[:, 9]
    out["main"] = {"count8": pct(a), "count10": pct(b), "drop": pdiff(a, b), "one_run8": one_run(a), "one_run10": one_run(b),
                   "product8": R(prod(8), 4), "product10": R(prod(10), 4), "product_drop": R(prod(8) - prod(10), 4),
                   "formula8": R(form(8), 4), "formula10": R(form(10), 4), "formula_drop": R(form(8) - form(10), 4)}
    gap = lambda x, n: {k: R(100 * v - prod(n), 4) for k, v in zip(("mean", "lo", "hi"), c.mean_band(c.per_run(x)))}
    out["over_product"] = {"count8": gap(a, 8), "count10": gap(b, 10), "formula8": R(form(8) - prod(8), 4), "formula10": R(form(10) - prod(10), 4),
                           "drop_smaller_by": R(prod(8) - prod(10) - 100 * (a.mean() - b.mean()), 4)}
    # なぜ下がりが小さいか：8つとも解けた組が、9番目・10番目を解ける割合
    r = c.ratio_band(c.per_run(K[:, 8]), c.per_run(a)); q = c.ratio_band(c.per_run(b), c.per_run(a))
    out["after_eight"] = {"ninth_pct": dict(zip(("mean", "lo", "hi"), (R(100 * v, 4) for v in r))), "both_pct": dict(zip(("mean", "lo", "hi"), (R(100 * v, 4) for v in q))),
                          "formula_ninth_pct": R(100 * form(9) / form(8), 4), "formula_both_pct": R(100 * form(10) / form(8), 4), "product_both_pct": R(81.0, 4),
                          "all_teams_ninth_pct": pct(S[:, 8]), "skill_mean_of_solved8": R(F["theta"][a].mean(), 4), "skill_mean_of_others": R(F["theta"][~a].mean(), 4)}
    x, y = base(F, 8), base(F, 10)
    out["in60"] = {"count8": pct(x), "count10": pct(y), "drop": pdiff(x, y), "drop_minus_no_limit": pdiff(x * 1.0 - y, a * 1.0 - b)}
    print("main", round(time.time() - t0, 1), flush=True)
    rob = []
    for nm, sp, p in (("主な置き方", .8, .9), ("腕前の効き0", 0, .9), ("腕前の効き0.4", .4, .9), ("腕前の効き1.2", 1.2, .9), ("割合8割", .8, .8), ("割合95%", .8, .95)):
        u, v = c.can_solve(F, 8, p, sp).all(1), c.can_solve(F, 10, p, sp).all(1)
        rob.append({"variant": nm, **flat(pct(u), "count8"), **flat(pct(v), "count10"), **flat(pdiff(u, v), "drop"), "formula8": R(form(8, p, sp), 4), "formula10": R(form(10, p, sp), 4),
                    "formula_drop": R(form(8, p, sp) - form(10, p, sp), 4), "product8": R(prod(8, p), 4), "product10": R(prod(10, p), 4), "product_drop": R(prod(8, p) - prod(10, p), 4)})
    out["robust"] = rob
    by = []
    for n in range(1, c.MAX_N + 1):
        by.append({"n": n, **flat(pct(K[:, n - 1]), "count"), "formula": R(form(n), 4), "product": R(prod(n), 4), **flat(pct(base(F, n)), "in60")})
    run8, run10 = 100 * c.per_run(a), 100 * c.per_run(b)
    del F, S, K
    rem = []
    for sd in (286501, 286502, 286503):
        G = c.make_field(sd); u, v = c.can_solve(G, 8).all(1), c.can_solve(G, 10).all(1); del G
        rem.append({"seed": sd, "count8": pct(u), "count10": pct(v), "drop": pdiff(u, v)})
    out["remake"] = rem
    json.dump(out, open(c.RES / "a2865_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_number.csv", by)
    wcsv(c.DATA / "runs.csv", [{"run": i + 1, "all8_pct": R(run8[i], 4), "all10_pct": R(run10[i], 4)} for i in range(len(run8))])
    M = out["main"]; save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03)

    # 図1：8つと10個、掛け算と数えた値
    fig, ax = plt.subplots(figsize=(8, 4.4)); w = .36
    for i, (p, m) in enumerate(((M["product8"], M["count8"]), (M["product10"], M["count10"]))):
        ax.bar(i - w / 2, p, w, color=c.LIGHT, label="0.9の掛け算" if i == 0 else None); ax.bar(i + w / 2, m["mean"], w, color=c.BLUE, label="数えた値（腕前がばらつく組）" if i == 0 else None)
        ax.text(i - w / 2, p + .8, f"{R(p, 2)}%", ha="center", fontsize=10); ax.text(i + w / 2, m["mean"] + .8, f"{R(m['mean'], 2)}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["謎8つ", "謎10個"]); ax.set_ylim(0, 64); ax.set_ylabel("全部解ける組の割合（%）")
    ax.text(1.62, 30, f"8つ→10個の下がり\n掛け算 {R(M['product_drop'], 2)}ポイント\n数えた値 {R(M['drop']['mean'], 2)}ポイント", fontsize=10, va="center"); ax.set_xlim(-.55, 2.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("時間を気にしないとき、全部解ける組は掛け算より多い")
    save(fig, "a2865_eight_and_ten.png", "。催し500回の平均。1つずつの割合はどちらも9割")

    # 図2：謎の数ごと
    fig, ax = plt.subplots(figsize=(8, 4.4)); n = [r["n"] for r in by]
    ax.plot(n, [r["count"] for r in by], "o-", color=c.BLUE); ax.plot(n, [r["product"] for r in by], "s--", color=c.GRAY); ax.plot(n, [r["in60"] for r in by], "^-", color=c.ORANGE)
    for k, col, t in (("count", c.BLUE, "数えた値\n（時間を気にしない）"), ("product", c.INK, "0.9の掛け算"), ("in60", c.ORANGE, "60分の中\n（時間切れも入る）")):
        ax.text(12.2, by[-1][k], t, color=col, fontsize=9, va="center")
    ax.set_xlim(.5, 14.6); ax.set_ylim(0, 100); ax.set_xticks(n); ax.set_xlabel("続けて解く謎の数"); ax.set_ylabel("全部解ける組の割合（%）"); ax.set_title("謎の数が増えるほど、掛け算との開きが目立つ")
    save(fig, "a2865_by_number.png", "。催し500回の平均。60分の中は1つの平均6分のまま")

    # 図3：腕前の効き
    fig, ax = plt.subplots(figsize=(8, 4.2)); z = [rob[1], rob[2], rob[0], rob[3]]
    ax.bar(range(4), [r["drop"] for r in z], .55, color=[c.LIGHT, c.LIGHT, c.BLUE, c.LIGHT], yerr=[[r["drop"] - r["drop_lo"] for r in z], [r["drop_hi"] - r["drop"] for r in z]], capsize=4, ecolor=c.INK)
    for i, r in enumerate(z): ax.text(i, r["drop"] - .75, f"{R(r['drop'], 2)}", ha="center", fontsize=11, color="white" if i == 2 else c.INK)
    ax.axhline(M["product_drop"], color=c.ORANGE, ls="--", lw=1.2); ax.text(3.35, M["product_drop"] + .12, f"掛け算 {R(M['product_drop'], 2)}", color=c.ORANGE, fontsize=9, ha="right")
    ax.set_xticks(range(4)); ax.set_xticklabels(["0（全部の組が同じ）", "0.4", "0.8（主な場）", "1.2"]); ax.set_ylim(0, 10); ax.set_xlabel("腕前が解ける割合に効く大きさ"); ax.set_ylabel("8つ→10個の下がり（ポイント）")
    ax.set_title("腕前がばらつくほど、謎を2つ増やした下がりは小さい")
    save(fig, "a2865_drop_by_skill.png", "。催し500回の平均、ひげは平均±1.96×標準誤差")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
