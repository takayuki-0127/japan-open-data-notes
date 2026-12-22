"""2867 平均的な腕前の1組で全部解ける割合を見込むと、腕前がばらつく1,000組の本当の割合を何ポイント高く見るのか？（謎解きの催し）

共通の場（乱数の種2865、1,000組×500回）。腕前が真ん中（0）の1組が基本の催しをくり返したときの、60分で全部解ける割合を、
腕前がばらつく1,000組の割合と、同じ乱数で比べる。謎の数・割合・効きを変え、向きが逆になる置き方も数える。作り直しは種 286501〜286503。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空の謎解きの催し（記事2867、共通の場の乱数の種 2865）"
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


def mid(F, **kw):
    """腕前が真ん中（0）の組だけにした場。時間と解けるかの乱数は同じ"""
    return base(dict(F, theta=np.zeros_like(F["theta"])), **kw)


def pair(F, nm, **kw):
    a, b = mid(F, **kw), base(F, **kw)
    return {"variant": nm, **flat(pct(a), "middle"), **flat(pct(b), "real"), **flat(pdiff(a, b), "middle_minus_real")}


def main():
    t0 = time.time(); out = head(); F = c.make_field()
    a, b = mid(F), base(F)
    out["main"] = {"middle": pct(a), "real": pct(b), "middle_minus_real": pdiff(a, b), "real_one_run": one_run(b)}
    p0 = float(c.p_of(0.0)); nl = []
    for nm, n, p in (("謎8つ・9割", 8, .9), ("謎6つ・9割", 6, .9), ("謎10個・9割", 10, .9), ("謎8つ・8割", 8, .8), ("謎8つ・95%", 8, .95)):
        q = 100 * float(c.p_of(0.0, p)) ** n; r = 100 * c.all_solved_no_limit(n, p); nl.append({"variant": nm, "middle_one_pct": R(100 * float(c.p_of(0.0, p)), 4), "middle": R(q, 4), "real": R(r, 4), "middle_minus_real": R(q - r, 4)})
    out["no_limit_formula"] = nl
    z = base(F, sp=0, st=0)
    out["ninety_no_spread"] = {"value": pct(z), "minus_real": pdiff(z, b)}
    # 腕前ごとの割合（腕前の順に20に分けた組）
    rk = np.argsort(np.argsort(F["theta"].reshape(-1, c.TEAMS), 1), 1).ravel() // 50
    g = [{"twentieth_from_low": k + 1, "skill_mean": R(F["theta"][rk == k].mean(), 4), "real": R(100 * b[rk == k].mean(), 4)} for k in range(20)]
    below = [r["real"] < out["main"]["middle"]["mean"] for r in g]; out["groups_below_middle_team"] = int(sum(below))
    print("main", round(time.time() - t0, 1), flush=True)
    rob = [pair(F, nm, **kw) for nm, kw in (("基本の催し", {}), ("謎6つ", dict(n=6)), ("謎10個", dict(n=10)), ("割合8割", dict(p=.8)), ("割合95%", dict(p=.95)), ("腕前の割合への効き0.4", dict(sp=.4)), ("腕前の割合への効き1.2", dict(sp=1.2)),
                                            ("腕前の時間への効き0.1", dict(st=.1)), ("腕前の時間への効き0.3", dict(st=.3)))]
    out["robust"] = rob; print("robust", round(time.time() - t0, 1), flush=True)
    byn = [{"n": n, **{k: v for k, v in pair(F, "", n=n).items() if k != "variant"}} for n in range(4, 13)]
    byp = [{"rate_pct": R(100 * p, 0), **{k: v for k, v in pair(F, "", p=p).items() if k != "variant"}} for p in (.8, .85, .875, .9, .925, .95, .975)]
    byp = [{**r, "rate_pct": R(100 * p, 1)} for r, p in zip(byp, (.8, .85, .875, .9, .925, .95, .975))]
    out["by_number"], out["by_rate"] = byn, byp
    ra, rb = 100 * c.per_run(a), 100 * c.per_run(b); del F
    rem = []
    for s in (286501, 286502, 286503):
        G = c.make_field(s); rem.append({"seed": s, "base": pdiff(mid(G), base(G)), "n10": pdiff(mid(G, n=10), base(G, n=10)), "p80": pdiff(mid(G, p=.8), base(G, p=.8))}); del G
    out["remake"] = rem
    json.dump(out, open(c.RES / "a2867_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_number.csv", byn); wcsv(c.RES / "by_rate.csv", byp); wcsv(c.DATA / "by_skill.csv", g)
    wcsv(c.DATA / "runs.csv", [{"run": i + 1, "middle_pct": R(ra[i], 4), "real_pct": R(rb[i], 4)} for i in range(len(ra))])
    save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03); D = "middle_minus_real"

    # 図1：向きが変わる置き方
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); o = [rob[i] for i in (0, 1, 4, 8, 7, 5, 6, 3, 2)]
    for i, r in enumerate(o):
        v = r[D]; ax.barh(i, v, .6, color=c.BLUE if v > 0 else c.ORANGE, xerr=[[v - r[D + "_lo"]], [r[D + "_hi"] - v]], ecolor=c.INK, capsize=3)
        ax.text(v + (.3 if v > 0 else -.3), i, f"{'+' if v > 0 else '−'}{abs(R(v, 2))}", va="center", ha="left" if v > 0 else "right", fontsize=10)
    ax.axvline(0, color=c.INK, lw=1); ax.set_yticks(range(len(o))); ax.set_yticklabels([r["variant"] for r in o], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(-8, 8)
    ax.set_xlabel("真ん中の1組での見込み−1,000組の本当の割合（ポイント）\n← 低く見る　　　　高く見る →"); ax.set_title("謎10個や割合8割では、見込みのずれの向きが逆になる")
    c.save(fig, "a2867_direction.png", SRC + "。催し500回の平均、ひげは平均±1.96×標準誤差", y=-.08)

    # 図2：謎の数ごとの見込みと本当
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, d, k, xl in ((axes[0], byn, "n", "謎の数（割合は9割）"), (axes[1], byp, "rate_pct", "1つの謎の解ける割合（%、謎は8つ）")):
        X = [r[k] for r in d]; ax.plot(X, [r["middle"] for r in d], "s--", color=c.ORANGE, label="真ん中の1組での見込み"); ax.plot(X, [r["real"] for r in d], "o-", color=c.BLUE, label="1,000組の本当の割合"); ax.set_xlabel(xl); ax.set_ylim(0, 100)
    axes[0].set_ylabel("60分で全部解ける割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper right"); axes[0].set_xticks(range(4, 13)); fig.suptitle("謎が少ない・やさしい側では高く、多い・難しい側では低く見る", y=1.0); fig.tight_layout()
    save(fig, "a2867_by_number_and_rate.png", "。催し500回の平均")

    # 図3：腕前ごとの割合
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); M = out["main"]
    ax.bar(range(1, 21), [r["real"] for r in g], .8, color=c.LIGHT); ax.axhline(M["middle"]["mean"], color=c.ORANGE, ls="--", lw=1.4); ax.axhline(M["real"]["mean"], color=c.BLUE, lw=1.4)
    ax.text(.5, M["middle"]["mean"] + 1.5, f"真ん中の1組での見込み {R(M['middle']['mean'], 2)}%", color=c.ORANGE, fontsize=9.5); ax.text(.5, M["real"]["mean"] - 5, f"全部の組の本当の割合 {R(M['real']['mean'], 2)}%", color=c.BLUE, fontsize=9.5)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(.3, 20.7); ax.set_ylim(0, 100); ax.set_xlabel("腕前の順に20に分けた組（左が低い、右が高い）"); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.set_title("全部解ける割合は、腕前で大きく違う（基本の催し）")
    save(fig, "a2867_by_skill.png", "。催し500回の平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
