"""2866 1つの平均8分の謎を6つ並べると、合計の平均48分は制限60分に収まるのに、時間内に全部解ける組は1,000組のうち何%なのか？（謎解きの催し）

共通の場（乱数の種2865、1,000組×500回）から、謎6つ・1つの平均8分に変え、どの謎も必ず解けると置いて、合計の時間だけを見る。
作り直しは種 286501〜286503。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空の謎解きの催し（記事2866、共通の場の乱数の種 2865）"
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
    t0 = time.time(); out = head(); F = c.make_field(); n, m = 6, 8.0
    T = c.own_time(F, n, m); e = T.sum(1); ok = e <= LIM
    qs = {f"q{int(100 * q)}": R(c.q_inv(e, q), 4) for q in (.1, .25, .5, .75, .8, .9, .95)}
    out["main"] = {"in60": pct(ok), "one_run": one_run(ok), "total_mean": avg(e), "total_sd": R(e.std(), 4), "total_quantiles": qs, "over_mean48": pct(e > 48),
                   "over60_mean_total": R(e[~ok].mean(), 4), "over60_mean_excess": R(e[~ok].mean() - LIM, 4)}
    assert bool((ok == base(F, n, m, p=1)).all())
    # 散らばりの分け前（式）：組の腕前の分と、謎ごとの分
    v_team = 48 ** 2 * (np.exp(c.SKILL_T ** 2) - 1); v_puz = n * m ** 2 * np.exp(c.SKILL_T ** 2) * (np.exp(c.SD_T ** 2) - 1)
    out["variance_formula"] = {"sd_total": R(np.sqrt(v_team + v_puz), 4), "sd_team_only": R(np.sqrt(v_team), 4), "sd_puzzle_only": R(np.sqrt(v_puz), 4), "team_share_pct": R(100 * v_team / (v_team + v_puz), 4)}
    # 腕前の順に5つに分けた組
    th = F["theta"].reshape(-1, c.TEAMS); rk = np.argsort(np.argsort(th, 1), 1).ravel() // 200; five = []
    for k in range(5):
        s = rk == k; v = (ok & s).reshape(-1, c.TEAMS).sum(1) / 200; b = c.mean_band(v)
        five.append({"fifth_from_low": k + 1, "in60": R(100 * b[0], 4), "in60_lo": R(100 * b[1], 4), "in60_hi": R(100 * b[2], 4), "total_mean": R(e[s].mean(), 4)})
    out["by_skill_fifth"] = five
    # 60分を超えた組の、いちばん長かった1つ
    mx = T.max(1); out["longest"] = {"over60_longest_mean": R(mx[~ok].mean(), 4), "in60_longest_mean": R(mx[ok].mean(), 4), "over60_rest_mean": R((e - mx)[~ok].mean(), 4), "in60_rest_mean": R((e - mx)[ok].mean(), 4)}
    print("main", round(time.time() - t0, 1), flush=True)
    rob = []; full = {}
    for nm, kw in (("主な置き方（制限60分）", {}), ("制限48分", dict(limit=48.)), ("制限70分", dict(limit=70.)), ("制限80分", dict(limit=80.)), ("腕前の時間への効き0", dict(st=0)), ("腕前の時間への効き0.3", dict(st=.3)),
                   ("謎ごとのばらつき0.3", dict(sd=.3)), ("謎ごとのばらつき0.7", dict(sd=.7)), ("解ける割合9割（自力で解けない謎も入る）", dict(p=c.P)), ("謎8つ・1つの平均6分（合計は同じ48分）", dict(n=8, mean=6.))):
        k = {"n": n, "mean": m, "p": 1, **kw}; x = base(F, **k); rob.append({"variant": nm, **flat(pct(x), "in_limit"), **flat(pdiff(x, ok), "minus_main")})
    out["robust"] = rob
    lim = [{"limit_min": L, **flat(pct(e <= L), "in_limit")} for L in range(30, 101, 2)]
    h, ed = np.histogram(e, bins=np.arange(0, 201, 2)); run = 100 * c.per_run(ok); out["hist_outside"] = int(len(e) - h.sum())
    del F, T
    out["remake"] = [{"seed": s, "in60": pct(base(c.make_field(s), n, m, p=1))} for s in (286501, 286502, 286503)]
    json.dump(out, open(c.RES / "a2866_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_limit.csv", lim); wcsv(c.RES / "by_skill_fifth.csv", five)
    wcsv(c.DATA / "total_hist.csv", [{"from_min": int(ed[i]), "to_min": int(ed[i + 1]), "teams_per_1000": R(h[i] / c.RUNS, 3)} for i in range(len(h))])
    wcsv(c.DATA / "runs.csv", [{"run": i + 1, "in60_pct": R(v, 4)} for i, v in enumerate(run)])
    M = out["main"]; save = lambda f, nm, t: c.save(f, nm, SRC + t, y=-.03)

    # 図1：合計の時間の山
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = (ed[:-1] + ed[1:]) / 2; y = h / c.RUNS; o = x > 60
    ax.bar(x[~o], y[~o], 1.85, color=c.LIGHT, label=f"60分以内 {R(M['in60']['mean'], 2)}%"); ax.bar(x[o], y[o], 1.85, color=c.ORANGE, label=f"60分を超える {R(100 - M['in60']['mean'], 2)}%")
    top = y.max(); ax.axvline(48, color=c.INK, lw=1.2, ymax=.93); ax.axvline(60, color=c.INK, ls="--", lw=1.2, ymax=.93); ax.set_ylim(0, top * 1.22)
    ax.text(47, top * 1.15, "合計の平均48分", ha="right", fontsize=9); ax.text(61, top * 1.15, "制限60分", fontsize=9)
    ax.set_xlim(10, 120); ax.legend(frameon=False, fontsize=10, loc="center right"); ax.set_xlabel("謎6つの合計の時間（分、2分ごと）"); ax.set_ylabel("1,000組あたりの組の数"); ax.set_title("平均48分でも、2割弱の組は60分を超える")
    save(fig, "a2866_total_hist.png", "。催し500回の平均。120分より後の組は描いていない")

    # 図2：制限時間ごと
    fig, ax = plt.subplots(figsize=(8, 4.2)); X = [r["limit_min"] for r in lim]; ax.plot(X, [r["in_limit"] for r in lim], color=c.BLUE, lw=2)
    for r in lim:
        if r["limit_min"] in (48, 60, 70, 80): ax.plot(r["limit_min"], r["in_limit"], "o", color=c.BLUE); ax.text(r["limit_min"] + 1.2, r["in_limit"] - 5, f"{r['limit_min']}分 {R(r['in_limit'], 2)}%", fontsize=9.5)
    ax.set_xlim(30, 100); ax.set_ylim(0, 105); ax.set_xlabel("制限時間（分）"); ax.set_ylabel("制限の中で全部解ける組の割合（%）"); ax.set_title("合計の平均48分ちょうどの制限では、間に合うのは半分あまり")
    save(fig, "a2866_by_limit.png", "。催し500回の平均。どの謎も必ず解けると置いた")

    # 図3：腕前の5つの組分け
    fig, ax = plt.subplots(figsize=(8, 4.2)); ax.bar(range(5), [r["in60"] for r in five], .6, color=c.BLUE)
    for i, r in enumerate(five): ax.text(i, r["in60"] + 1.5, f"{R(r['in60'], 2)}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{t}\n平均{R(r['total_mean'], 1)}分" for t, r in zip(("下から1番目の2割", "2番目", "3番目", "4番目", "上の2割"), five)], fontsize=9.5)
    ax.set_ylim(0, 110); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.set_xlabel("腕前の順に5つに分けた組と、その合計の時間の平均"); ax.set_title("間に合う割合は、腕前の順で大きく違う")
    c.save(fig, "a2866_by_skill.png", SRC + "。催し500回の平均", y=-.08)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
