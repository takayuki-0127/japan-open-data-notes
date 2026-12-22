"""2868 10分詰まったらヒントを1つ出す決まりで、全部解ける組は何ポイント増え、上限3回では足りなくなる組は何%なのか？（謎解きの催し）

共通の場（乱数の種2865、1,000組×500回）。1つの謎に10分かかったらヒントを1つ出す（1組に3つまで）決まりと、ヒントなしを同じ乱数で比べる。
上限を使い切った後に、60分までに4つ目の謎でまた10分かかった組を「足りなくなる組」と数える。作り直しは種 286501〜286503。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空の謎解きの催し（記事2868、共通の場の乱数の種 2865）"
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


def trio(F, n=N, mean=c.MEAN, at=c.HINT_AT, hm=c.HINT_MEAN, p=c.P):
    """ヒントなし・上限3・上限なし"""
    T, S, H = c.own_time(F, n, mean), c.can_solve(F, n, p), c.hint_time(F, n, hm)
    return (T, S, H), c.play(T, S), c.play(T, S, H, at, c.HINT_CAP), c.play(T, S, H, at)


def row(nm, a, b, d):
    A, B, C = c.all_done(a), c.all_done(b), c.all_done(d)
    return {"variant": nm, **flat(pct(A), "none"), **flat(pct(B), "cap3"), **flat(pdiff(B, A), "gain"), **flat(pct(b["short"]), "short"), **flat(pct(C), "nocap"), **flat(pdiff(C, B), "nocap_minus_cap3")}


def main():
    t0 = time.time(); out = head(); F = c.make_field()
    (T, S, H), a, b, d = trio(F); A, B, C = c.all_done(a), c.all_done(b), c.all_done(d); sh = b["short"]; k = d["hinted"].sum(1); kb = b["hinted"].sum(1)
    rob = [row("主な置き方（10分・上限3）", a, b, d)]
    out["main"] = {"none": pct(A), "cap3": pct(B), "gain": pdiff(B, A), "short": pct(sh), "short_one_run": one_run(sh), "nocap": pct(C), "nocap_minus_cap3": pdiff(C, B),
                   "cap3_one_run": one_run(B), "hints_mean_cap3": avg(kb), "used3_pct": pct(kb == 3), "lost_by_hint_teams": int((A & ~B).sum())}
    m = int(sh.sum()); out["short_teams"] = {"count": m, "done_with_cap3": int((B & sh).sum()), "done_without_cap": int((C & sh).sum()), "done_without_cap_pct": R(100 * (C & sh).sum() / m, 4)}
    out["not_done_with_cap3"] = {"all": pct(~B), "short": pct(~B & sh), "other_time_over": pct(~B & ~sh), "short_share_pct": R(100 * (~B & sh).sum() / (~B).sum(), 4)}
    # ヒントなしで全部解けなかった理由の分け方と、ヒントで解けるようになった組
    st = ~S.all(1); out["none_reason"] = {"has_unsolvable": pct(~A & st), "time_only": pct(~A & ~st), "rescued_from_unsolvable": pct(B & ~A & st), "rescued_from_time_only": pct(B & ~A & ~st)}
    dist = [{"hints": i, "teams_pct": R(100 * (k == i).mean(), 4), "done_pct": R(100 * C[k == i].mean(), 4) if (k == i).any() else ""} for i in range(7)]
    out["hints_nocap"] = dist
    caps = [{"cap": "ヒントなし", **flat(pct(A), "all_done"), "short": "", "short_lo": "", "short_hi": ""}]
    for q in (1, 2, 3, None):
        r = b if q == 3 else d if q is None else c.play(T, S, H, c.HINT_AT, q); s = pct(r["short"])
        caps.append({"cap": f"上限{q}" if q else "上限なし", **flat(pct(c.all_done(r)), "all_done"), **flat(s, "short")})
    out["by_cap"] = caps; rB, rA, rs = [100 * c.per_run(x) for x in (B, A, sh)]
    del T, S, H, a, b, d
    print("main", round(time.time() - t0, 1), flush=True)
    for nm, kw in (("5分で出す", dict(at=5.)), ("15分で出す", dict(at=15.)), ("ヒントの後の平均5分", dict(hm=5.)), ("割合8割", dict(p=.8)), ("謎6つ・1つの平均8分", dict(n=6, mean=8.))):
        _, a, b, d = trio(F, **kw); rob.append(row(nm, a, b, d)); print(nm, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob; del F, _, a, b, d
    rem = []
    for s in (286501, 286502, 286503):
        G = c.make_field(s); _, a, b, d = trio(G); rem.append({"seed": s, "gain": pdiff(c.all_done(b), c.all_done(a)), "short": pct(b["short"]), "nocap_minus_cap3": pdiff(c.all_done(d), c.all_done(b))}); del G, _, a, b, d
    out["remake"] = rem
    json.dump(out, open(c.RES / "a2868_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_cap.csv", caps); wcsv(c.DATA / "hints_nocap.csv", dist)
    wcsv(c.DATA / "runs.csv", [{"run": i + 1, "none_pct": R(rA[i], 4), "cap3_pct": R(rB[i], 4), "short_pct": R(rs[i], 4)} for i in range(len(rA))])
    save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03)

    # 図1：上限ごと
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.bar(range(5), [r["all_done"] for r in caps], .6, color=[c.GRAY, c.LIGHT, c.LIGHT, c.BLUE, c.LIGHT])
    for i, r in enumerate(caps): ax.text(i, r["all_done"] + 1.5, f"{R(r['all_done'], 2)}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([r["cap"] for r in caps]); ax.set_ylim(0, 85); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.set_title("10分で出すヒントは、上限3でも上限なしでもほぼ同じ")
    save(fig, "a2868_by_cap.png", "。催し500回の平均")

    # 図2：出す時刻ごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); o = [rob[1], rob[0], rob[2]]; x = np.arange(3); lab = ["5分", "10分（主な場）", "15分"]
    ax = axes[0]; ax.bar(x - .19, [r["cap3"] for r in o], .36, color=c.BLUE, label="上限3"); ax.bar(x + .19, [r["nocap"] for r in o], .36, color=c.LIGHT, label="上限なし")
    for i, r in enumerate(o): ax.text(i - .19, r["cap3"] + 1.5, f"{R(r['cap3'], 1)}", ha="center", fontsize=9); ax.text(i + .19, r["nocap"] + 1.5, f"{R(r['nocap'], 1)}", ha="center", fontsize=9)
    ax.set_ylim(0, 118); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2); ax.set_title("全部解けた組", fontsize=11.5)
    ax = axes[1]; ax.bar(x, [r["short"] for r in o], .5, color=c.ORANGE)
    for i, r in enumerate(o): ax.text(i, r["short"] + 1.5, f"{R(r['short'], 2)}%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 85); ax.set_ylabel("上限3で足りなくなる組の割合（%）"); ax.set_title("足りなくなる組", fontsize=11.5)
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("ヒントを出すまでの時間")
    fig.suptitle("上限3の効きは、ヒントを出す時刻で大きく変わる", y=1.0); fig.tight_layout()
    save(fig, "a2868_by_hint_time.png", "。催し500回の平均")

    # 図3：使ったヒントの数（上限なし）
    fig, ax = plt.subplots(figsize=(8, 4.3)); z = dist[:6]; ax.bar(range(6), [r["teams_pct"] for r in z], .62, color=[c.LIGHT] * 4 + [c.ORANGE] * 2)
    for i, r in enumerate(z): ax.text(i, r["teams_pct"] + .6, f"{R(r['teams_pct'], 2)}%\n（全部解けた {R(r['done_pct'], 1)}%）", ha="center", fontsize=9)
    ax.set_xticks(range(6)); ax.set_ylim(0, 38); ax.set_xlabel("1組が使ったヒントの数（上限なしの場合）"); ax.set_ylabel("組の割合（%）"); ax.set_title("10分で出すと、4つ以上使う組は少なく、ほとんど間に合わない")
    save(fig, "a2868_hints_used.png", "。50万組。かっこの中は、その数を使った組のうち60分で全部解けた割合")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
