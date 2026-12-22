"""2870 解ける割合5割の難しい謎を最初に置くのと最後に置くのとで、時間切れの組が解けた謎の数の平均はどれだけ違うのか？

共通の場（場の種2865）。8つのうち1つを割合5割にし、置く場所だけを変える。難しい謎の乱数は置く場所によらず8列目を使う。
"""
import csv
import json
from common import *

R6 = lambda v: [round_half_up(x, 6) for x in v]
PC = lambda x: R6(100 * z for z in mean_band(per_run(x)))                       # 割合（%）と幅
MB = lambda x: R6(mean_band(per_run(x)))                                        # 平均と幅
DF = lambda a, b: R6(100 * z for z in mean_band(per_run(a) - per_run(b)))       # 割合の差（ポイント）と幅
DM = lambda a, b: R6(mean_band(per_run(a) - per_run(b)))                        # 平均の差と幅
REMAKE = (286501, 286502, 286503, 286504, 286505)                               # 場を作り直す種（5通り）


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def fmt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2870）。1,000組×500回、謎8つのうち1つだけ割合5割、60分、ヒントなし"


def place(F, pos, hard=.5, hmean=MEAN, sp=SKILL_P, hint=False, cap=HINT_CAP):
    """難しい謎を pos 番目（0始まり）に置いた催し。返り値：全部解けたか、解けた数、どの謎も自力で解けるか"""
    j = list(range(7)); j.insert(pos, 7); G = {"theta": F["theta"], **{k: F[k][:, j] for k in "uzw"}}
    p = np.full(N, P); p[pos] = hard; m = np.full(N, MEAN); m[pos] = hmean
    T, S = own_time(G, N, m), can_solve(G, N, p, sp)
    r = play(T, S, hint_time(G), HINT_AT, cap) if hint else play(T, S)
    return all_done(r), solved(r), S.all(axis=1)


def fail_mean(k, bad):
    """催しごとの、bad の組が解けた数の平均"""
    return per_run(k * bad) / per_run(bad)


def pair(F, **kw):
    (a0, k0, s0), (a1, k1, s1) = place(F, 0, **kw), place(F, 7, **kw); f0, f1 = fail_mean(k0, ~a0), fail_mean(k1, ~a1)
    o = {"all_first": PC(a0), "all_last": PC(a1), "all_first_minus_last": DF(a0, a1), "teams_all_differs": int((a0 != a1).sum()),
         "fail_first": R6(mean_band(f0)), "fail_last": R6(mean_band(f1)), "diff": R6(mean_band(f1 - f0)),
         "one_run_diff_10_90": R6([q_inv(f1 - f0, .1), q_inv(f1 - f0, .9)]),
         "zero_first_pct": R6([100 * (k0[~a0] == 0).mean()])[0], "zero_last_pct": R6([100 * (k1[~a1] == 0).mean()])[0]}
    return o, (a0, k0, s0, a1, k1, s1, f0, f1)


def main():
    out = {"field_check": check_field()}
    F = make_field(); out["main"], (a0, k0, s0, a1, k1, s1, f0, f1) = pair(F)
    assert (a0 == a1).all() and (s0 == s1).all()
    # 全部解けなかった理由で分ける：時間だけが足りない組（どの謎も自力で解ける）と、解けない謎がある組
    out["by_reason"] = {}
    for name, w in (("time_only", ~a0 & s0), ("has_unsolvable", ~a0 & ~s0)):
        g0, g1 = fail_mean(k0, w), fail_mean(k1, w)
        out["by_reason"][name] = {"share_of_failed_pct": R6([100 * w.sum() / (~a0).sum()])[0], "first": R6(mean_band(g0)), "last": R6(mean_band(g1)), "diff": R6(mean_band(g1 - g0))}
    out["solved_all_teams"] = {"first": MB(k0), "last": MB(k1), "diff": DM(k1, k0)}
    dist = [{"solved": i, "first_teams": int((k0[~a0] == i).sum()), "last_teams": int((k1[~a1] == i).sum()),
             "first_pct": 100 * float((k0[~a0] == i).mean()), "last_pct": 100 * float((k1[~a1] == i).mean())} for i in range(N)]
    wcsv(RES / "solved_distribution.csv", dist)
    wcsv(DATA / "runs_fail_mean.csv", [{"run": i + 1, "all_solved_teams": int(round(x * TEAMS)), "fail_mean_first": float(y), "fail_mean_last": float(z)} for i, (x, y, z) in enumerate(zip(per_run(a0), f0, f1))])
    pos = []
    for i in range(N):
        a, k, _ = place(F, i); f = R6(mean_band(fail_mean(k, ~a))); pos.append({"position": i + 1, "all_solved_pct": PC(a)[0], "fail_mean": f[0], "low": f[1], "high": f[2]})
    out["by_position"] = pos; wcsv(RES / "by_position.csv", pos)
    out["variants"] = {name: pair(F, **kw)[0] for name, kw in (("割合3割", dict(hard=.3)), ("割合7割", dict(hard=.7)), ("難しい謎だけ平均12分", dict(hmean=12.)), ("腕前の割合への効き0", dict(sp=0)),
                                                               ("10分でヒント・上限3", dict(hint=True)), ("10分でヒント・上限なし", dict(hint=True, cap=None)))}
    del F
    out["remake"] = {}
    for sd in REMAKE:
        G = make_field(sd); s = pair(G)[0]; h = pair(G, hint=True)[0]; del G
        out["remake"][str(sd)] = {**{k: s[k] for k in ("all_first", "all_last", "teams_all_differs", "fail_first", "fail_last", "diff")}, "hint_diff": h["diff"], "hint_all_first_minus_last": h["all_first_minus_last"]}
    wcsv(RES / "variants.csv", [{"case": c, **{f"{k}_{e}": x for k in ("all_first", "all_last", "fail_first", "fail_last", "diff") for e, x in zip(("mean", "low", "high"), s[k])}, "zero_first_pct": s["zero_first_pct"], "zero_last_pct": s["zero_last_pct"]}
                                for c, s in [("基本", out["main"]), *out["variants"].items()]])
    finish("a2870_main.json", out); m = out["main"]

    # 図1：全部解ける割合と、時間切れの組が解けた数
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2)); lab = ["難しい謎を最初", "難しい謎を最後"]
    for ax, v, yl, tt, f, top in ((axes[0], [m["all_first"][0], m["all_last"][0]], "全部解けた組の割合（%）", "全部解ける割合は同じ", lambda z: fmt(z) + "%", 40),
                                  (axes[1], [m["fail_first"][0], m["fail_last"][0]], "解けた謎の数の平均（8つのうち）", "全部は解けなかった組が解けた数は違う", lambda z: fmt(z) + "つ", 5)):
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=.55); ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt)
        for i, z in enumerate(v): ax.text(i, z + top * .02, f(z), ha="center")
    fig.tight_layout(); save(fig, "a2870_same_and_different.png", SRC)

    # 図2：解けた数の分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(N)
    for o, k, c, l in ((-.2, "first_pct", ORANGE, "難しい謎を最初"), (.2, "last_pct", BLUE, "難しい謎を最後")):
        y = [r[k] for r in dist]; ax.bar(x + o, y, .38, color=c, label=l)
        for i in x: ax.text(i + o, y[i] + .8, fmt(y[i], 1), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xlabel("60分で解けた謎の数"); ax.set_ylabel("60分で全部は解けなかった組の中の割合（%）", fontsize=10); ax.set_ylim(0, 80); ax.legend(frameon=False)
    ax.set_title("最初に置くと0のまま、最後に置くと7つまで進んで止まる組が多い"); save(fig, "a2870_distribution.png", SRC)

    # 図3：何番目に置くか
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = [r["position"] for r in pos]; y = [r["fail_mean"] for r in pos]
    ax.plot(x, y, "o-", color=BLUE)
    for a, b in zip(x, y): ax.text(a, b + .18, fmt(b), ha="center", fontsize=9)
    ax.set_ylim(0, 5); ax.set_xticks(x); ax.set_xlabel("難しい謎を何番目に置くか"); ax.set_ylabel("60分で全部は解けなかった組が\n解けた数の平均", linespacing=1.5); ax.set_title("後ろに置くほど、全部は解けなかった組が解けた数は多い")
    save(fig, "a2870_by_position.png", SRC)


if __name__ == "__main__":
    main()
