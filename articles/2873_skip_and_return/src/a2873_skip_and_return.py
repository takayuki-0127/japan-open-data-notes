"""2873 詰まった謎を飛ばして後で戻れる決まりにすると、順に解く決まりより、全部解ける組の割合は何ポイント上がるのか？（謎解きの催し）

10分で解けなければ飛ばし、最後まで行ってから飛ばした順に1回だけ戻る。自力で解けない謎は、戻ったときに置いた割合（主は5割）で解けるようになる。
場の種2865、戻ったときの乱数は 2873 で引く。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, LIMIT, TEAMS, make_field, own_time, can_solve, play, solved, all_done, per_run, mean_band, ratio_band, q_inv,
                    save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2873、場の乱数の種 2865）"


def band(v, k=1.0):
    """催しごとの値 v の平均と、500回の散らばりから出した幅（k 倍して返す）"""
    m, lo, hi = mean_band(v)
    return {"mean": R(k * m), "lo": R(k * lo), "hi": R(k * hi)}


pct = lambda x: band(per_run(x), 100)                             # 割合（%）
dif = lambda a, b: band(per_run(a) - per_run(b), 100)             # 割合の差（ポイント。同じ催しどうし）
run8 = lambda v: [R(100 * q_inv(v, q)) for q in (.1, .9)]         # 1回の催しの10%点・90%点


def base(F, n=c.N, mean=c.MEAN, p=c.P, sp=c.SKILL_P, st=c.SKILL_T, sd=c.SD_T, limit=LIMIT):
    """順に解く催し（ヒントなし）で、時間内に全部解けたか"""
    return all_done(play(own_time(F, n, mean, st, sd), can_solve(F, n, p, sp), limit=limit), limit)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok, flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(out):
    with open(RES / "a2873_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


sg = lambda v, n=2: f"{R(v, n):+.{n}f}".replace("-", "−")
err = lambda bs: [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


RATES, ATS = (0., .25, .5, .75, 1.), (5., 10., 15.)


def skip_play(T, S, T2, ok, at=10.):
    """at 分で解けなければ飛ばし、最後まで行ってから飛ばした順に1回だけ戻る。自力で解ける謎は残りの時間から続ける。
    解けない謎は ok なら T2 分で解け、ok でなければ at 分で次へ。返り値：解けた時刻と、1周目に飛ばした時刻（飛ばさなければ inf）"""
    m, n = T.shape; t = np.zeros(m); end = np.full((m, n), np.inf); left = np.full((m, n), np.inf)
    for i in range(n):
        q = S[:, i] & (T[:, i] <= at); t = t + np.where(q, T[:, i], at); end[q, i] = t[q]; left[~q, i] = t[~q]
    for i in range(n):
        sk = np.isfinite(left[:, i]); d = np.where(S[:, i], T[:, i] - at, np.where(ok[:, i], T2[:, i], at)); t = np.where(sk, t + d, t)
        q = sk & (S[:, i] | ok[:, i]); end[q, i] = t[q]
    return end, left


def stay_play(T, S, T2, ok, at=10.):
    """飛ばさずに、その場で同じ機会をもらう：at 分たって解けない謎は、ok なら続けて T2 分で解け、ok でなければ終わりまで止まる"""
    return play(np.where(S, T, at + T2), S | ok)


def main():
    t0 = time.time(); out = start(); F = make_field(); m = len(F["theta"])
    u = np.random.default_rng([2873, 4]).random((m, c.N)); z = np.random.default_rng([2873, 5]).standard_normal((m, c.N))
    T, S, T2 = own_time(F), can_solve(F), own_time(dict(F, z=z))
    a = play(T, S); A = all_done(a); ka = solved(a); nb = (~S).sum(1)
    out["in_order"] = {"all": pct(A), "run_q10_q90": run8(per_run(A)), "solved_mean": band(per_run(ka))}
    out["grid"] = []; keep = {}
    for at in ATS:
        for r in RATES:
            e, left = skip_play(T, S, T2, u < r, at); ok = e <= LIMIT; B = ok.all(1); k = ok.sum(1)
            row = {"skip_at_min": at, "rate_on_return": r, "all": pct(B), "gain": dif(B, A), "solved_mean": band(per_run(k)), "solved_gain": band(per_run(k) - per_run(ka)),
                   "teams_newly_all": int((B & ~A).sum()), "teams_lost_all": int((A & ~B).sum())}
            out["grid"].append(row)
            if at == 10.:
                keep[r] = (B, k)
            if at == 10. and r == .5:
                g = per_run(B) - per_run(A); groups = [(str(j), nb == j) for j in range(3)] + [("3以上", nb >= 3)]
                out["main"] = {**row, "run_q10_q90": run8(per_run(B)), "gain_run_q10_q90": run8(g), "gain_run_min_max": [R(100 * g.min()), R(100 * g.max())],
                               "skips_by_60min": band(per_run((left <= LIMIT).sum(1))), "stuck_over_10_of_8_no_limit": band(per_run(np.isfinite(left).sum(1))),
                               "by_unsolvable": [{"unsolvable": j, "teams_pct": R(100 * w.mean()), "in_order_pct": R(100 * A[w].mean()), "skip_pct": R(100 * B[w].mean()),
                                                  "part_of_gain_points": R(100 * (B & ~A & w).mean())} for j, w in groups]}
        print("at", at, round(time.time() - t0, 1), flush=True)
    G = {(x["skip_at_min"], x["rate_on_return"]): x for x in out["grid"]}
    s = stay_play(T, S, T2, u < .5); d = all_done(s)
    out["same_chance_without_skip"] = {"all": pct(d), "gain": dif(d, A), "teams_differ_from_skip": int((d != keep[.5][0]).sum()), "solved_mean": band(per_run(solved(s)))}
    out["remake"] = []
    for sd in (286501, 286502, 286503):
        H = make_field(sd); t, q, t2 = own_time(H), can_solve(H), own_time(dict(H, z=z)); b = all_done(play(t, q))
        out["remake"].append({"seed": sd, **{f"gain_rate{r}": dif((skip_play(t, q, t2, u < r)[0] <= LIMIT).all(1), b) for r in (0., .5)}})
    dump(out)
    wcsv(RES / "by_rate_and_skip_time.csv", ["skip_at_min", "rate_on_return", "all_pct", "gain_points", "gain_lo", "gain_hi", "solved_mean", "solved_gain"],
         [[x["skip_at_min"], x["rate_on_return"], x["all"]["mean"], *x["gain"].values(), x["solved_mean"]["mean"], x["solved_gain"]["mean"]] for x in out["grid"]])
    C = [[int(v) for v in np.bincount(k, minlength=9)] for k in (ka, keep[0.][1], keep[.5][1])]
    wcsv(DATA / "solved_count_teams.csv", ["solved", "in_order", "skip_rate0", "skip_rate0.5"], [[i, *[x[i] for x in C]] for i in range(9)])
    wcsv(DATA / "events_all_solved.csv", ["event", "in_order", "skip_rate0.5"], [[i + 1, int(round(x * TEAMS)), int(round(y * TEAMS))] for i, (x, y) in enumerate(zip(per_run(A), per_run(keep[.5][0])))])

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [100 * r for r in RATES]
    for at, col, lw in ((5., GREEN, 1.6), (15., GRAY, 1.6), (10., BLUE, 2.6)):
        y = [G[at, r]["gain"]["mean"] for r in RATES]; ax.plot(x, y, "o-", color=col, lw=lw, ms=6 if at == 10 else 4)
        ax.text(102, y[-1], f"{at:.0f}分で飛ばす", color=col, va="center", fontsize=10)
    ax.set_xlim(-6, 122); ax.set_ylim(-1.5, 31); ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}%\n（{sg(G[10., r]['gain']['mean']) if r else '0'}）" for v, r in zip(x, RATES)])
    ax.set_xlabel("自力で解けない謎が、戻ったときに解けるようになる割合（かっこの中は10分で飛ばすときの上がり）", fontsize=9.5); ax.set_ylabel("全部解けた組の割合の上がり（ポイント）")
    ax.set_title("上がりは、戻ったときに解ける割合の置き方でほぼ決まる")
    save(fig, "a2873_gain_by_rate.png", SRC + "。順に解く決まりとの差、500回の平均", y=-.03)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3)); lab = ["順に解く", "飛ばす\n（戻って0%）", "飛ばす\n（戻って50%）", "飛ばす\n（戻って100%）"]; col = [GRAY, LIGHT, BLUE, LIGHT]
    v1, v2 = [[out["in_order"][k]["mean"]] + [G[10., r][k]["mean"] for r in (0., .5, 1.)] for k in ("all", "solved_mean")]
    for ax, v, tt, yl, top, f in ((axes[0], v1, "全部解けた組の割合", "組の割合（%）", 80, "{:.2f}%"), (axes[1], v2, "解けた謎の数の平均", "8つのうち（つ）", 9, "{:.2f}つ")):
        ax.bar(range(4), v, color=col, width=.62); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, top); ax.set_title(tt, fontsize=12); ax.set_ylabel(yl)
        for i, w in enumerate(v):
            ax.text(i, w + top * .012, f.format(R(w, 2)), ha="center", fontsize=9.5)
    fig.tight_layout(); fig.suptitle("戻って0%なら全部解けた組は変わらず、解けた数だけが増える", y=1.04)
    save(fig, "a2873_all_vs_solved.png", SRC + "。10分で飛ばす、500回の平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4)); xs = np.arange(9)
    for dx, v, cl, lb in ((-.2, C[0], GRAY, "順に解く"), (.2, C[2], BLUE, "飛ばして戻る（戻って50%）")):
        y = [100 * w / m for w in v]; ax.bar(xs + dx, y, .38, color=cl, label=lb)
        for i, w in zip(xs, y):
            ax.text(i + dx, w + .7, f"{R(w, 1):.1f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xlabel("60分で解けた謎の数"); ax.set_ylabel("組の割合（%）"); ax.set_ylim(0, 63); ax.legend(frameon=False, loc="upper left"); ax.set_title("飛ばして戻ると、早くに止まったままの組が減る")
    save(fig, "a2873_solved_count.png", SRC + "。10分で飛ばす、50万組", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
