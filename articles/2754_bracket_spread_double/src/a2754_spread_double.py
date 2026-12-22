"""2754 1試合の長さのばらつきを、平均25分のまま倍にすると、64人・台8つの勝ち抜きの終わる時刻は何分延びるのか？（大会の進行表）

企画163の共通の場（場の種2745、64人・台8つ・1,000大会、回ごとにそろえる）。1試合の長さの標準偏差を、平均25分のまま
2倍（8.305→16.61分）にする（ふつうの試合の対数の振れだけを変え、長引く試合の5%・2倍は変えない。同じ z・u を使う）。
確かめ：ばらつき0.75・1.5・3倍、空いた台から始める進め方、場の作り直し（seed 2754×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, dur_sd, sigma_for_sd, run_ko, ko_structure, finish, round_ends, waves, field_check,
                    FIELD_EXPECTED, q_inv, round_half_up, SIGMA, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2754
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場の乱数 seed 2745、1,000大会"
R = lambda x, nd=4: round_half_up(x, nd)
FACTORS = (0.75, 1.0, 1.5, 2.0, 3.0)


def stats(x):
    return {"mean": R(x.mean()), "q10": R(q_inv(x, .1)), "q50": R(q_inv(x, .5)), "q90": R(q_inv(x, .9))}


def sig(fac):
    return SIGMA if fac == 1.0 else sigma_for_sd(fac)


def round_len(r):
    re = round_ends(r)
    return np.diff(np.concatenate([np.zeros((len(re), 1)), re], axis=1), axis=1)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_fast(D, boards=8, mode="round", turnover=0.0, n_players=64):
    """common.run_ko（回ごとにそろえる・空いた台から始める、休み0）と同じ決まりを、全部の大会をまとめて計算する書き方。
    いちばん早く空く台（同じなら番号の小さい方）に、始められる時刻のいちばん早い試合（同じなら試合の番号の小さい方）を載せる。"""
    st = ko_structure(n_players); M = st["M"]; D = np.asarray(D)[:, :M]
    T = len(D); t = np.arange(T)
    S, E, B = np.zeros((T, M)), np.zeros((T, M)), np.zeros((T, M), dtype=np.int64)
    free = np.zeros((T, boards))
    if mode == "round":
        barrier = np.zeros(T)
        for ids in st["rounds"]:
            for m in ids:
                b = free.argmin(1)
                S[:, m] = np.maximum(free[t, b], barrier) + turnover; E[:, m] = S[:, m] + D[:, m]
                B[:, m] = b; free[t, b] = E[:, m]
            barrier = E[:, ids].max(1)
        return {"start": S, "end": E, "board": B, "st": st, "sched": None}
    feed = st["feed"]
    ready = np.full((T, M), np.inf); ready[:, st["rounds"][0]] = 0.0
    nxt = np.full(M, M - 1)
    for m in range(M):
        if feed[m][0] >= 0: nxt[feed[m]] = m
    left = np.full((T, M), 2)                      # まだ載っていない前の試合の数
    for _ in range(M):
        b = free.argmin(1); m = ready.argmin(1)
        s = np.maximum(free[t, b], ready[t, m]) + turnover; e = s + D[t, m]
        S[t, m] = s; E[t, m] = e; B[t, m] = b; free[t, b] = e; ready[t, m] = np.inf
        k = m < M - 1; tk, p = t[k], nxt[m[k]]
        left[tk, p] -= 1
        z = left[tk, p] == 0; tz, pz = tk[z], p[z]
        ready[tz, pz] = np.maximum(E[tz, feed[pz, 0]], E[tz, feed[pz, 1]])
    return {"start": S, "end": E, "board": B, "st": st, "sched": None}


def fast_check(D, cases):
    """run_fast と common.run_ko の始まり・終わりの差の最大と、載せた台が全部同じか"""
    out = []
    for n, b, mode, c, k in cases:
        a, r = run_fast(D[:k], b, mode, c, n), run_ko(D[:k], boards=b, mode=mode, turnover=c, n_players=n)
        out.append({"players": n, "boards": b, "mode": mode, "turnover": c, "tours": k, "same_board": bool((a["board"] == r["board"]).all()),
                    "max_abs_diff": float(max(np.abs(a["start"] - r["start"]).max(), np.abs(a["end"] - r["end"]).max()))})
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    out["fast_check"] = fast_check(durations(F, sigma=sig(2.0)), [(64, 8, "round", 0, 1000), (64, 8, "free", 0, 1000)])
    assert all(c["same_board"] and c["max_abs_diff"] < 1e-9 for c in out["fast_check"])
    D, fin, free, rl = {}, {}, {}, {}
    for k in FACTORS:
        D[k] = durations(F, sigma=sig(k))[:, :63]
        r = run_fast(D[k]); fin[k] = finish(r); rl[k] = round_len(r)
        free[k] = finish(run_fast(D[k], mode="free"))
    ext = fin[2.0] - fin[1.0]
    naive = waves() * 25
    out["main"] = {
        "sigma_base": SIGMA, "sigma_double": R(sig(2.0), 6), "sd_formula_base": R(dur_sd()), "sd_formula_double": R(dur_sd(sigma=sig(2.0))),
        "sample": {str(k): {"mean": R(D[k].mean()), "sd": R(D[k].std()), "median": R(np.median(D[k])), "max": R(D[k].max())} for k in (1.0, 2.0)},
        "finish_base": stats(fin[1.0]), "finish_double": stats(fin[2.0]), "ext": stats(ext),
        "finish_sd_base": R(fin[1.0].std()), "finish_sd_double": R(fin[2.0].std()),
        "ext_pct_of_base": R(100 * (fin[2.0].mean() / fin[1.0].mean() - 1)), "earlier_tours": int((ext < 0).sum()),
        "waves_x25": naive, "delay_base": R(fin[1.0].mean() - naive), "delay_double": R(fin[2.0].mean() - naive),
        "delay_ratio": R((fin[2.0].mean() - naive) / (fin[1.0].mean() - naive)),
        "round_len_base": [R(x) for x in rl[1.0].mean(0)], "round_len_double": [R(x) for x in rl[2.0].mean(0)],
        "round_ext": [R(x) for x in (rl[2.0] - rl[1.0]).mean(0)],
        "free_base": R(free[1.0].mean()), "free_double": R(free[2.0].mean()), "free_ext": stats(free[2.0] - free[1.0]),
        "free_ext_over_round_ext": R((free[2.0] - free[1.0]).mean() / ext.mean())}
    rob = []
    for k in FACTORS:
        rob.append({"case": f"ばらつき{k:g}倍", "sigma": R(sig(k), 6), "sd_formula": R(dur_sd(sigma=sig(k))), "sample_mean": R(D[k].mean()),
                    "finish_round": R(fin[k].mean()), "ext_round": R((fin[k] - fin[1.0]).mean()),
                    "finish_free": R(free[k].mean()), "ext_free": R((free[k] - free[1.0]).mean())})
    reb = []
    for s in range(1, 6):
        G = make_field(seed=NO * 100 + s)
        a, b = durations(G), durations(G, sigma=sig(2.0))
        f1, f2 = finish(run_fast(a)), finish(run_fast(b))
        g1, g2 = finish(run_fast(a, mode="free")), finish(run_fast(b, mode="free"))
        reb.append({"seed": NO * 100 + s, "finish_base": R(f1.mean()), "finish_double": R(f2.mean()), "ext_round": R((f2 - f1).mean()),
                    "ext_free": R((g2 - g1).mean()), "sample_mean_double": R(b[:, :63].mean())})
    out["robust"] = rob; out["rebuild"] = reb
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_spread.csv", rob); write_csv(RES / "rebuild.csv", reb)
    write_csv(DATA / "finish_per_tour.csv", [{"tour": t + 1, "finish_base": R(fin[1.0][t]), "finish_double": R(fin[2.0][t]),
              "free_base": R(free[1.0][t]), "free_double": R(free[2.0][t])} for t in range(len(ext))])
    figs(out, ext, rl)
    print(json.dumps(out["main"], ensure_ascii=False, indent=0)); [print(r) for r in rob + reb]
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def figs(out, ext, rl):
    m, rob = out["main"], out["robust"]
    # 図1：ばらつきの倍率と終わる時刻
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = [r["sd_formula"] for r in rob]
    ax.plot(x, [r["finish_round"] for r in rob], "o-", color=BLUE, label="回ごとにそろえる進め方")
    ax.plot(x, [r["finish_free"] for r in rob], "s-", color=ORANGE, label="空いた台から始める進め方")
    for r in rob:
        ax.text(r["sd_formula"], r["finish_round"] + 8, f"{r['finish_round']:.1f}", ha="center", fontsize=9)
        ax.text(r["sd_formula"], r["finish_free"] - 27, f"{r['finish_free']:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{f:g}倍\n{R(v, 2):.2f}分" for f, v in zip(FACTORS, x)])
    ax.set_ylim(0, 470); ax.set_xlabel("1試合の長さの標準偏差（平均はどれも25分）"); ax.set_ylabel("終わる時刻の平均（分）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("平均が同じでも、ばらつくほど終わる時刻は遅くなる")
    save(fig, f"a{NO}_by_spread.png", SRC, y=-0.07)
    # 図2：回ごとの長さ
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    i = np.arange(6)
    a, b = m["round_len_base"], m["round_len_double"]
    ax.bar(i - .2, a, .38, color=LIGHT, label="もとのばらつき"); ax.bar(i + .2, b, .38, color=BLUE, label="ばらつき2倍")
    for k in i:
        ax.text(k + .2, b[k] + 2, f"{m['round_ext'][k]:+.1f}分", ha="center", fontsize=9)
    ax.set_xticks(i, ["1回戦\n32試合", "2回戦\n16試合", "3回戦\n8試合", "4回戦\n4試合", "準決勝\n2試合", "決勝\n1試合"])
    ax.set_ylabel("回の長さの平均（分）"); ax.set_ylim(0, max(b) * 1.15); ax.legend(frameon=False, fontsize=9)
    ax.set_title("延びは1〜3回戦で大きく、決勝ではほぼ0")
    save(fig, f"a{NO}_by_round.png", SRC + "。回ごとにそろえる進め方")
    # 図3：大会ごとの延び
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    lo, hi = np.floor(ext.min() / 10) * 10, np.ceil(ext.max() / 10) * 10
    ax.hist(ext, bins=np.arange(lo, hi + 10, 10), color=BLUE)
    ax.axvline(0, color=INK, lw=1); ax.axvline(m["ext"]["mean"], color=ORANGE, ls="--")
    ax.text(m["ext"]["mean"] + 3, ax.get_ylim()[1] * .97, f"平均 {m['ext']['mean']:.1f}分", color=ORANGE, fontsize=10, va="top")
    ax.set_xlabel("終わる時刻の延び（分、大会ごと。右ほど遅くなった）"); ax.set_ylabel("大会の数（1,000のうち）")
    ax.set_title(f"早く終わった大会も{m['earlier_tours']}ある")
    save(fig, f"a{NO}_ext_hist.png", SRC + "。同じ試合には同じ乱数を使う")


if __name__ == "__main__":
    main()
