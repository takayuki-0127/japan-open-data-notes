"""2639 同時にいる数の上限20体で出なかった数は、倒すのに平均2.2秒の人で10分に何体になり、
上限を40体にすると何体減るのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回の乱数をそのまま使う（場面で新しく乱数を引かない）。
一定2秒、遊ぶ人D（倒す時間の平均2.2秒）、上限20 と40。上限に届いている時刻に出るはずだった敵（出なかった数）を回ごとに数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2639
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（10,000回、乱数 seed 2637）"
RATE_D = 0.5 - 1 / PLAYERS["D"]
CAPS = (20, 30, 40)


def first_reach(r, th):
    """同時にいる数が初めて th 体になった時刻（届かなければ inf）。出た瞬間の数で見る（企画の確かめのコードと同じ）"""
    A, D = r["A"], r["D"]
    N, K = A.shape
    acc = np.isfinite(A)
    idx = np.argsort(~acc, axis=1, kind="stable")
    a = np.take_along_axis(A, idx, 1); d = np.take_along_axis(D, idx, 1)
    res = np.full(N, np.inf)
    for i in range(N):
        n = int(np.isfinite(a[i]).sum())
        ai = a[i, :n]; di = d[i, :n]
        cnt = np.arange(1, n + 1) - np.searchsorted(di, ai, side="right")
        h = np.nonzero(cnt >= th)[0]
        if len(h):
            res[i] = ai[h[0]]
    return res


def bstat(b):
    b = np.asarray(b)
    return {"mean": float(b.mean()), "zero_share_pct": float(100 * (b == 0).mean()), "q10": float(q_inv(b, 0.1)),
            "q50": float(q_inv(b, 0.5)), "q90": float(q_inv(b, 0.9)), "q99": float(q_inv(b, 0.99)), "max": int(b.max())}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    C = spawn_const(F); R = spawn_random(F)

    res = {}
    blk = {}
    for nm, A in (("const", C), ("random", R)):
        for p in ("C", "D", "E"):
            S = kill_sym(F, PLAYERS[p])
            for cap in CAPS:
                if nm == "random" and p == "C" and cap != 20:
                    continue
                r = run_drop(A, S, cap=cap)
                key = f"{nm}_{p}_cap{cap}"
                res[key] = {"blocked": bstat(r["blocked"]), "spawned": float(r["spawned"].mean())}
                blk[key] = r["blocked"].copy()
                if nm == "const" and p == "D" and cap == 20:
                    fr = first_reach(r, 20)
                    ok = np.isfinite(fr)
                    res[key]["reach20_share_pct"] = float(100 * ok.mean())
                    res[key]["reach20_q50"] = float(q_inv(fr[ok], 0.5))
                    res[key]["reach20_q10"] = float(q_inv(fr[ok], 0.1))
                    res[key]["reach20_q90"] = float(q_inv(fr[ok], 0.9))
                    frD = fr
                    # 回ごとの式：届いた時刻から600秒まで、0.04545体/秒ずつ出ない
                    est = np.where(ok, (T_PLAY - np.where(ok, fr, T_PLAY)) * RATE_D, 0.0)
                    res[key]["formula_from_own_reach_mean"] = float(est.mean())
                del r
                print(key, round(time.time() - t0, 1))
    for nm in ("const", "random"):
        for p in ("C", "D", "E"):
            k20, k40 = f"{nm}_{p}_cap20", f"{nm}_{p}_cap40"
            if k40 in blk:
                d = blk[k20] - blk[k40]
                res[f"{nm}_{p}_diff_20_40"] = {"mean": float(d.mean()), "q10": float(q_inv(d, 0.1)), "q50": float(q_inv(d, 0.5)),
                                               "q90": float(q_inv(d, 0.9)), "min": int(d.min()), "max": int(d.max()),
                                               "share_eq_20_pct": float(100 * (d == 20).mean())}
    res["formula_D"] = {"rate_per_sec": RATE_D, "reach20_sec": 20 / RATE_D, "reach40_sec": 40 / RATE_D,
                        "blocked_cap20": max(0.0, (T_PLAY - 20 / RATE_D) * RATE_D), "blocked_cap30": max(0.0, (T_PLAY - 30 / RATE_D) * RATE_D),
                        "blocked_cap40": max(0.0, (T_PLAY - 40 / RATE_D) * RATE_D)}
    out["main"] = res
    del C, R, F

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for nm, lab in (("const", "一定2秒"), ("random", "でたらめ（平均2秒）")):
        for p in ("C", "D", "E"):
            for cap in CAPS:
                k = f"{nm}_{p}_cap{cap}"
                if k in res:
                    b = res[k]["blocked"]
                    rows.append({"spawn": lab, "player": p, "kill_mean_sec": PLAYERS[p], "cap": cap, "blocked_mean": b["mean"],
                                 "zero_share_pct": b["zero_share_pct"], "q50": b["q50"], "q90": b["q90"], "q99": b["q99"],
                                 "max": b["max"], "spawned_mean": res[k]["spawned"]})
    with open(RES / "blocked_by_cap.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "plays_D.csv", "w", encoding="utf-8") as f:
        f.write("play,reach20_sec,blocked_cap20,blocked_cap30,blocked_cap40\n")
        for i in range(len(frD)):
            rr = "" if not np.isfinite(frD[i]) else f"{frD[i]:.6f}"
            f.write(f"{i + 1},{rr},{blk['const_D_cap20'][i]},{blk['const_D_cap30'][i]},{blk['const_D_cap40'][i]}\n")

    # ---- 図1：上限ごとの出なかった数（C・D・E、一定2秒） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    w = 0.26
    cols = {20: ORANGE, 30: LIGHT, 40: BLUE}
    for j, cap in enumerate(CAPS):
        v = [res[f"const_{p}_cap{cap}"]["blocked"]["mean"] for p in ("C", "D", "E")]
        xs = np.arange(3) + (j - 1) * w
        ax.bar(xs, v, width=w, color=cols[cap], label=f"上限{cap}")
        for xx, vv in zip(xs, v):
            lab = "0" if vv == 0 else f"{vv:.4f}".rstrip("0").rstrip(".")
            ax.text(xx, vv + 0.6, lab, ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"遊ぶ人{p}（{PLAYERS[p]}秒）" for p in ("C", "D", "E")])
    ax.set_ylabel("10分で上限のため出なかった数（体、平均）"); ax.set_ylim(0, 47)
    ax.legend(fontsize=9); ax.set_title("一定2秒：上限を20・30・40体にしたときの出なかった数（10,000回の平均）", fontsize=11)
    save(fig, f"a{NO}_blocked_by_cap.png", SRC)

    # ---- 図2：D の回ごとの出なかった数（上限20 と40） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b20, b40 = blk["const_D_cap20"], blk["const_D_cap40"]
    bins = np.arange(-0.5, max(b20.max(), b40.max()) + 1.5, 1)
    ax.hist(b20, bins=bins, color=ORANGE, alpha=0.9, label=f"上限20（平均{res['const_D_cap20']['blocked']['mean']:.4f}体）")
    ax.hist(b40, bins=bins, color=BLUE, alpha=0.6, label=f"上限40（平均{res['const_D_cap40']['blocked']['mean']:.4f}体）")
    ax.axvline(res["formula_D"]["blocked_cap20"], color=GRAY, ls="--", lw=1.2)
    ax.text(res["formula_D"]["blocked_cap20"] - 0.4, 6200, "式7.273体", fontsize=9, color=GRAY, ha="right")
    ax.set_yscale("log"); ax.set_xlabel("1回（10分）で上限のため出なかった数（体）"); ax.set_ylabel("回の数（対数の目盛り）")
    ax.legend(fontsize=9); ax.set_title("遊ぶ人D（2.2秒）・一定2秒：回ごとの出なかった数")
    save(fig, f"a{NO}_D_hist.png", SRC)

    # ---- 図3：上限20 に届いた時刻と出なかった数（D） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ok = np.isfinite(frD)
    rng_j = np.linspace(-0.25, 0.25, 7)[np.arange(ok.sum()) % 7]   # 重なりを見やすくする小さなずらし（乱数は使わない）
    ax.scatter(frD[ok], b20[ok] + rng_j, s=3, color=ORANGE, alpha=0.25, lw=0)
    tt = np.linspace(0, T_PLAY, 50)
    ax.plot(tt, (T_PLAY - tt) * RATE_D, color=INK, lw=1.2, label="式：(600−届いた時刻)×0.04545")
    ax.axvline(res["formula_D"]["reach20_sec"], color=GRAY, ls="--", lw=1)
    ax.text(res["formula_D"]["reach20_sec"] + 5, 24, "式で届く440秒", fontsize=9, color=GRAY)
    ax.axvline(res["const_D_cap20"]["reach20_q50"], color=ORANGE, ls="-", lw=1)
    ax.text(res["const_D_cap20"]["reach20_q50"] - 5, 24, f"中央値{res['const_D_cap20']['reach20_q50']:.0f}秒", fontsize=9, color=ORANGE, ha="right")
    ax.set_xlim(150, 600); ax.set_ylim(-1, 27)
    ax.set_xlabel("上限20 に初めて届いた時刻（秒）"); ax.set_ylabel("出なかった数（体）")
    ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax.set_title("遊ぶ人D・上限20：早く届いた回ほど多く出ない（1点が1回）")
    save(fig, f"a{NO}_reach_vs_blocked.png", SRC + "。点は縦に最大0.25体ずらして重なりを見やすくした")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
