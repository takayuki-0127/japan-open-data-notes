"""2716 4つの技を待ち時間の明けた順に使う決まりと効き目の大きい順に使う決まりとで、60秒の効き目の合計はどれだけ違うのか？（技の待ち時間）

企画160の共通の場（場の種2709）。縮める道具なし。simulate の rule="ready"（明けた順）と rule="power"（効き目の大きい順）。
主：60秒の戦い1回（乱数を使わない。作りどおりに決まる値）。並べて：共通の場の100,000回の長さの平均と、戦いごとにどちらが多いか。
確かめ：動き0.5秒・2秒、長さ30.0〜300.0秒の0.1秒刻み（2,701通り）、場の作り直し（seed 271601〜271605）。
場面のくり返しの乱数は使わない（場面の種2716は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, field_check, FIELD_EXPECTED, round_half_up, q_inv, CD_MS, POWER, SKILLS, MOTION_MS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2716
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場（乱数 seed 2709）、縮める道具なし"
R4 = lambda x: round_half_up(x, 4)
GRID = np.arange(300, 3001, dtype=np.int64) * 100
MOTIONS = (500, 1000, 2000)


def trace(L_ms, rule, motion_ms=MOTION_MS):
    """1回の戦いで、使った時刻と技を順に書き出す（simulate と同じ決まり）"""
    ready = [0, 0, 0, 0]; free = 0; log = []
    while True:
        t = max(free, min(ready))
        if t >= L_ms:
            break
        av = [i for i in range(4) if ready[i] <= t]
        if rule == "ready":
            k = min(av, key=lambda i: (ready[i], i))
        else:
            k = min(av, key=lambda i: (-int(POWER[i]), i))
        log.append((t, k))
        ready[k] = t + int(CD_MS[k]); free = t + motion_ms
    return log


def compare(L, motion_ms=MOTION_MS):
    cR, tR = simulate(L, rule="ready", motion_ms=motion_ms)
    cP, tP = simulate(L, rule="power", motion_ms=motion_ms)
    d = tP - tR
    return cR, tR, cP, tP, d


def summary(L, motion_ms=MOTION_MS):
    cR, tR, cP, tP, d = compare(L, motion_ms)
    return {"ready_total_mean": R4(tR.mean()), "power_total_mean": R4(tP.mean()),
            "diff_mean": R4(d.mean()), "diff_pct_of_means": R4((tP.mean() / tR.mean() - 1) * 100),
            "diff_pct_per_battle_mean": R4((tP / tR - 1).mean() * 100),
            "share_power_more_pct": R4((d > 0).mean() * 100), "share_ready_more_pct": R4((d < 0).mean() * 100),
            "share_equal_pct": R4((d == 0).mean() * 100),
            "ready_counts_mean": [R4(x) for x in cR.mean(axis=0)], "power_counts_mean": [R4(x) for x in cP.mean(axis=0)]}, d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = make_field()["L_ms"]

    # ---- 主：60秒の戦い1回 ----
    L60 = np.array([60000])
    cR, tR, cP, tP, _ = compare(L60)
    logR, logP = trace(60000, "ready"), trace(60000, "power")
    trace_ok = ([sum(1 for _, k in logR if k == i) for i in range(4)] == [int(x) for x in cR[0]] and
                [sum(1 for _, k in logP if k == i) for i in range(4)] == [int(x) for x in cP[0]])
    out["main"] = {"L_s": 60, "ready_counts": [int(x) for x in cR[0]], "ready_total": int(tR[0]),
                   "power_counts": [int(x) for x in cP[0]], "power_total": int(tP[0]),
                   "diff": int(tP[0] - tR[0]), "diff_pct": R4((tP[0] / tR[0] - 1) * 100),
                   "ready_uses": len(logR), "power_uses": len(logP), "trace_matches_simulate": bool(trace_ok),
                   "ready_last_use_s": logR[-1][0] / 1000, "power_last_use_s": logP[-1][0] / 1000}

    # ---- 共通の場の100,000回 ----
    fs, d = summary(L)
    fs["diff_q10_q50_q90"] = [R4(q_inv(d, q)) for q in (0.1, 0.5, 0.9)]
    fs["diff_min_max"] = [int(d.min()), int(d.max())]
    out["field"] = fs
    vals, cnts = np.unique(d, return_counts=True)

    # ---- 確かめ：動きの長さ ----
    mot = []
    for mm in MOTIONS:
        a = compare(L60, mm)
        s = fs if mm == MOTION_MS else summary(L, mm)[0]
        mot.append({"motion_ms": mm, "L60_ready_total": int(a[1][0]), "L60_power_total": int(a[3][0]),
                    "L60_diff": int(a[3][0] - a[1][0]), "L60_diff_pct": R4((a[3][0] / a[1][0] - 1) * 100),
                    "L60_ready_counts": "・".join(str(int(x)) for x in a[0][0]), "L60_power_counts": "・".join(str(int(x)) for x in a[2][0]),
                    "field_ready_mean": s["ready_total_mean"], "field_power_mean": s["power_total_mean"],
                    "field_diff_pct_of_means": s["diff_pct_of_means"],
                    "field_share_power_more_pct": s["share_power_more_pct"], "field_share_ready_more_pct": s["share_ready_more_pct"],
                    "field_share_equal_pct": s["share_equal_pct"]})
    out["motions"] = mot

    # ---- 確かめ：0.1秒刻みの長さ（2,701通り） ----
    gR = simulate(GRID, rule="ready")[1]; gP = simulate(GRID, rule="power")[1]
    gd = gP - gR
    out["grid"] = {"n_lengths": int(len(GRID)), "share_power_more_pct": R4((gd > 0).mean() * 100),
                   "share_ready_more_pct": R4((gd < 0).mean() * 100), "share_equal_pct": R4((gd == 0).mean() * 100),
                   "diff_min_max": [int(gd.min()), int(gd.max())],
                   "L_diff_min_s": round_half_up(GRID[np.argmin(gd)] / 1000, 1), "L_diff_max_s": round_half_up(GRID[np.argmax(gd)] / 1000, 1),
                   "sign_changes": int(np.sum(np.sign(gd[1:]) != np.sign(gd[:-1])))}

    # ---- 確かめ：場の作り直し ----
    rob = [{"variant": "共通の場（seed 2709）", "seed": 2709, **{k: fs[k] for k in
            ("ready_total_mean", "power_total_mean", "diff_pct_of_means", "share_power_more_pct", "share_ready_more_pct", "share_equal_pct")}}]
    for k in range(1, 6):
        s = NO * 100 + k
        sk = summary(make_field(seed=s)["L_ms"])[0]
        rob.append({"variant": f"作り直し seed {s}", "seed": s, **{kk: sk[kk] for kk in
                    ("ready_total_mean", "power_total_mean", "diff_pct_of_means", "share_power_more_pct", "share_ready_more_pct", "share_equal_pct")}})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(str(x[k]) for k in ks) + "\n")
    wcsv(RES / "motions.csv", mot)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "L60_trace.csv", "w", encoding="utf-8") as f:
        f.write("rule,order,time_s,skill,power\n")
        for name, lg in (("明けた順", logR), ("効き目の大きい順", logP)):
            for i, (t, k) in enumerate(lg):
                f.write(f"{name},{i + 1},{t / 1000:.1f},{SKILLS[k]},{int(POWER[k])}\n")
    with open(DATA / "grid_diff.csv", "w", encoding="utf-8") as f:
        f.write("L_s,ready_total,power_total,diff\n")
        for i in range(len(GRID)):
            f.write(f"{GRID[i] / 1000:.1f},{gR[i]},{gP[i]},{gd[i]}\n")
    with open(DATA / "field_diff_counts.csv", "w", encoding="utf-8") as f:
        f.write("diff,battles\n")
        for v, c in zip(vals, cnts):
            f.write(f"{int(v)},{int(c)}\n")

    # ---- 図1：60秒の戦いで、いつどの技を使ったか ----
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    cols = [LIGHT, BLUE, GREEN, ORANGE]
    for y, lg in ((1, logR), (0, logP)):
        for t, k in lg:
            ax.barh(y, 0.9, left=t / 1000, height=0.55, color=cols[k], edgecolor="white", lw=0.3)
    for k in range(4):
        ax.barh(-5, 0, color=cols[k], label=f"{SKILLS[k]}（{int(CD_MS[k]) // 1000}秒・{int(POWER[k])}点）")
    ax.set_yticks([1, 0])
    ax.set_yticklabels([f"明けた順\n{'・'.join(str(int(x)) for x in cR[0])}回、{int(tR[0]):,}点",
                        f"効き目の大きい順\n{'・'.join(str(int(x)) for x in cP[0])}回、{int(tP[0]):,}点"], fontsize=9)
    ax.set_ylim(-0.5, 1.5); ax.set_xlim(0, 60.5)
    ax.set_xlabel("戦いの時刻（秒）。1つの帯＝技を1回使った（動き1秒）")
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("60秒の戦い：使う順の決まりで、技1 と技2 の回数が入れかわる", pad=28)
    save(fig, f"a{NO}_L60_timeline.png", SRC + "。戦い1回（乱数を使わない）", y=-0.06)

    # ---- 図2：長さごとの差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(GRID / 1000, gd, color=BLUE, lw=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.plot([60], [out["main"]["diff"]], "o", color=ORANGE, ms=6)
    ax.annotate(f"60秒：+{out['main']['diff']}点", (60, out["main"]["diff"]), (75, gd.max() * 0.85), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(30, 300)
    ax.set_xlabel("戦いの長さ（秒、0.1秒刻み）")
    ax.set_ylabel("効き目の合計の差（点）\n（効き目の大きい順−明けた順）", fontsize=9.5, linespacing=1.5)
    ax.set_title("長さで差の向きが何度も入れかわる（0より上＝効き目の大きい順が多い）")
    save(fig, f"a{NO}_diff_by_length.png", SRC + "。長さ30.0〜300.0秒の2,701通り、動き1秒")

    # ---- 図3：動きの長さと差 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    xl = [f"動き{m / 1000:g}秒" + ("\n（共通の場）" if m == MOTION_MS else "") for m in MOTIONS]
    for ax, key, tt in ((axes[0], "L60_diff_pct", "60秒の戦い1回"), (axes[1], "field_diff_pct_of_means", "100,000回の長さの平均どうし")):
        v = [m[key] for m in mot]
        ax.bar(range(3), v, color=[ORANGE if x > 0 else (BLUE if x < 0 else GRAY) for x in v], width=0.55)
        for i, x in enumerate(v):
            ax.text(i, x + (0.12 if x >= 0 else -0.12), f"{x:+.4f}%", ha="center", va="bottom" if x >= 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(xl, fontsize=9)
        ax.set_ylim(-4.2, 2.2); ax.set_title(tt, fontsize=11)
    axes[0].set_ylabel("効き目の大きい順の合計が\n明けた順より多い割合（%）", fontsize=9.5, linespacing=1.5)
    fig.suptitle("差は数% 以内で、動きの長さと見る物差しで向きが変わる", y=1.02)
    fig.tight_layout()
    save(fig, f"a{NO}_diff_by_motion.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
