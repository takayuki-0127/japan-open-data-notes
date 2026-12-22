"""2640 同時にいる数の平均を「出る速さ×いる時間」で見込むと、上限に届く人では本当の平均をどれだけ多く見るのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回の乱数をそのまま使う（場面で新しく乱数を引かない）。
一定2秒・上限20。見込み＝置いた出る速さ0.5体/秒×いる時間（その回の10分の中で倒された敵の、出てから倒されるまでの平均）。
本当の平均＝時間で平均した同時にいる数。主は上限に届く遊ぶ人D（2.2秒）・E（2.5秒）、比べに B（1.8秒）・C（2.0秒）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, count_stats, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2640
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（10,000回、乱数 seed 2637）"
RATE = 0.5      # 置いた出る速さ（体/秒）


def measure(A, S, cap=20):
    r = run_drop(A, S, cap=cap)
    st = count_stats(r["A"], r["D"], minutes=False)
    true = st["mean"]
    spawned = (r["A"] < T_PLAY)
    killed = np.isfinite(r["D"]) & (r["D"] < T_PLAY)
    wk = np.nanmean(np.where(killed, r["D"] - r["A"], np.nan), 1)                 # 倒された敵だけのいる時間
    wt = np.nanmean(np.where(spawned, np.minimum(r["D"], T_PLAY) - r["A"], np.nan), 1)   # 出た敵全部（600秒で切る）
    rate_act = r["spawned"] / T_PLAY
    est = RATE * wk                  # 見込み（置いた速さ×倒された敵だけのいる時間）
    fix_rate = rate_act * wk         # 速さだけ実際に出た数で直す
    fix_stay = RATE * wt             # いる時間だけ600秒で切った全部の敵で直す
    both = rate_act * wt             # 両方直す（作りどおり本当の平均と一致）
    tm = true.mean()
    o = {"true_mean": float(tm), "W_killed": float(wk.mean()), "W_trunc": float(wt.mean()),
         "rate_actual": float(rate_act.mean()), "spawned": float(r["spawned"].mean()), "blocked": float(r["blocked"].mean()),
         "alive_end": float((spawned & (r["D"] > T_PLAY)).sum(1).mean()),
         "est": float(est.mean()), "over_pct": float(100 * (est.mean() / tm - 1)),
         "over_pct_per_play_mean": float(100 * np.mean(est / true - 1)),
         "over_pct_per_play_q10": float(100 * q_inv(est / true - 1, 0.1)),
         "over_pct_per_play_q90": float(100 * q_inv(est / true - 1, 0.9)),
         "fix_rate": float(fix_rate.mean()), "fix_rate_over_pct": float(100 * (fix_rate.mean() / tm - 1)),
         "fix_stay": float(fix_stay.mean()), "fix_stay_over_pct": float(100 * (fix_stay.mean() / tm - 1)),
         "both": float(both.mean()), "both_maxdiff": float(np.abs(both - true).max())}
    per = np.stack([true, wk, r["spawned"], est], 1)
    return o, per


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    C = spawn_const(F); R = spawn_random(F)

    m, per = {}, {}
    for p in ("B", "C", "D", "E"):
        m[p], per[p] = measure(C, kill_sym(F, PLAYERS[p]))
        print(p, round(time.time() - t0, 1))
    out["main"] = m

    rob = []
    def add(name, p, cap, o):
        rob.append({"variant": name, "player": p, "cap": cap, "true_mean": o["true_mean"], "est": o["est"],
                    "over_pct": o["over_pct"], "fix_rate_over_pct": o["fix_rate_over_pct"],
                    "fix_stay_over_pct": o["fix_stay_over_pct"], "W_killed": o["W_killed"], "blocked": o["blocked"],
                    "alive_end": o["alive_end"], "both_maxdiff": o["both_maxdiff"]})
    for p in ("B", "C", "D", "E"):
        add("一定2秒・上限20（主）", p, 20, m[p])
    for cap in (30, 40):
        for p in ("D", "E"):
            add(f"一定2秒・上限{cap}", p, cap, measure(C, kill_sym(F, PLAYERS[p]), cap=cap)[0])
            print(cap, p, round(time.time() - t0, 1))
    for p in ("B", "D", "E"):
        add("でたらめ（平均2秒）・上限20", p, 20, measure(R, kill_sym(F, PLAYERS[p]))[0])
        print("random", p, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "plays_D_E.csv", "w", encoding="utf-8") as f:
        f.write("play,D_true_mean,D_stay_killed,D_spawned,D_est,E_true_mean,E_stay_killed,E_spawned,E_est\n")
        for i in range(per["D"].shape[0]):
            d, e = per["D"][i], per["E"][i]
            f.write(f"{i + 1},{d[0]:.6f},{d[1]:.6f},{int(d[2])},{d[3]:.6f},{e[0]:.6f},{e[1]:.6f},{int(e[2])},{e[3]:.6f}\n")

    # ---- 図1：見込みと本当の平均（B〜E） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ps = ("B", "C", "D", "E"); w = 0.36
    xs = np.arange(4)
    ax.bar(xs - w / 2, [m[p]["est"] for p in ps], width=w, color=ORANGE, label="見込み：0.5体/秒×倒された敵のいる時間")
    ax.bar(xs + w / 2, [m[p]["true_mean"] for p in ps], width=w, color=BLUE, label="本当の平均（時間で平均した数）")
    for i, p in enumerate(ps):
        ax.text(i - w / 2, m[p]["est"] + 0.3, f"{m[p]['est']:.3f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, m[p]["true_mean"] + 0.3, f"{m[p]['true_mean']:.3f}", ha="center", fontsize=8.5)
        ax.text(i, -2.6, f"{m[p]['over_pct']:+.3f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"遊ぶ人{p}（{PLAYERS[p]}秒）" for p in ps])
    ax.set_ylim(-3.2, 23.5); ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel("同時にいる数の平均（体）"); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("一定2秒・上限20：見込みと本当の平均（下の数字は見込みの多さ）", fontsize=11.5)
    save(fig, f"a{NO}_est_vs_true.png", SRC)

    # ---- 図2：ずれを1つずつ直す（D・E） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=False)
    labs = ["見込み", "速さを\n直す", "いる時間\nを直す", "両方を\n直す", "本当の\n平均"]
    for ax, p in zip(axes, ("D", "E")):
        v = [m[p]["est"], m[p]["fix_rate"], m[p]["fix_stay"], m[p]["both"], m[p]["true_mean"]]
        cols = [ORANGE, LIGHT, LIGHT, GREEN, BLUE]
        ax.bar(range(5), v, color=cols, width=0.6)
        for i, vv in enumerate(v):
            ax.text(i, vv + 0.25, f"{vv:.3f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=9)
        ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("同時にいる数の平均（体）", fontsize=9.5)
        ax.set_title(f"遊ぶ人{p}（{PLAYERS[p]}秒）", fontsize=11)
    fig.suptitle("2つのずれ（捨てた分・倒されずに残った敵）を1つずつ直す", y=1.02)
    save(fig, f"a{NO}_two_gaps.png", SRC + "。一定2秒・上限20。速さを直す＝実際に出た数÷600 を掛ける、いる時間を直す＝倒されずに残った敵も600秒で切って入れる", y=-0.04)

    # ---- 図3：上限を変えたときの見込みの多さ（D・E） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    for p, col in (("D", ORANGE), ("E", BLUE)):
        caps = [20, 30, 40]
        v = [m[p]["over_pct"]] + [next(x["over_pct"] for x in rob if x["player"] == p and x["cap"] == c and x["variant"].startswith("一定")) for c in (30, 40)]
        ax.plot(caps, v, "o-", color=col, label=f"遊ぶ人{p}（{PLAYERS[p]}秒）")
        for c, vv in zip(caps, v):
            ax.text(c, vv + 0.8, f"{vv:.3f}%", ha="center", fontsize=8.5, color=col)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks([20, 30, 40]); ax.set_xlabel("同時にいる数の上限（体）"); ax.set_ylabel("見込みが本当の平均より多い割合（%）")
    ax.set_ylim(-2, 24); ax.legend(fontsize=9); ax.set_title("一定2秒：上限ごとの見込みの多さ（10,000回の平均どうしの比）", fontsize=11)
    save(fig, f"a{NO}_over_by_cap.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
