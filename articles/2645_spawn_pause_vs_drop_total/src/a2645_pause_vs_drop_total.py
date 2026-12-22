"""2645 上限に届いている間は出る時計を止める決まりと、止めずにその1体を捨てる決まりとで、10分で出る合計は何体違うのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回をそのまま使う（場面で新しく乱数を引かない。場面の種2645は使わない）。
主な比べ：波の出方（1分ごとに、はじめの20秒は1秒に1体、残り40秒は4秒に1体）・遊ぶ人B（倒す時間の平均1.8秒）・上限8。
  捨てる決まり：上限に届いている時刻に出るはずの敵は出ない（run_drop、共通の場の既定）
  時計を止める決まり：上限に届いた瞬間に出る時計が止まり、いちばん早く出た敵が倒されたら動きだし、
                      そこから次の間隔の秒数のあとに次が出る（run_pause）。間隔は波の並びを順に使う（止まった分だけ後ろにずれる）
「出る合計」＝10分（600秒）の中で実際に出た数。
確かめ：上限5・10・20、遊ぶ人A・C、一定2秒・上限20 の遊ぶ人D・E（差0体になる確かめ）。
"""
import gc
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_wave, kill_sym, run_drop, run_pause, count_stats, field_check,
                    q_inv, round_half_up, FIELD_EXPECTED, PLAYERS, T_PLAY, INTERVAL, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2645）。企画154の共通の場（乱数 seed 2637）"
T = T_PLAY


def wave_intervals(W):
    """波の出方の間隔の並び（k 体目のあと何秒で次か）。時計を止める決まりでは、この並びを順に使う
    （企画の確かめのコードの wave_intervals と同じ）"""
    w = W[0][np.isfinite(W[0])]
    iv = np.diff(np.append(w, T))
    I = np.full(W.shape, 4.0); I[:, :len(iv)] = iv
    return I


def killed_of(r):
    return (np.isfinite(r["D"]) & (r["D"] < T)).sum(1)


def stopped_sec(r, I):
    """時計を止める決まりで、時計が止まっていた秒（出た敵どうしの間が、置いた間隔より長かった分の合計。600秒までに出た敵の間だけ）"""
    A = r["A"]
    tot = np.zeros(A.shape[0])
    for k in range(1, A.shape[1]):
        fin = np.isfinite(A[:, k])
        if not fin.any():
            break
        tot += np.where(fin, A[:, k] - A[:, k - 1] - I[:, k - 1], 0.0)
    return tot


def compare(A, I, S, cap, with_stats=False):
    """2つの決まりを流して比べる。メモリを軽くするため、1つずつ流して数えたら倒し終わる時刻を捨てる（出た時刻だけ返す）"""
    o = {"cap": cap}
    res = {}
    for nm in ("drop", "pause"):
        r = run_drop(A, S, cap) if nm == "drop" else run_pause(I, S, cap)
        res[nm] = {"A": r["A"], "spawned": r["spawned"], "blocked": r["blocked"], "killed": killed_of(r)}
        if with_stats:
            st = count_stats(r["A"], r["D"], minutes=False)
            o[f"{nm}_mean_count"] = float(st["mean"].mean()); o[f"{nm}_max_count"] = float(st["max"].mean())
            del st
        del r
        gc.collect()
    rd, rp = res["drop"], res["pause"]
    ds, ps = rd["spawned"], rp["spawned"]
    diff = ps - ds
    o.update({"drop_spawned": float(ds.mean()), "pause_spawned": float(ps.mean()),
         "diff_pause_minus_drop": float(diff.mean()),
         "diff_q10": float(q_inv(diff, 0.1)), "diff_q50": float(q_inv(diff, 0.5)), "diff_q90": float(q_inv(diff, 0.9)),
         "diff_min": int(diff.min()), "diff_max": int(diff.max()),
         "share_pause_more": float((diff > 0).mean() * 100), "share_same": float((diff == 0).mean() * 100),
         "share_drop_more": float((diff < 0).mean() * 100),
         "drop_blocked": float(rd["blocked"].mean()), "pause_blocked_recorded": float(rp["blocked"].mean()),
         "drop_killed": float(rd["killed"].mean()), "pause_killed": float(rp["killed"].mean()),
         "pause_stopped_sec": float(stopped_sec(rp, I).mean())})
    return o, rd, rp


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del F["e"], F["place"], F["pos"]   # この記事では出る間隔の基・出る場所・遊ぶ人の場所を使わない（メモリを軽くする）
    gc.collect()
    W = spawn_wave(F); IW = wave_intervals(W)
    n_wave = int((W[0] < T).sum())

    # ---- 主な比べ：波・遊ぶ人B・上限8 ----
    SB = kill_sym(F, PLAYERS["B"])
    m, rd, rp = compare(W, IW, SB, 8, with_stats=True)
    m.update({"spawn": "wave", "player": "B", "wave_spawns_no_cap": n_wave,
              "pause_not_reached_by_600": n_wave - m["pause_spawned"],
              "diff_killed_pause_minus_drop": m["pause_killed"] - m["drop_killed"],
              "pause_alive_at_600": m["pause_spawned"] - m["pause_killed"]})
    # 上限で出なかった敵が出るはずだった時刻（1分の中の何秒目か）
    Wfin = np.isfinite(W) & (W < T)
    lost = Wfin & ~np.isfinite(rd["A"])
    lost_sec = np.floor(np.mod(W[lost], 60.0)).astype(int)
    lost_by_sec = np.bincount(lost_sec, minlength=60) / F["N"]
    m["drop_blocked_in_fast20_share"] = float(lost_by_sec[:20].sum() / lost_by_sec.sum() * 100)
    # 600秒までの積み上がり（1秒ごと、10,000回の平均）
    bins = np.arange(0, T + 1, 1.0)
    cum = {}
    for nm, A in (("wave_nocap", W), ("drop", rd["A"]), ("pause", rp["A"])):
        h, _ = np.histogram(A[np.isfinite(A)], bins=bins)
        cum[nm] = np.cumsum(h) / F["N"]
    play_cols = (rd["spawned"].copy(), rp["spawned"].copy(), rd["blocked"].copy(), rd["killed"], rp["killed"], stopped_sec(rp, IW))
    m["cum_diff_at_60s"] = [float(cum["pause"][s - 1] - cum["drop"][s - 1]) for s in range(60, 601, 60)]
    out["main"] = m
    del rd, rp, SB

    # ---- 確かめ ----
    rob = [dict(variant="波・遊ぶ人B・上限8（主な比べ）", spawn="wave", player="B", **{k: m[k] for k in (
        "cap", "drop_spawned", "pause_spawned", "diff_pause_minus_drop", "diff_q10", "diff_q90", "share_pause_more",
        "share_same", "share_drop_more", "drop_blocked", "drop_killed", "pause_killed", "pause_stopped_sec")})]
    for p, cap in (("B", 5), ("B", 10), ("B", 20), ("A", 8), ("C", 8), ("C", 10)):
        o, _, _ = compare(W, IW, kill_sym(F, PLAYERS[p]), cap, with_stats=(p, cap) == ("B", 20))
        if (p, cap) == ("B", 20):
            out["wave_B_cap20"] = {k: o[k] for k in ("drop_max_count", "pause_max_count", "drop_mean_count", "pause_mean_count",
                                                     "drop_blocked", "diff_pause_minus_drop")}
        rob.append(dict(variant=f"波・遊ぶ人{p}・上限{cap}", spawn="wave", player=p, **{k: o[k] for k in (
            "cap", "drop_spawned", "pause_spawned", "diff_pause_minus_drop", "diff_q10", "diff_q90", "share_pause_more",
            "share_same", "share_drop_more", "drop_blocked", "drop_killed", "pause_killed", "pause_stopped_sec")}))
    C = spawn_const(F); IC = np.full((F["N"], F["K"]), INTERVAL)
    const_same = {}
    for p in ("D", "E"):
        o, a, b = compare(C, IC, kill_sym(F, PLAYERS[p]), 20)
        const_same[p] = float((a["spawned"] == b["spawned"]).mean() * 100)
        rob.append(dict(variant=f"一定2秒・遊ぶ人{p}・上限20", spawn="const", player=p, **{k: o[k] for k in (
            "cap", "drop_spawned", "pause_spawned", "diff_pause_minus_drop", "diff_q10", "diff_q90", "share_pause_more",
            "share_same", "share_drop_more", "drop_blocked", "drop_killed", "pause_killed", "pause_stopped_sec")}))
    out["robust"] = rob
    out["const_same_per_play_share"] = const_same

    with open(RES / "a2645_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "plays_wave_B_cap8.csv", "w", encoding="utf-8") as f:
        f.write("play,drop_spawned,pause_spawned,diff,drop_blocked,drop_killed,pause_killed,pause_stopped_sec\n")
        for i in range(F["N"]):
            ds, ps, bl, kd, kp, st = (c[i] for c in play_cols)
            f.write(f"{i + 1},{ds},{ps},{ps - ds},{bl},{kd},{kp},{st:.6f}\n")
    with open(DATA / "drop_lost_by_second.csv", "w", encoding="utf-8") as f:
        f.write("second_in_minute,lost_per_play\n")
        for s in range(60):
            f.write(f"{s},{lost_by_sec[s]:.6f}\n")
    with open(DATA / "cumulative_spawned.csv", "w", encoding="utf-8") as f:
        f.write("sec,wave_nocap,drop,pause\n")
        for s in range(600):
            f.write(f"{s + 1},{cum['wave_nocap'][s]:.6f},{cum['drop'][s]:.6f},{cum['pause'][s]:.6f}\n")

    # ---- 図1：置き方ごとの差（時計を止める − 捨てる） ----
    fig, ax = plt.subplots(figsize=(10, 4.4))
    v = [x["diff_pause_minus_drop"] for x in rob]
    lab = [x["variant"].replace("（主な比べ）", "").replace("遊ぶ人", "").replace("・", "\n", 1).replace("・", "\n") for x in rob]
    col = [BLUE] + [LIGHT] * 6 + [GRAY, GRAY]
    ax.bar(range(len(v)), v, color=col, width=0.6)
    for k, vv in enumerate(v):
        ax.text(k, vv + 0.3, f"{round_half_up(vv, 3):.3f}体", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(v))); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylim(0, max(v) * 1.15)
    ax.set_ylabel("10分で出る合計の差（体、10,000回の平均）")
    ax.set_xlabel("出方・遊ぶ人・上限")
    ax.set_title("時計を止める決まりで出る合計 − 捨てる決まりで出る合計")
    save(fig, "a2645_diff_variants.png", SRC, y=-0.07)

    # ---- 図2：捨てる決まりで出なかった敵の、1分の中の時刻 ----
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.bar(np.arange(60) + 0.5, lost_by_sec, width=0.9, color=ORANGE, zorder=3)
    ax.axvspan(0, 20, color=LIGHT, alpha=0.35, lw=0, zorder=1)
    ax.text(10, lost_by_sec.max() * 1.05, "1秒に1体の20秒", ha="center", fontsize=9)
    ax.text(40, lost_by_sec.max() * 1.05, "4秒に1体の40秒", ha="center", fontsize=9)
    ax.set_xlim(0, 60); ax.set_ylim(0, lost_by_sec.max() * 1.18)
    ax.set_xlabel("1分の中の秒（出るはずだった時刻）"); ax.set_ylabel("出なかった数（10分で、1回あたり）")
    ax.set_title("捨てる決まり（波・遊ぶ人B・上限8）で出なかった敵の時刻")
    save(fig, "a2645_lost_by_second.png", SRC)

    # ---- 図3：出た数の積み上がりの差 ----
    fig, ax = plt.subplots(figsize=(9, 4.0))
    sec = np.arange(1, 601)
    ax.plot(sec, cum["wave_nocap"] - cum["drop"], color=ORANGE, lw=1.5, label="捨てる決まり：上限がない場合より少ない数")
    ax.plot(sec, cum["wave_nocap"] - cum["pause"], color=BLUE, lw=1.5, label="時計を止める決まり：上限がない場合より少ない数")
    ax.set_xlim(0, 600); ax.set_ylim(0, max((cum["wave_nocap"] - cum["drop"]).max(), (cum["wave_nocap"] - cum["pause"]).max()) * 1.1)
    ax.set_xticks(range(0, 601, 60))
    ax.set_xlabel("遊びの時刻（秒）"); ax.set_ylabel("その時刻までに出た数の不足（体、平均）")
    ax.set_title("上限がない波の出方と比べた、出た数の不足（遊ぶ人B・上限8）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2645_cumulative_gap.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
