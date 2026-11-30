"""1782 重いコマと軽いコマが交互に来ると、平均の描く時間が16.7msより短くても、
表示のコマ数と表示の間隔はどう乱れるのか？（画面のコマ数）

企画82の共通の場（場の種1773）の決まり（µs の整数、60Hz の書き換えの時刻、合わせる設定・待たずに出す設定、
下位1%のコマ数）を使う。主な比べは、ばらつきも引っかかりもない 8.000ms と25.000ms の交互（8ms から）と、
16.500ms 一定。乱数を使わないので1,000回とも同じ値になる。
確かめとして、共通の場の1,000回の乱数（z・u・s）でばらつき0.15と重い処理0.5%を足した場合も数える。
この場面は場面の乱数を使わない（場面の種1782は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, dur_us, low1_fps, field_check, q_inv, FIELD_EXPECTED, REFRESH_60, T_US,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場の決まり、乱数 seed 1773）"
R = np.concatenate([[0], REFRESH_60])       # R[0]=0、R[k]＝k回目の書き換えの時刻（k＝1〜3,600）
KMAX = 3600
NF = 8000                                    # 1回に描くコマの数の上限（場の z・u・s の数）
REF_MS = 1000 / 60


def sim_sync(D):
    """書き換えに合わせる設定（回×描いた順の描く時間 µs）。描き終わり f 以後（以上）の最初の書き換えで出し、
    その時刻に次を描き始める。出た時刻が60,000,000µs 以下のコマを数える。
    返り値：出た時刻の行列（出なかった所は -1）"""
    D = np.atleast_2d(D)
    n_run = D.shape[0]
    j = np.zeros(n_run, dtype=np.int64)
    alive = np.ones(n_run, dtype=bool)
    shown = np.full((n_run, KMAX), -1, dtype=np.int64)
    for i in range(KMAX):
        f = R[j] + D[:, i]
        k = np.searchsorted(R, f, side="left")
        ok = alive & (k <= KMAX)
        shown[:, i] = np.where(ok, R[np.minimum(k, KMAX)], -1)
        j = np.where(ok, k, j)
        alive = ok
        if not alive.any():
            break
    return shown


def sync_one(shown_row):
    t = shown_row[shown_row >= 0]
    iv = np.diff(np.concatenate([[0], t]))
    return t, iv


def nowait_one(d):
    """待たずに出す設定：描き終わりが60秒以下のコマ。書き換えの時刻までに描き終わった（以下）いちばん新しいコマを出す。
    返り値：描き終わり、画面に出たコマの番号、そのコマが初めて出た書き換えの時刻、画面に出たコマの間隔"""
    end = np.cumsum(d)
    keep = end <= T_US
    assert not keep.all()
    e = end[keep]
    idx = np.searchsorted(e, REFRESH_60, side="right") - 1
    ok = idx >= 0
    idx, rt = idx[ok], REFRESH_60[ok]
    newf = np.concatenate([[True], idx[1:] != idx[:-1]])
    first_t = rt[newf]
    iv = np.diff(np.concatenate([[0], first_t]))
    return e, idx[newf], first_t, iv


def ref_count(iv):
    """表示の間隔が書き換え何回分か（16,666〜16,667µs を1回と数える）"""
    return np.rint(iv / (1e6 / 60)).astype(int)


def share_by_ref(iv):
    n = ref_count(iv)
    return {"1": float(100 * np.mean(n == 1)), "2": float(100 * np.mean(n == 2)), "3+": float(100 * np.mean(n >= 3)),
            "0_or_less": float(100 * np.mean(n <= 0))}


def det_seq(a_us, b_us, n=NF):
    """a・b を a から交互に並べた描く時間（µs）"""
    d = np.empty(n, dtype=np.int64)
    d[0::2] = a_us; d[1::2] = b_us
    return d


def det_stats(d):
    """ばらつきのない並びを1回数える（1,000回とも同じ）"""
    sh = sim_sync(d[None, :])[0]
    t, iv = sync_one(sh)
    e, fidx, ft, iv_nw = nowait_one(d)
    return {"sync_fps": len(t) / 60, "sync_low1": float(low1_fps(iv)), "sync_iv_mean_ms": float(iv.mean() / 1000),
            "sync_iv_share_pct": share_by_ref(iv),
            "sync_draw_mean_ms": float(d[:len(t)].mean() / 1000),
            "nowait_draw_fps": len(e) / 60, "nowait_shown_fps": len(fidx) / 60,
            "nowait_not_shown_pct": float(100 * (1 - len(fidx) / len(e))),
            "nowait_shown_iv_share_pct": share_by_ref(iv_nw), "nowait_shown_low1": float(low1_fps(iv_nw))}, t, iv, e, ft


def var_stats(D):
    """場の乱数で作った描く時間（回×描いた順）を1,000回数える"""
    sh = sim_sync(D)
    fps, low, s1, s2, s3, nw_f, nw_sh, nw_s2 = [], [], [], [], [], [], [], []
    for r in range(D.shape[0]):
        t, iv = sync_one(sh[r])
        fps.append(len(t) / 60); low.append(low1_fps(iv))
        n = ref_count(iv)
        s1.append(100 * np.mean(n == 1)); s2.append(100 * np.mean(n == 2)); s3.append(100 * np.mean(n >= 3))
        e, fidx, ft, iv_nw = nowait_one(D[r])
        nw_f.append(len(e) / 60); nw_sh.append(len(fidx) / 60)
        nw_s2.append(100 * np.mean(ref_count(iv_nw) >= 2))
    a = lambda x: np.asarray(x, dtype=float)
    fps, low = a(fps), a(low)
    return {"sync_fps_mean": float(fps.mean()), "sync_fps_q10": float(q_inv(fps, 0.1)), "sync_fps_q50": float(q_inv(fps, 0.5)),
            "sync_fps_q90": float(q_inv(fps, 0.9)), "sync_low1_mean": float(low.mean()),
            "sync_iv1_pct_mean": float(a(s1).mean()), "sync_iv2_pct_mean": float(a(s2).mean()), "sync_iv3p_pct_mean": float(a(s3).mean()),
            "nowait_draw_fps_mean": float(a(nw_f).mean()), "nowait_shown_fps_mean": float(a(nw_sh).mean()),
            "nowait_shown_iv2p_pct_mean": float(a(nw_s2).mean())}, fps


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "note": "主な比べ（交互・一定）は乱数を使わないので1,000回とも同じ値。確かめ（ばらつきあり）は場の1,000回の乱数"}

    # ---- 主な比べ：8・25ms の交互と16.5ms 一定（ばらつき・引っかかりなし） ----
    alt, t_alt, iv_alt, e_alt, ft_alt = det_stats(det_seq(8000, 25000))
    con, t_con, iv_con, e_con, ft_con = det_stats(det_seq(16500, 16500))
    alt25, *_ = det_stats(det_seq(25000, 8000))
    out["main"] = {"alt_8_25": alt, "const_16_5": con, "alt_25_8_start_heavy": alt25,
                   "alt_mean_draw_ms": 16.5, "fps_if_mean_draw": 1000 / 16.5,
                   "alt_vs_const_fps_pct": float(100 * (alt["sync_fps"] / con["sync_fps"] - 1))}
    # 最初の6コマの時刻（図・本文用）
    out["first_frames_alt"] = {"sync_shown_us": [int(x) for x in t_alt[:6]], "sync_iv_us": [int(x) for x in iv_alt[:6]],
                               "nowait_end_us": [int(x) for x in e_alt[:6]], "nowait_first_shown_us": [int(x) for x in ft_alt[:6]]}
    print("main", alt["sync_fps"], con["sync_fps"], round(time.time() - t0, 1))

    # ---- 確かめ1：平均16.5ms の交互の組（差の大きさ） ----
    pairs = [(16500, 16500), (16000, 17000), (15000, 18000), (14000, 19000), (12000, 21000), (10000, 23000),
             (8000, 25000), (6000, 27000), (4000, 29000)]
    rows = []
    for a, b in pairs:
        s, *_ = det_stats(det_seq(a, b))
        rows.append({"light_ms": a / 1000, "heavy_ms": b / 1000, "sync_fps": s["sync_fps"], "sync_low1": s["sync_low1"],
                     "sync_iv2_pct": s["sync_iv_share_pct"]["2"], "nowait_draw_fps": s["nowait_draw_fps"],
                     "nowait_shown_fps": s["nowait_shown_fps"], "nowait_not_shown_pct": s["nowait_not_shown_pct"]})
    out["pairs_mean_16_5"] = rows
    # 確かめ2：重いほうを 16.667ms の前後で動かす（軽いほうは 8ms のまま。平均は変わる）
    rows2 = []
    for b in (16000, 16600, 16666, 16667, 16700, 17000, 20000, 25000, 33000, 33333, 33334, 34000):
        s, *_ = det_stats(det_seq(8000, b))
        rows2.append({"light_ms": 8.0, "heavy_ms": b / 1000, "mean_draw_ms": (8000 + b) / 2000, "sync_fps": s["sync_fps"],
                      "sync_low1": s["sync_low1"], "nowait_shown_fps": s["nowait_shown_fps"]})
    out["heavy_sweep_light8"] = rows2
    print("pairs", round(time.time() - t0, 1))

    # ---- 確かめ3：場の1,000回の乱数で、ばらつき0.15と重い処理0.5%を足す ----
    Z, U, S = [], [], []
    for z, u, s in iter_field():
        Z.append(z); U.append(u); S.append(s)
    Z, U, S = np.array(Z), np.array(U), np.array(S)
    med_alt = np.where(np.arange(NF) % 2 == 0, 8.0, 25.0)
    med_alt20 = np.where(np.arange(NF) % 2 == 0, 8.0, 20.0)
    var = {}
    fps_keep = {}
    for name, med, sd, hp in [("alt_8_25_sd015_heavy", med_alt, 0.15, 0.005), ("const_16_5_sd015_heavy", 16.5, 0.15, 0.005),
                              ("alt_8_25_sd015", med_alt, 0.15, 0.0), ("const_16_5_sd015", 16.5, 0.15, 0.0),
                              ("alt_8_25_sd005", med_alt, 0.05, 0.0), ("const_16_5_sd005", 16.5, 0.05, 0.0),
                              ("alt_8_20_sd015_heavy", med_alt20, 0.15, 0.005), ("const_14_sd015_heavy", 14.0, 0.15, 0.005)]:
        D = dur_us(med, Z, U, S, log_sd=sd, heavy_p=hp)
        var[name], fps_keep[name] = var_stats(D)
        var[name].update(log_sd=sd, heavy_p=hp)
        print(name, round(var[name]["sync_fps_mean"], 3), round(time.time() - t0, 1))
    # 1回ごとに交互が一定より少なかった割合（ばらつき0.15・重い処理あり）
    da, dc = fps_keep["alt_8_25_sd015_heavy"], fps_keep["const_16_5_sd015_heavy"]
    var["alt_lower_than_const_runs_pct_sd015_heavy"] = float(100 * np.mean(da < dc))
    var["alt_vs_const_fps_pct_sd015_heavy"] = float(100 * (da.mean() / dc.mean() - 1))
    db, dd = fps_keep["alt_8_20_sd015_heavy"], fps_keep["const_14_sd015_heavy"]
    var["alt_8_20_lower_than_const_14_runs_pct"] = float(100 * np.mean(db < dd))
    var["alt_8_20_vs_const_14_fps_pct"] = float(100 * (db.mean() / dd.mean() - 1))
    out["with_variation"] = var

    # ---- 書き出し ----
    with open(RES / "a1782_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "pairs_mean_16_5.csv", "w", encoding="utf-8") as f:
        keys = list(rows[0].keys()); f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" for k in keys) + "\n")
    with open(RES / "heavy_sweep_light8.csv", "w", encoding="utf-8") as f:
        keys = list(rows2[0].keys()); f.write(",".join(keys) + "\n")
        for x in rows2:
            f.write(",".join(f"{x[k]:.6f}" for k in keys) + "\n")
    with open(DATA / "alt_8_25_sync_frames.csv", "w", encoding="utf-8") as f:
        f.write("frame,draw_us,shown_us,interval_us,refreshes\n")
        d = det_seq(8000, 25000)
        for i, (t, v) in enumerate(zip(t_alt, iv_alt)):
            f.write(f"{i + 1},{d[i]},{t},{v},{ref_count(np.array([v]))[0]}\n")
    with open(DATA / "runs_with_variation.csv", "w", encoding="utf-8") as f:
        f.write("run,alt_8_25_sync_fps,const_16_5_sync_fps\n")
        for r in range(len(da)):
            f.write(f"{r + 1},{da[r]:.6f},{dc[r]:.6f}\n")

    # ---- 図1：最初の100ms の時刻の図 ----
    fig, ax = plt.subplots(figsize=(9, 3.6))
    lim = 120_000
    for k in range(1, 9):
        if R[k] <= lim:
            ax.axvline(R[k] / 1000, color=GRAY, lw=0.8, ls=":")
    def bars(y, starts, durs, shown, color, label):
        for i, (s0, dd) in enumerate(zip(starts, durs)):
            if s0 >= lim:
                break
            ax.barh(y, dd / 1000, left=s0 / 1000, height=0.5, color=color if i % 2 == 0 else LIGHT, edgecolor=INK, lw=0.5)
        for s in shown:
            if s <= lim:
                ax.plot(s / 1000, y + 0.38, marker="v", color=INK, ms=6)
    d_alt = det_seq(8000, 25000)
    st_alt = np.concatenate([[0], t_alt[:-1]])
    bars(1, st_alt, d_alt[:len(st_alt)], t_alt, ORANGE, "交互")
    d_con = det_seq(16500, 16500)
    st_con = np.concatenate([[0], t_con[:-1]])
    bars(0, st_con, d_con[:len(st_con)], t_con, BLUE, "一定")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["16.5ms 一定", "8ms と25ms の交互"])
    ax.set_xlim(0, lim / 1000); ax.set_ylim(-0.5, 1.7)
    ax.set_xlabel("時刻（ms）　点線＝60Hz の書き換え、▼＝画面に出た時刻")
    ax.set_title("書き換えに合わせる設定：25ms のコマは書き換え2回分を待つ")
    save(fig, "a1782_timeline.png", SRC + "。棒は描く時間（濃い色と薄い色が交互のコマ）")

    # ---- 図2：平均16.5ms の組ごとの表示のコマ数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    lab = [f"{r['light_ms']:g}と{r['heavy_ms']:g}" for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["sync_fps"] for r in rows], width=0.4, color=ORANGE, label="合わせる設定：表示のコマ数")
    ax.bar(x + 0.2, [r["nowait_shown_fps"] for r in rows], width=0.4, color=BLUE, label="待たずに出す設定：画面に出たコマ数")
    for xi, r in zip(x, rows):
        ax.text(xi - 0.2, r["sync_fps"] + 0.8, f"{r['sync_fps']:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, r["nowait_shown_fps"] + 0.8, f"{r['nowait_shown_fps']:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_xlabel("交互に描く2つのコマの描く時間（ms）。どれも平均16.5ms、ばらつきなし")
    ax.set_ylabel("1秒あたりのコマ数"); ax.set_ylim(0, 72)
    ax.legend(loc="upper center", fontsize=9, ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("平均16.5ms でも、交互なら合わせる設定は40.0コマ")
    save(fig, "a1782_pairs_fps.png", SRC)

    # ---- 図3：表示の間隔の内わけ（書き換え何回分か） ----
    fig, ax = plt.subplots(figsize=(9, 5.2))
    cases = [("8ms と25ms の交互・ばらつきなし", alt["sync_iv_share_pct"]["1"], alt["sync_iv_share_pct"]["2"], alt["sync_iv_share_pct"]["3+"]),
             ("16.5ms 一定・ばらつきなし", con["sync_iv_share_pct"]["1"], con["sync_iv_share_pct"]["2"], con["sync_iv_share_pct"]["3+"]),
             ("8ms と25ms の交互・ばらつき0.15＋重い処理", var["alt_8_25_sd015_heavy"]["sync_iv1_pct_mean"], var["alt_8_25_sd015_heavy"]["sync_iv2_pct_mean"],
              var["alt_8_25_sd015_heavy"]["sync_iv3p_pct_mean"]),
             ("16.5ms 一定・ばらつき0.15＋重い処理", var["const_16_5_sd015_heavy"]["sync_iv1_pct_mean"], var["const_16_5_sd015_heavy"]["sync_iv2_pct_mean"],
              var["const_16_5_sd015_heavy"]["sync_iv3p_pct_mean"]),
             ("8ms と20ms の交互・ばらつき0.15＋重い処理", var["alt_8_20_sd015_heavy"]["sync_iv1_pct_mean"], var["alt_8_20_sd015_heavy"]["sync_iv2_pct_mean"],
              var["alt_8_20_sd015_heavy"]["sync_iv3p_pct_mean"]),
             ("14ms 一定・ばらつき0.15＋重い処理", var["const_14_sd015_heavy"]["sync_iv1_pct_mean"], var["const_14_sd015_heavy"]["sync_iv2_pct_mean"],
              var["const_14_sd015_heavy"]["sync_iv3p_pct_mean"])]
    y = np.arange(len(cases))[::-1]
    left = np.zeros(len(cases))
    for j, (nm, col) in enumerate([("16.7ms（1回分）", BLUE), ("33.3ms（2回分）", ORANGE), ("50ms 以上（3回分以上）", INK)]):
        v = np.array([c[j + 1] for c in cases])
        ax.barh(y, v, left=left, color=col, label=nm, height=0.55)
        for yi, l0, vv in zip(y, left, v):
            if vv >= 6:
                ax.text(l0 + vv / 2, yi, f"{vv:.2f}%", ha="center", va="center", color="white", fontsize=8.5)
        left += v
    ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cases], fontsize=9)
    ax.set_xlim(0, 100); ax.set_xlabel("表示の間隔の割合（%）。合わせる設定、ばらつきありは1,000回の平均。ms は中央値")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5, frameon=False)
    ax.set_title("表示の間隔：交互はばらつきがなくても33.3ms が半分", pad=28)
    save(fig, "a1782_interval_share.png", SRC)

    out_time = round(time.time() - t0, 1)
    print("done", out_time)


if __name__ == "__main__":
    main()
