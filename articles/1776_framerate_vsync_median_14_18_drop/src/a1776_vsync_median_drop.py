"""1776 書き換えに合わせて出す設定では、描く時間の中央値を14〜18msと動かすと、
表示のコマ数は待たずに出す設定より何%落ちるのか？（画面のコマ数）

企画82の共通の場（場の種1773）の1,000回の乱数（z・u・s）を使い、60秒とも同じ中央値 m で描く。
この場面は場面の乱数を使わない（場面の種1776は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, dur_us, low1_fps, field_check, q_inv, FIELD_EXPECTED, REFRESH_60, T_US,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場、乱数 seed 1773）"
MS = [14.0 + 0.25 * i for i in range(17)]          # 14.00〜18.00ms（0.25ms刻み）
R = np.concatenate([[0], REFRESH_60])               # R[0]=0、R[k]＝k回目の書き換えの時刻（k＝1〜3,600）
KMAX = 3600


def load_field():
    Z, U, S = [], [], []
    for z, u, s in iter_field():
        Z.append(z); U.append(u); S.append(s)
    return np.array(Z), np.array(U), np.array(S)


def sim_sync(D):
    """書き換えに合わせる設定（1,000回を並べて1コマずつ進める）。
    D：描く時間（µs）の行列（回×描いた順）。描き終わり f 以後（以上）の最初の書き換えで出し、その時刻に次を描き始める。
    返り値：表示の間隔（µs、出なかった所は0）の行列と、表示までに要した書き換えの回数の行列"""
    n_run = D.shape[0]
    j = np.zeros(n_run, dtype=np.int64)              # いま描いているコマを描き始めた書き換えの番号（0は時刻0）
    alive = np.ones(n_run, dtype=bool)
    iv = np.zeros((n_run, KMAX), dtype=np.int64)
    nref = np.zeros((n_run, KMAX), dtype=np.int64)
    for i in range(KMAX):
        f = R[j] + D[:, i]
        k = np.searchsorted(R, f, side="left")       # f 以後（以上）の最初の書き換え
        ok = alive & (k <= KMAX)
        kk = np.where(ok, k, j)
        iv[:, i] = np.where(ok, R[np.minimum(kk, KMAX)] - R[j], 0)
        nref[:, i] = np.where(ok, kk - j, 0)
        j = kk
        alive = ok
        if not alive.any():
            break
    return iv, nref


def low1_from(times):
    return low1_fps(times)


def nowait_stats(D):
    """待たずに出す設定：描き終わりが60秒以下のコマ。平均のコマ数・下位1%・画面に出たコマ数（1秒あたり）"""
    fps, low, shown = [], [], []
    for d in D:
        end = np.cumsum(d)
        keep = end <= T_US
        assert not keep.all()
        e = end[keep]
        fps.append(len(e) / 60); low.append(low1_fps(d[keep]))
        idx = np.searchsorted(e, REFRESH_60, side="right") - 1   # 書き換えの時刻までに描き終わった（以下）いちばん新しいコマ
        shown.append(len(np.unique(idx[idx >= 0])) / 60)
    return np.array(fps), np.array(low), np.array(shown)


def sync_stats(D):
    iv, nref = sim_sync(D)
    fps, low, skip = [], [], []
    for r in range(D.shape[0]):
        x = iv[r][iv[r] > 0]
        fps.append(len(x) / 60); low.append(low1_fps(x))
        nr = nref[r][nref[r] > 0]
        skip.append(100 * np.mean(nr >= 2))
    return np.array(fps), np.array(low), np.array(skip), iv


def summarize(m, a_f, a_l, a_s, b_f, b_l, b_sh):
    drop = 100 * (1 - a_f / b_f)
    return {"median_ms": m, "nowait_fps_mean": float(b_f.mean()), "nowait_shown_fps_mean": float(b_sh.mean()),
            "sync_fps_mean": float(a_f.mean()),
            "drop_pct_avg_ratio": float(drop.mean()), "drop_pct_of_means": float(100 * (1 - a_f.mean() / b_f.mean())),
            "drop_pct_q10": float(q_inv(drop, 0.1)), "drop_pct_q50": float(q_inv(drop, 0.5)), "drop_pct_q90": float(q_inv(drop, 0.9)),
            "sync_fps_q10": float(q_inv(a_f, 0.1)), "sync_fps_q50": float(q_inv(a_f, 0.5)), "sync_fps_q90": float(q_inv(a_f, 0.9)),
            "drop_vs_shown_pct_avg_ratio": float((100 * (1 - a_f / b_sh)).mean()),
            "sync_low1_mean": float(a_l.mean()), "nowait_low1_mean": float(b_l.mean()),
            "sync_skip_share_pct": float(a_s.mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    Z, U, S = load_field()

    rows, run_rows, iv_keep = [], [], {}
    for m in MS:
        D = dur_us(m, Z, U, S)
        a_f, a_l, a_s, iv = sync_stats(D)
        b_f, b_l, b_sh = nowait_stats(D)
        rows.append(summarize(m, a_f, a_l, a_s, b_f, b_l, b_sh))
        if m in (14.0, 16.0, 18.0):
            iv_keep[m] = iv
        for r in range(len(a_f)):
            run_rows.append((m, r + 1, a_f[r], b_f[r], b_sh[r]))
        print(m, round(a_f.mean(), 3), round(b_f.mean(), 3), round(time.time() - t0, 1))
    for a, b in zip(rows[:-1], rows[1:]):
        b["drop_step_from_prev_pt"] = b["drop_pct_avg_ratio"] - a["drop_pct_avg_ratio"]
    rows[0]["drop_step_from_prev_pt"] = 0.0
    st = [x["drop_step_from_prev_pt"] for x in rows[1:]]
    out["by_median"] = rows
    out["drop_step_pt_min_max"] = [float(min(st)), float(max(st))]
    # 場面の目安（場の乱数の最初の100回）
    ck = {}
    for m in (15.0, 16.0):
        D = dur_us(m, Z[:100], U[:100], S[:100])
        ck[str(m)] = {"sync_fps_mean_100": float(sync_stats(D)[0].mean()), "nowait_fps_mean_100": float(nowait_stats(D)[0].mean())}
    out["guide_check_first100"] = ck

    # 表示の間隔の内わけ（書き換え何回分か）：14・16・18ms
    dist = {}
    for m, iv in iv_keep.items():
        x = iv[iv > 0]
        nref = np.rint(x / (1e6 / 60)).astype(int)
        vals, cnt = np.unique(np.minimum(nref, 5), return_counts=True)
        dist[str(m)] = {f"{int(v)}{'+' if v == 5 else ''}": float(100 * c / cnt.sum()) for v, c in zip(vals, cnt)}
    out["interval_refresh_share_pct"] = dist

    # 確かめ：ばらつき（対数の標準偏差）と重い処理の有無を変える
    variants = [("ばらつきなし・重い処理なし", 0.0, 0.0), ("ばらつき0.05（重い処理あり）", 0.05, 0.005), ("共通の場（ばらつき0.15、重い処理あり）", 0.15, 0.005),
                ("ばらつき0.30（重い処理あり）", 0.30, 0.005), ("ばらつき0.15・重い処理なし", 0.15, 0.0)]
    rob = []
    for name, sd, hp in variants:
        for m in MS:
            if sd == 0.15 and hp == 0.005:
                r0 = next(x for x in rows if x["median_ms"] == m)
                rob.append({"variant": name, "log_sd": sd, "heavy_p": hp, "median_ms": m, "sync_fps_mean": r0["sync_fps_mean"],
                            "nowait_fps_mean": r0["nowait_fps_mean"], "drop_pct_avg_ratio": r0["drop_pct_avg_ratio"]})
                continue
            D = dur_us(m, Z, U, S, log_sd=sd, heavy_p=hp)
            a_f = sync_stats(D)[0]; b_f = nowait_stats(D)[0]
            rob.append({"variant": name, "log_sd": sd, "heavy_p": hp, "median_ms": m, "sync_fps_mean": float(a_f.mean()),
                        "nowait_fps_mean": float(b_f.mean()), "drop_pct_avg_ratio": float((100 * (1 - a_f / b_f)).mean())})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob
    from common import round_half_up
    def var(name):
        return [x["drop_pct_avg_ratio"] for x in rob if x["variant"] == name]
    base = var("共通の場（ばらつき0.15、重い処理あり）")
    nohv = var("ばらつき0.15・重い処理なし")
    out["checks"] = {
        "drop_q90_minus_q10_max_pt": float(max(x["drop_pct_q90"] - x["drop_pct_q10"] for x in rows)),
        "avg_ratio_equals_of_means_2dp_all": all(round_half_up(x["drop_pct_avg_ratio"], 2) == round_half_up(x["drop_pct_of_means"], 2) for x in rows),
        "heavy_off_minus_base_pt_min_max_17": [float(min(b - a for a, b in zip(base, nohv))), float(max(b - a for a, b in zip(base, nohv)))],
        "sd030_drop_pct_min_max_17": [float(min(var("ばらつき0.30（重い処理あり）"))), float(max(var("ばらつき0.30（重い処理あり）")))],
        "drop_vs_shown_pct_min_max_17": [float(min(x["drop_vs_shown_pct_avg_ratio"] for x in rows)), float(max(x["drop_vs_shown_pct_avg_ratio"] for x in rows))],
    }

    # 書き出し
    keys = list(rows[0].keys())
    with open(RES / "by_median.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(RES / "robust_spread.csv", "w", encoding="utf-8") as f:
        f.write("variant,log_sd,heavy_p,median_ms,sync_fps_mean,nowait_fps_mean,drop_pct_avg_ratio\n")
        for x in rob:
            f.write(f"{x['variant']},{x['log_sd']},{x['heavy_p']},{x['median_ms']},{x['sync_fps_mean']:.6f},{x['nowait_fps_mean']:.6f},{x['drop_pct_avg_ratio']:.6f}\n")
    with open(DATA / "runs_by_median.csv", "w", encoding="utf-8") as f:
        f.write("median_ms,run,sync_fps,nowait_fps,nowait_shown_fps\n")
        for m, r, a, b, c in run_rows:
            f.write(f"{m},{r},{a:.6f},{b:.6f},{c:.6f}\n")
    with open(RES / "a1776_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：中央値ごとの平均のコマ数
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(MS, [x["nowait_fps_mean"] for x in rows], "o-", color=GRAY, label="待たずに出す：描いたコマ数")
    ax.plot(MS, [x["nowait_shown_fps_mean"] for x in rows], "s--", color=GREEN, ms=4, label="待たずに出す：画面に出たコマ数（参考）")
    ax.plot(MS, [x["sync_fps_mean"] for x in rows], "o-", color=BLUE, label="書き換えに合わせる：表示のコマ数")
    ax.axvline(1000 / 60, color=ORANGE, lw=1, ls=":")
    ax.text(1000 / 60 + 0.05, 5, "16.667ms", color=ORANGE, fontsize=9)
    ax.set_xlabel("描く時間の中央値（ms、60秒とも同じ）"); ax.set_ylabel("1秒あたりのコマ数（1,000回の平均）")
    ax.set_ylim(0, 80); ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("書き換えに合わせると、中央値が16.667msより下でも表示は減る")
    save(fig, "a1776_fps_by_median.png", SRC)

    # 図2：落ちた割合（10%点〜90%点）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    mean_d = [x["drop_pct_avg_ratio"] for x in rows]
    ax.fill_between(MS, [x["drop_pct_q10"] for x in rows], [x["drop_pct_q90"] for x in rows], color=BLUE, alpha=0.2, label="1,000回の10%点〜90%点")
    ax.plot(MS, mean_d, "o-", color=BLUE, label="1,000回の平均")
    ax.axvline(1000 / 60, color=ORANGE, lw=1, ls=":")
    ax.set_xlabel("描く時間の中央値（ms）"); ax.set_ylabel("待たずに出す設定より落ちた割合（%）")
    ax.set_ylim(0, 50); ax.legend(frameon=False, loc="upper left")
    ax.set_title("表示のコマ数の落ち方（1−合わせる÷待たずに出す）")
    save(fig, "a1776_drop_pct.png", SRC)

    # 図3：ばらつきを変えた確かめ
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    cols = {"ばらつきなし・重い処理なし": INK, "ばらつき0.05（重い処理あり）": GREEN, "共通の場（ばらつき0.15、重い処理あり）": BLUE, "ばらつき0.30（重い処理あり）": ORANGE, "ばらつき0.15・重い処理なし": GRAY}
    for name, _, _ in variants:
        xs = [x for x in rob if x["variant"] == name]
        ax.plot(MS, [x["sync_fps_mean"] for x in xs], "o-" if name != "ばらつき0.15・重い処理なし" else "x--", ms=4, color=cols[name], label=name)
    ax.axvline(1000 / 60, color=ORANGE, lw=1, ls=":")
    ax.set_xlabel("描く時間の中央値（ms）"); ax.set_ylabel("表示のコマ数（書き換えに合わせる、1,000回の平均）")
    ax.set_ylim(0, 65); ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("ばらつきがないと段になり、ばらつくほど段がならされる")
    save(fig, "a1776_robust_spread.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
