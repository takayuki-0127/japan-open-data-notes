"""2322 15分ごとに数えた数を4倍して1時間の数にすると、どれだけ振れるのか？（流れ星の数）

共通の場（場の種2313）の1,000組をそのまま使う（場面の種2322は使わない）。夜ごとの LM・雲そのまま。
観察会の記録（10人の誰か1人でも見た群れの星）で、1時台（1:00〜2:00）の1時間の数と、その最初の15分の数×4 を、
夜ごとに1,000組で比べる。物差しはその夜の1時間の数の1,000組の平均。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, field_check, q_inv, FIELD_EXPECTED, PEAK_PER_NIGHT, LM_PER_NIGHT,
                    CLOUD_PER_NIGHT, NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT,
                    expected_per_hour, hours_from_midnight, MINUTES, N_BLOCK, BLOCK_MIN)

NO = 2322
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。流れ星の数・見える条件は架空の値"
P, L, C = PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT
RUNS = 1000
HOUR = 5            # 時間の番号5＝1時台（1:00〜2:00）


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def compare(Q, hour, quarter):
    """Q：組×15分の数（32）。hour の1時間の数と、その quarter 番目（0〜3）の15分×4 を比べる"""
    h = Q[:, 4 * hour:4 * hour + 4].sum(1).astype(float)
    x = 4.0 * Q[:, 4 * hour + quarter].astype(float)
    mu = h.mean()
    return {
        "hour_mean": float(mu), "x4_mean": float(x.mean()), "x4_mean_over_hour_mean": float(x.mean() / mu),
        "hour_sd_rel": float(h.std() / mu), "x4_sd_rel": float(x.std() / mu), "sd_ratio_x4_over_hour": float(x.std() / h.std()),
        "x4_cv": float(x.std() / x.mean()) if x.mean() > 0 else None,
        "poisson_hour_sd_rel": float(1 / np.sqrt(mu)),
        "hour_sd_over_poisson": float(h.std() / np.sqrt(mu)),
        "x4_sd_over_poisson": float(x.std() / (2 * np.sqrt(mu))),
        "hour_rel": summ(h / mu), "x4_rel": summ(x / mu),
        "x4_minus_hour_rel": summ((x - h) / mu),
        "x4_zero_share_pct": float(100 * np.mean(x == 0)),
        "share_x4_within_10pct_pct": float(100 * np.mean(np.abs(x / mu - 1) <= 0.1)),
        "share_hour_within_10pct_pct": float(100 * np.mean(np.abs(h / mu - 1) <= 0.1)),
    }


def formula_quarter_share(hour, quarter, peak=60, lm=6.5):
    """式：空全体・雲なしの見込みで、15分×4 の平均÷1時間の平均（山の高さ・LM は消える）"""
    tm = hours_from_midnight(np.arange(MINUTES) + 0.5)
    e = expected_per_hour(tm, peak, lm) / 60
    a = 60 * hour + 15 * quarter
    return float(4 * e[a:a + 15].sum() / e[60 * hour:60 * hour + 60].sum())


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    QU = np.zeros((RUNS, NIGHTS, N_BLOCK), np.int32)   # 観察会の記録
    Q1 = np.zeros((RUNS, NIGHTS, N_BLOCK), np.int32)   # 1人の記録
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            v, sn = seen_matrix(nt, L[k], C[k])
            sh = nt["shower"]
            blk = (nt["minute"] // BLOCK_MIN).astype(int)
            QU[r, k] = np.bincount(blk[sn.any(1) & sh], minlength=N_BLOCK)
            Q1[r, k] = np.bincount(blk[sn[:, 0] & sh], minlength=N_BLOCK)
    print("pass", round(time.time() - t0, 1))

    nightly = []
    for k in range(NIGHTS):
        c = compare(QU[:, k], HOUR, 0)
        nightly.append({"night": k + 1, "peak": P[k], "lm": L[k], "cloud": C[k], **c})
    m = nightly[0]
    out["main"] = {"hour": "1時台（1:00〜2:00）", "quarter": "最初の15分（1:00〜1:15）", "count": "観察会の記録",
                   "night1": m, "nightly": nightly,
                   "formula_x4_mean_over_hour_mean": formula_quarter_share(HOUR, 0),
                   "formula_sd_ratio_random_only": 2.0}
    # 確かめ（夜1）
    rob = []
    for qd in range(4):
        c = compare(QU[:, 0], HOUR, qd)
        rob.append({"variant": f"1時台の{qd + 1}番目の15分", "hour_mean": c["hour_mean"], "x4_mean": c["x4_mean"],
                    "x4_mean_over_hour_mean": c["x4_mean_over_hour_mean"], "formula_x4_mean_over_hour_mean": formula_quarter_share(HOUR, qd),
                    "hour_sd_rel": c["hour_sd_rel"], "x4_sd_rel": c["x4_sd_rel"], "sd_ratio_x4_over_hour": c["sd_ratio_x4_over_hour"],
                    "x4_rel_q10": c["x4_rel"]["q10"], "x4_rel_q90": c["x4_rel"]["q90"], "x4_zero_share_pct": c["x4_zero_share_pct"]})
    for name, Q, hr in (("20時台の最初の15分", QU[:, 0], 0), ("1人の記録・1時台の最初の15分", Q1[:, 0], HOUR)):
        c = compare(Q, hr, 0)
        rob.append({"variant": name, "hour_mean": c["hour_mean"], "x4_mean": c["x4_mean"],
                    "x4_mean_over_hour_mean": c["x4_mean_over_hour_mean"], "formula_x4_mean_over_hour_mean": formula_quarter_share(hr, 0),
                    "hour_sd_rel": c["hour_sd_rel"], "x4_sd_rel": c["x4_sd_rel"], "sd_ratio_x4_over_hour": c["sd_ratio_x4_over_hour"],
                    "x4_rel_q10": c["x4_rel"]["q10"], "x4_rel_q90": c["x4_rel"]["q90"], "x4_zero_share_pct": c["x4_zero_share_pct"]})
    out["robust_night1"] = rob
    print("calc", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows, keys):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    nk = ["night", "peak", "lm", "cloud", "hour_mean", "x4_mean", "x4_mean_over_hour_mean", "hour_sd_rel", "x4_sd_rel",
          "sd_ratio_x4_over_hour", "poisson_hour_sd_rel", "hour_sd_over_poisson", "x4_sd_over_poisson", "x4_zero_share_pct",
          "share_hour_within_10pct_pct", "share_x4_within_10pct_pct"]
    wcsv(RES / "nightly.csv", nightly, nk)
    wcsv(RES / "robust_night1.csv", rob, list(rob[0].keys()))
    with open(DATA / "counts_1am.csv", "w", encoding="utf-8") as f:
        f.write("run,night,hour_1am,q1,q2,q3,q4,one_hour_1am,one_q1\n")
        for r in range(RUNS):
            for k in range(NIGHTS):
                q = QU[r, k, 20:24]; o = Q1[r, k, 20:24]
                f.write(f"{r + 1},{k + 1},{q.sum()},{q[0]},{q[1]},{q[2]},{q[3]},{o.sum()},{o[0]}\n")

    # 図1：夜1の分布
    h = QU[:, 0, 20:24].sum(1); x = 4 * QU[:, 0, 20]; mu = h.mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = (np.arange(-2, max(h.max(), x.max()) + 6, 4)) / mu    # 4個ずつの幅（15分×4 は4の倍数なので、その値を中ほどに置く）
    ax.hist(h / mu, bins=bins, color=BLUE, alpha=0.75, label=f"1時間の数（相対の標準偏差 {m['hour_sd_rel']:.3f}）")
    ax.hist(x / mu, bins=bins, color=ORANGE, alpha=0.6, label=f"最初の15分×4（{m['x4_sd_rel']:.3f}）")
    ax.axvline(1.0, color=INK, lw=1, ls="--")
    ax.set_xlabel(f"その夜の1時間の数の平均（{mu:.3f}個）に対する倍率", fontsize=10)
    ax.set_ylabel("組の数（1,000組、4個ずつの幅）", fontsize=10)
    ax.set_title("夜1（山60・6.5等・雲なし）の1時台", fontsize=12)
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_night1_hist.png", SRC + "。観察会の記録（10人の誰か1人でも）、場の種2313の1,000組")

    # 図2：夜ごとの相対の標準偏差
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    xx = np.arange(NIGHTS); w = 0.36
    hs = [n["hour_sd_rel"] for n in nightly]; xs = [n["x4_sd_rel"] for n in nightly]
    ax.bar(xx - w / 2, hs, w, color=BLUE, label="1時間の数")
    ax.bar(xx + w / 2, xs, w, color=ORANGE, label="最初の15分×4")
    ax.scatter(xx - w / 2, [n["poisson_hour_sd_rel"] for n in nightly], marker="_", s=180, color=INK, zorder=3,
               label="でたらめな振れだけの式（1時間：1÷√平均、×4：その2倍）")
    ax.scatter(xx + w / 2, [2 * n["poisson_hour_sd_rel"] for n in nightly], marker="_", s=180, color=INK, zorder=3)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"夜{n['night']}\n平均{n['hour_mean']:.1f}\n雲{n['cloud']:.1f}" for n in nightly], fontsize=8)
    ax.set_ylabel("標準偏差÷その夜の1時間の数の平均", fontsize=9.5)
    ax.set_ylim(0, max(xs) * 1.3)
    ax.set_title("夜ごとの振れ（1時台、観察会の記録）", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    save(fig, f"a{NO}_by_night.png", SRC + "。平均はその夜の1時台の数の1,000組の平均、雲は空の割合", y=-0.06)

    # 図3：確かめ（夜1）
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    labs = [r["variant"] for r in rob]
    vals = [r["sd_ratio_x4_over_hour"] for r in rob]
    y = np.arange(len(rob))[::-1]
    ax.barh(y, vals, color=[ORANGE] * 4 + [GREEN, GRAY], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(min(v, 1.95) - 0.04, yi, f"{v:.3f}倍", va="center", ha="right", fontsize=9, color="white")
    ax.axvline(2.0, color=INK, ls="--", lw=1)
    ax.text(2.0, len(rob) - 0.45, "でたらめな振れだけの式：2倍", fontsize=8.5, ha="center")
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5)
    ax.set_xlim(0, 2.8); ax.set_xlabel("15分×4 の標準偏差÷1時間の数の標準偏差", fontsize=9.5)
    ax.set_title("夜1：使う15分・時間帯・数え方を変える", fontsize=12, pad=18)
    save(fig, f"a{NO}_robust.png", SRC + "。20時台・1人の記録は、その時間の1時間の数と比べた")
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
