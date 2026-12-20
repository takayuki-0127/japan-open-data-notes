"""2315 雲が空の3割をおおうと、見える数はちょうど3割減るのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組＝10,000夜）の流れ星と雲の鍵をそのまま使い、全夜を見える限界6.5等にそろえ、
雲なし（0）と雲0.3（40区画のうち12区画、15分ごとに置き直す）を比べる。群れの星だけを数える。
数える量：空全体の見える数の減り、1人の記録（0番目の人）の減り、観察会の記録（10人の誰か1人でも）の減り、
1時間ごとの観察会の記録の減りの散らばり（雲なしで20個以上の時間）。
雲の置き方の重み：低い帯から 3・2・1・1（共通の場、主）、一様 1・1・1・1、高い空に多い 1・1・2・3（確かめ）。
見つけたかどうかは、共通の場の seen_matrix と同じ判定を、雲によらない部分を1夜1回だけ計算して当てる（1組目で同じ数になることを確かめる）。
共通の場の確かめの値も流して照らし合わせる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, seen_matrix, detect_prob, cloud_cells, field_check, q_inv, FIELD_EXPECTED, CLOUD_BAND_W,
                    N_OBS, N_BAND, N_SECTOR, N_CELL, BLOCK_MIN, ALT_MIN_DEG, OBS_ALT_DEG, LM_REF, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

CLOUD = 0.3
WEIGHTS = {"low_3211": CLOUD_BAND_W, "uniform_1111": (1.0, 1.0, 1.0, 1.0), "high_1123": (1.0, 1.0, 2.0, 3.0)}
WNAME = {"low_3211": "低い空に多い（3・2・1・1、共通の場）", "uniform_1111": "一様（1・1・1・1）", "high_1123": "高い空に多い（1・1・2・3）"}
VARS = ["clear"] + list(WEIGHTS)
SRC = "出典：作成者が置いた架空のデータ（記事2315、場の乱数 seed 2313）"


def L(x, nd):
    """図の数字：四捨五入（round half up）で丸めて書く"""
    return f"{round_half_up(x, nd):.{nd}f}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def band_share_formula(n=2000):
    """式（数値積分）：雲なしで、1人（方位0度・高さ50度）と10人の誰か1人でもが見つける星の、空の帯ごとの割合"""
    s_lo = np.sin(np.radians(ALT_MIN_DEG))
    u = (np.arange(n) + 0.5) / n
    S, AZ = np.meshgrid(s_lo + (1 - s_lo) * u, 360.0 * u, indexing="ij")
    A = np.degrees(np.arcsin(S))
    band = np.minimum((u * N_BAND).astype(int), N_BAND - 1)
    p1 = detect_prob(A, AZ, 0.0, OBS_ALT_DEG)
    miss = np.ones_like(S)
    for j in range(N_OBS):
        miss *= 1 - detect_prob(A, AZ, 36.0 * j, OBS_ALT_DEG)
    pu = 1 - miss
    one = np.array([p1[band == b].mean() for b in range(N_BAND)])
    uni = np.array([pu[band == b].mean() for b in range(N_BAND)])
    return one / one.sum(), uni / uni.sum()


def main():
    t0 = time.time()
    raw = {}
    got = field_check(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    nights_tot = []   # [組, 夜, 置き方, (空全体, 1人, 観察会)]
    hours = []        # [組, 夜, 置き方, (1人, 観察会), 8時間]
    band_cloud = {k: np.zeros(N_BAND) for k in WEIGHTS}
    band_seen_clear = np.zeros((2, N_BAND))   # 雲なしで見つけた群れの星の帯ごとの数（1人、観察会）
    n_blocks = 0
    for r, nights in enumerate(iter_field()):
        nr, hr = [], []
        for k, nt in enumerate(nights):
            sh = nt["shower"]
            det = np.empty((len(sh), N_OBS), bool)
            for j in range(N_OBS):
                det[:, j] = nt["u_obs"][:, j] < detect_prob(nt["alt"], nt["az"], 36.0 * j, OBS_ALT_DEG)
            bright = nt["mag"] <= LM_REF
            blk = (nt["minute"] // BLOCK_MIN).astype(int)
            hr_idx = (nt["minute"] // 60).astype(int)
            band = nt["cell"] // N_SECTOR
            nv, hv = [], []
            for v in VARS:
                if v == "clear":
                    covered = np.zeros(len(sh), bool)
                else:
                    cl = cloud_cells(nt["cloud_key"], CLOUD, WEIGHTS[v])
                    covered = cl[blk, nt["cell"]]
                    band_cloud[v] += cl.reshape(-1, N_BAND, N_SECTOR).sum(axis=(0, 2))
                visible = bright & ~covered
                seen = det & visible[:, None]
                one = seen[:, 0] & sh
                uni = seen.any(1) & sh
                nv.append([int((visible & sh).sum()), int(one.sum()), int(uni.sum())])
                hv.append([np.bincount(hr_idx[one], minlength=8)[:8], np.bincount(hr_idx[uni], minlength=8)[:8]])
                if v == "clear":
                    band_seen_clear[0] += np.bincount(band[one], minlength=N_BAND)
                    band_seen_clear[1] += np.bincount(band[uni], minlength=N_BAND)
                if r == 0 and v in ("clear", "low_3211"):
                    vv, ss = seen_matrix(nt, LM_REF, 0.0 if v == "clear" else CLOUD, band_w=WEIGHTS.get(v, CLOUD_BAND_W))
                    assert np.array_equal(vv, visible) and np.array_equal(ss, seen)
            n_blocks += nt["cloud_key"].shape[0]
            nr.append(nv); hr.append(hv)
        nights_tot.append(nr); hours.append(hr)
    print("field", round(time.time() - t0, 1))
    T = np.array(nights_tot)          # (1000, 10, 4, 3)
    H = np.array(hours)               # (1000, 10, 4, 2, 8)
    tot = T.sum(axis=(0, 1))          # (4, 3)

    loss = {}
    for i, v in enumerate(VARS[1:], start=1):
        loss[v] = {"sky_loss_pct": float(100 * (1 - tot[i, 0] / tot[0, 0])),
                   "one_loss_pct": float(100 * (1 - tot[i, 1] / tot[0, 1])),
                   "union_loss_pct": float(100 * (1 - tot[i, 2] / tot[0, 2]))}
    # 帯ごとの雲のかかった割合（15分の区切り×10,000夜で数えた）と、雲なしで見つけた星の帯ごとの割合
    share_one_f, share_uni_f = band_share_formula()
    share_sim = band_seen_clear / band_seen_clear.sum(1, keepdims=True)
    bands = []
    for b in range(N_BAND):
        row = {"band": b, "one_share_sim": float(share_sim[0, b]), "one_share_formula": float(share_one_f[b]),
               "union_share_sim": float(share_sim[1, b]), "union_share_formula": float(share_uni_f[b])}
        for v in WEIGHTS:
            row[f"cloud_rate_{v}"] = float(band_cloud[v][b] / (n_blocks * N_SECTOR))
        bands.append(row)
    for v in WEIGHTS:
        rate = np.array([bands[b][f"cloud_rate_{v}"] for b in range(N_BAND)])
        loss[v]["one_loss_band_formula_pct"] = float(100 * (share_one_f * rate).sum())
        loss[v]["union_loss_band_formula_pct"] = float(100 * (share_uni_f * rate).sum())
        loss[v]["weight"] = list(WEIGHTS[v])

    # 1時間ごとの減り（雲なしで20個以上の時間）
    def hour_loss(col, vi):
        h0 = H[:, :, 0, col, :].ravel(); h3 = H[:, :, vi, col, :].ravel()
        ok = h0 >= 20
        return 100 * (1 - h3[ok] / h0[ok]), h0[ok]
    hl_uni, h0_uni = hour_loss(1, 1)
    hl_one, _ = hour_loss(0, 1)
    hour_of = np.tile(np.arange(8), T.shape[0] * T.shape[1])[(H[:, :, 0, 1, :].ravel() >= 20)]
    by_hour = []
    for i in range(8):
        m = hour_of == i
        if m.sum() > 0:
            by_hour.append({"hour_index": i, "label": f"{(20 + i) % 24}時台", "n_hours": int(m.sum()),
                            "loss_mean_pct": float(hl_uni[m].mean()), "loss_q10_pct": float(q_inv(hl_uni[m], 0.1)),
                            "loss_q90_pct": float(q_inv(hl_uni[m], 0.9))})
    night_loss_uni = 100 * (1 - T[:, :, 1, 2].ravel() / T[:, :, 0, 2].ravel())
    night_loss_one = 100 * (1 - T[:, :, 1, 1].ravel() / T[:, :, 0, 1].ravel())
    out["main"] = {
        "runs": int(T.shape[0]), "nights": int(T.shape[0] * T.shape[1]), "lm": LM_REF, "cloud": CLOUD,
        "cloud_cells": int(np.floor(CLOUD * N_CELL + 0.5)), "formula_sky_loss_pct": 100 * CLOUD,
        "sky_mean_night_clear": float(tot[0, 0] / T.shape[0] / T.shape[1]),
        "one_mean_night_clear": float(tot[0, 1] / T.shape[0] / T.shape[1]),
        "union_mean_night_clear": float(tot[0, 2] / T.shape[0] / T.shape[1]),
        "sky_mean_night_cloud": float(tot[1, 0] / T.shape[0] / T.shape[1]),
        "one_mean_night_cloud": float(tot[1, 1] / T.shape[0] / T.shape[1]),
        "union_mean_night_cloud": float(tot[1, 2] / T.shape[0] / T.shape[1]),
        **{k: loss["low_3211"][k] for k in ("sky_loss_pct", "one_loss_pct", "union_loss_pct",
                                              "one_loss_band_formula_pct", "union_loss_band_formula_pct")},
        "hour_union_ge20": {"n_hours": int(len(hl_uni)), "loss_pct": summ(hl_uni), "clear_count": summ(h0_uni)},
        "hour_one_ge20": {"n_hours": int(len(hl_one)), "loss_pct": summ(hl_one)},
        "night_union_loss_pct": summ(night_loss_uni), "night_one_loss_pct": summ(night_loss_one),
        "share_hours_union_loss_within_25_35_pct": float(100 * np.mean((hl_uni >= 25) & (hl_uni <= 35))),
    }
    out["by_weight"] = loss
    out["by_band"] = bands
    out["hour_union_by_hour"] = by_hour

    with open(RES / "a2315_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_weight.csv", [{"variant": v, **{k: x for k, x in loss[v].items() if k != "weight"}} for v in WEIGHTS])
    wcsv(RES / "by_band.csv", bands)
    wcsv(RES / "hour_union_by_hour.csv", by_hour)
    with open(DATA / "hours_union_ge20.csv", "w", encoding="utf-8") as f:
        f.write("hour_index,clear_count,loss_pct\n")
        for i, c, l in zip(hour_of, h0_uni, hl_uni):
            f.write(f"{i},{c},{l:.6f}\n")

    # ---- 図1：減りの割合（3通りの雲の置き方） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(3); w = 0.26
    keys = [("sky_loss_pct", "空全体の見える数", BLUE), ("one_loss_pct", "1人の記録", ORANGE), ("union_loss_pct", "観察会の記録（10人）", GREEN)]
    for i, (kk, lab, c) in enumerate(keys):
        vals = [loss[v][kk] for v in WEIGHTS]
        ax.bar(x + (i - 1) * w, vals, w, color=c, label=lab)
        for xi, vv in zip(x, vals):
            ax.text(xi + (i - 1) * w, vv + 0.6, f"{L(vv, 2)}", ha="center", fontsize=7.5)
    ax.axhline(30, color=INK, lw=1, ls="--"); ax.text(0.5, 28.2, "雲の面積\n30%", fontsize=8.5, ha="center", va="top")
    ax.set_xticks(x); ax.set_xticklabels([WNAME[v].replace("（", "\n（") for v in WEIGHTS], fontsize=8.5)
    ax.set_ylabel("雲なしからの減り（%）"); ax.set_ylim(0, 44)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    ax.set_title("空全体はちょうど3割減る。1人の記録は雲の置き方で変わる")
    save(fig, "a2315_loss_by_weight.png", SRC + "。全夜6.5等、雲0.3（12区画）、1,000組×10夜の合計どうし")

    # ---- 図2：1時間ごとの減りの散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, 75.001, 2.5)
    ax.hist(hl_uni, bins=bins, color=GREEN, alpha=0.85)
    top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top); ax.set_xlim(0, 75)
    ax.axvline(30, color=INK, lw=1.2, ls="--"); ax.text(30.8, top * 0.95, "雲の面積 30%", fontsize=9, va="top")
    ax.set_xlabel("1時間の観察会の記録の、雲なしからの減り（%）"); ax.set_ylabel("時間の数")
    ax.set_title(f"1時間ずつ見ると、減りは3割の前後に広く散らばる（{len(hl_uni):,}時間）")
    save(fig, "a2315_hour_loss_hist.png", SRC + "。雲の重みは3・2・1・1、雲なしで20個以上の時間")

    # ---- 図3：帯ごとの雲の割合と、1人が見つける星の帯ごとの割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    xb = np.arange(N_BAND); bl = ["帯0\n（低い）", "帯1", "帯2", "帯3\n（高い）"]
    for i, (v, c) in enumerate(zip(WEIGHTS, [BLUE, GRAY, ORANGE])):
        axes[0].bar(xb + (i - 1) * 0.26, [bands[b][f"cloud_rate_{v}"] * 100 for b in range(N_BAND)], 0.26, color=c,
                    label=WNAME[v])
    axes[0].axhline(30, color=INK, lw=1, ls="--")
    axes[0].set_xticks(xb); axes[0].set_xticklabels(bl, fontsize=9); axes[0].set_ylim(0, 62)
    axes[0].set_ylabel("雲のかかった区画の割合（%）"); axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].set_title("帯ごとの雲のかかり方", fontsize=11.5)
    vals = [bands[b]["one_share_sim"] * 100 for b in range(N_BAND)]
    axes[1].bar(xb, vals, 0.55, color=ORANGE)
    for xi, vv in zip(xb, vals):
        axes[1].text(xi, vv + 0.6, f"{L(vv, 1)}%", ha="center", fontsize=9)
    axes[1].axhline(25, color=INK, lw=1, ls="--"); axes[1].text(3.4, 25.6, "面積の割合 25%", fontsize=8, ha="right")
    axes[1].set_xticks(xb); axes[1].set_xticklabels(bl, fontsize=9); axes[1].set_ylim(0, 48)
    axes[1].set_ylabel("雲なしで1人が数えた星の割合（%）")
    axes[1].set_title("1人（高さ50度を向く）が数える星の帯", fontsize=11.5)
    save(fig, "a2315_band_cloud_vs_observer.png", SRC + "。空の帯は面積の等しい4つ（高さ10度より上）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
