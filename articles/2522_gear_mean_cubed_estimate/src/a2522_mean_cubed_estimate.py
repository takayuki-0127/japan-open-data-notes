"""2522 3段の組の比を、段ごとの比の普通の平均の3乗で見込むと、掛け算で出した本当の比より何%外れるのか？（歯車）

企画144の共通の場（場の種2517）。各段で速さが落ちる3段の組 581,400通り（どの回す側とどの回される側を組むかまで区別し、
段の順は区別しない）。見込み＝（3段の比の普通の平均）³、本当＝3段の比の積。外れ＝見込み÷本当−1。
掛け算の平均（3段の比の積の3乗根）の3乗は本当の比と一致する（式どおり）。
確かめ：1:3.7 の±1% に入る組だけ、段の比の開き（いちばん大きい段÷いちばん小さい段）ごと、
手持ちを作り直す5通り（make_field(seed=252201〜252205)）。場面の種2522は使わない（乱数は手持ちの作り方だけ）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, paired_trains, dev, reduce_frac, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2522）。企画144の共通の場（乱数 seed 2517）の決まり"
BINS = [(1.0, 1.5, "1.5倍未満"), (1.5, 2.0, "1.5〜2倍"), (2.0, 3.0, "2〜3倍"), (3.0, np.inf, "3倍以上")]


def summ(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def analyse(hand):
    P = paired_trains(hand, 3, reduce_only=True)
    rs, r = P["rs"], P["r"]
    est = rs.mean(axis=1) ** 3
    err = (est / r - 1) * 100
    geo = np.cbrt(r) ** 3
    spread = rs.max(axis=1) / rs.min(axis=1)
    return P, rs, r, est, err, geo, spread


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    P, rs, r, est, err, geo, spread = analyse(F["hand"])

    # 段の比が3段とも同じ組（約した分数で同じ）
    rn, rd = reduce_frac(P["b"], P["a"])
    same3 = (rn[:, 0] * rd[:, 1] == rn[:, 1] * rd[:, 0]) & (rn[:, 0] * rd[:, 2] == rn[:, 2] * rd[:, 0])
    i_max = int(np.argmax(err))
    within = dev(r) <= 0.01 + 1e-12
    out["main"] = {
        "n_trains": int(len(r)),
        "err_pct": summ(err),
        "n_err_negative": int((err < -1e-9).sum()),
        "n_same_three_stages": int(same3.sum()),
        "err_same_three_max_abs_pct": float(np.abs(err[same3]).max()),
        "min_err_nonsame_pct": float(err[~same3].min()),
        "geo_cubed_vs_true_max_abs_rel": float(np.abs(geo / r - 1).max()),
        "max_err_train": {"a": [int(x) for x in P["a"][i_max]], "b": [int(x) for x in P["b"][i_max]],
                          "rs": [float(x) for x in rs[i_max]], "r": float(r[i_max]), "est": float(est[i_max]),
                          "err_pct": float(err[i_max])},
        "within_1pct": {"err_pct": summ(err[within])},
        "mean_r": float(r.mean()), "mean_est": float(est.mean()),
    }
    # 段の比の開きごと
    rows = []
    for lo, hi, lab in BINS:
        m = (spread >= lo) & (spread < hi)
        s = summ(err[m])
        rows.append({"spread": lab, "lo": lo, "hi": hi if np.isfinite(hi) else "", "n": s["n"],
                     "share_pct": 100 * s["n"] / len(r), "err_mean_pct": s["mean"], "err_q50_pct": s["q50"],
                     "err_q90_pct": s["q90"], "err_max_pct": s["max"]})
    out["by_spread"] = rows
    with open(RES / "by_spread.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # 開きと外れの関係（全組の相関の目安）
    out["spread_summary"] = summ(spread)

    # 確かめ：手持ちを作り直す5通り
    rb = []
    for k in range(1, 6):
        seed = 2522 * 100 + k
        Fk = make_field(seed=seed)
        _, rs_k, r_k, est_k, err_k, geo_k, sp_k = analyse(Fk["hand"])
        wk = dev(r_k) <= 0.01 + 1e-12
        rb.append({"seed": seed, "hand": " ".join(str(int(x)) for x in Fk["hand"]), "n_trains": int(len(r_k)),
                   "err_mean_pct": float(err_k.mean()), "err_q50_pct": float(q_inv(err_k, 0.5)),
                   "err_q90_pct": float(q_inv(err_k, 0.9)), "err_max_pct": float(err_k.max()),
                   "n_within_1pct": int(wk.sum()), "err_mean_within_1pct": float(err_k[wk].mean()) if wk.any() else ""})
    out["robust_hands"] = rb
    with open(RES / "robust_hands.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rb[0].keys())); w.writeheader(); w.writerows(rb)

    # data：外れのヒストグラム（1%刻み）と、開き0.1倍刻みの平均
    edges = np.arange(0, np.ceil(err.max()) + 1, 1.0)
    cnt, _ = np.histogram(err, bins=edges)
    with open(DATA / "err_hist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["err_pct_from", "err_pct_to", "n_trains"])
        for a, b, c in zip(edges[:-1], edges[1:], cnt):
            w.writerow([int(a), int(b), int(c)])
    sb = np.arange(1.0, np.ceil(spread.max() * 10) / 10 + 0.1, 0.1)
    idx = np.clip(np.digitize(spread, sb) - 1, 0, len(sb) - 2)
    curve = []
    for k in range(len(sb) - 1):
        m = idx == k
        if m.any():
            curve.append([round_half_up(sb[k], 1), round_half_up(sb[k + 1], 1), int(m.sum()), float(err[m].mean())])
    with open(DATA / "err_by_spread_01.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["spread_from", "spread_to", "n_trains", "err_mean_pct"]); w.writerows(curve)

    # ---- 図1：外れのヒストグラム ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(edges[:-1], cnt, width=1.0, align="edge", color=BLUE)
    m = out["main"]["err_pct"]
    for v, lab, col in [(m["q50"], f"中央値 {m['q50']:.2f}%", INK), (m["mean"], f"平均 {m['mean']:.2f}%", ORANGE),
                        (m["q90"], f"90%点 {m['q90']:.2f}%", GRAY)]:
        ax.axvline(v, color=col, lw=1.4, ls="--")
        ax.text(v + 1, cnt.max() * (0.95 if col == INK else 0.8 if col == ORANGE else 0.65), lab, color=col, fontsize=9)
    ax.set_xlim(0, 140); ax.set_ylim(0, cnt.max() * 1.08)
    ax.set_xlabel("見込みの外れ（%）＝（段の比の普通の平均）³÷本当の比−1"); ax.set_ylabel("組の数（1%刻み）")
    ax.set_title("各段で速さが落ちる3段の 581,400 組：見込みはどの組でも本当より小さくならない")
    save(fig, "a2522_err_hist.png", SRC + "。本当の比＝3段の比の積", y=-0.04)

    # ---- 図2：段の比の開きと外れ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    cx = [(c[0] + c[1]) / 2 for c in curve]; cy = [c[3] for c in curve]
    ax.plot(cx, cy, color=BLUE, lw=1.8, label="開き0.1倍刻みの平均")
    for row, col in zip(rows, [GREEN, BLUE, ORANGE, INK]):
        hi = row["hi"] if row["hi"] != "" else min(spread.max(), 4.75)
        ax.hlines(row["err_mean_pct"], row["lo"], hi, color=col, lw=3, alpha=0.7,
                  label=f"開き{row['spread']}の平均：{row['err_mean_pct']:.2f}%（{row['n']:,}組）")
    ax.set_xlabel("段の比の開き（いちばん大きい段の比÷いちばん小さい段の比、倍）")
    ax.set_ylabel("見込みの外れの平均（%）"); ax.set_ylim(0, max(cy) * 1.1); ax.set_xlim(1, spread.max() + 0.1)
    ax.set_title("段の比がそろうほど外れは0に近く、開くほど大きい")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2522_err_by_spread.png", SRC + "。太い横線は4つの区分の平均", y=-0.04)

    # ---- 図3：手持ちを作り直す5通り ----
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    labs = ["共通の場"] + [f"作り直し{k}" for k in range(1, 6)]
    means = [m["mean"]] + [x["err_mean_pct"] for x in rb]
    meds = [m["q50"]] + [x["err_q50_pct"] for x in rb]
    x = np.arange(len(labs)); wdt = 0.38
    b1 = ax.bar(x - wdt / 2, means, wdt, color=[ORANGE] + [BLUE] * 5)
    b2 = ax.bar(x + wdt / 2, meds, wdt, color=LIGHT)
    from matplotlib.patches import Patch
    hd = [Patch(color=ORANGE, label="平均（共通の場）"), Patch(color=BLUE, label="平均（作り直し）"), Patch(color=LIGHT, label="中央値")]
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.3, f"{bb.get_height():.2f}", ha="center",
                    va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("見込みの外れ（%）"); ax.set_ylim(0, max(means) * 1.2)
    ax.set_title("手持ちを作り直しても、普通の平均の3乗は本当の比より大きく出る")
    ax.legend(handles=hd, frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2522_robust_hands.png", SRC + "。作り直しは乱数 seed 252201〜252205", y=-0.04)

    print(json.dumps(out["main"], ensure_ascii=False, indent=0))
    print(json.dumps(rows, ensure_ascii=False))
    print(json.dumps(rb, ensure_ascii=False))
    with open(RES / "a2522_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
