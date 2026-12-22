"""2290 求めた見直しのうち覆るのは何%で、それは審判の誤りの割合4%とどれだけ違うのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）に既定の見直しの決まり
（1試合1チーム2回まで、q≥0.5 なら求める、当たっても外れても回数は1減る、見直す人1人）を当て、
覆った割合（覆った数÷求めた数）、求めたうち本当に誤りだった割合、審判の誤りの割合（誤りの数÷場面の数）を比べる。
際どさ c を0.25刻みに分け、区切りごとの誤りの割合と、求めた場面の c の分かれ方を数える。
確かめ：q の線0.3〜0.8、場の種229001〜229005（各200シーズン）。
場面の乱数は使わない（場の乱数に決まりを当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, review, field_check, FIELD_EXPECTED, ERR_K, N_SCENES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2290
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。架空の球技のリーグ、共通の場の乱数 seed 2289、1,000シーズン＝90,000試合）"
CB = [0.0, 0.25, 0.5, 0.75, 1.0]
KEYS = ["games", "scenes", "err", "chal", "over", "chal_wrong", "fixed", "bad", "correct", "correct_q_hi", "wrong_q_hi"]


def new_acc():
    a = {k: 0 for k in KEYS}
    for k in ["scenes", "err", "chal", "over", "chal_wrong"]:
        a["bin_" + k] = np.zeros(4, np.int64)
    return a


def tally(F, R, thr, a):
    W, ch, ov = F["wrong"], R["chal"], R["over"]
    hi = F["q"] >= thr
    a["games"] += W.shape[0]; a["scenes"] += W.size
    a["err"] += int(W.sum()); a["chal"] += int(ch.sum()); a["over"] += int(ov.sum())
    a["chal_wrong"] += int((ch & W).sum()); a["fixed"] += int((ov & W).sum()); a["bad"] += int((ov & ~W).sum())
    a["correct"] += int((~W).sum()); a["correct_q_hi"] += int((~W & hi).sum()); a["wrong_q_hi"] += int((W & hi).sum())
    bi = np.minimum((F["c"] * 4).astype(int), 3)
    a["bin_scenes"] += np.bincount(bi.ravel(), minlength=4)
    for k, m in [("err", W), ("chal", ch), ("over", ov), ("chal_wrong", ch & W)]:
        a["bin_" + k] += np.bincount(bi[m], minlength=4)


def summary(a):
    return {"games": a["games"], "err_per_game": a["err"] / a["games"], "chal_per_game": a["chal"] / a["games"],
            "over_per_game": a["over"] / a["games"], "fixed_per_game": a["fixed"] / a["games"], "bad_per_game": a["bad"] / a["games"],
            "err_rate": a["err"] / a["scenes"], "over_rate": a["over"] / a["chal"], "chal_wrong_rate": a["chal_wrong"] / a["chal"],
            "over_correct_rate": a["fixed"] / a["over"],
            "correct_q_hi_rate": a["correct_q_hi"] / a["correct"], "wrong_q_hi_rate": a["wrong_q_hi"] / a["err"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    accs = {th: new_acc() for th in thrs}
    for F in iter_field():
        for th in thrs:
            tally(F, review(F, threshold=th), th, accs[th])
        print("chunk", int(F["season"][0]), round(time.time() - t0, 1))
    base_a = accs[0.5]
    base = summary(base_a)
    bins = []
    for i in range(4):
        lo, hi = CB[i], CB[i + 1]
        bins.append({"c_from": lo, "c_to": hi,
                     "scenes": int(base_a["bin_scenes"][i]), "err": int(base_a["bin_err"][i]),
                     "err_rate": float(base_a["bin_err"][i] / base_a["bin_scenes"][i]),
                     "formula_err_rate": ERR_K * (hi ** 4 - lo ** 4) / (4 * (hi - lo)),
                     "share_of_scenes": float(base_a["bin_scenes"][i] / base_a["scenes"]),
                     "share_of_err": float(base_a["bin_err"][i] / base_a["err"]),
                     "chal": int(base_a["bin_chal"][i]), "share_of_chal": float(base_a["bin_chal"][i] / base_a["chal"]),
                     "chal_wrong_rate": float(base_a["bin_chal_wrong"][i] / base_a["bin_chal"][i]),
                     "over_rate": float(base_a["bin_over"][i] / base_a["bin_chal"][i])})
    out["main"] = {"unit": "割合は数の合計÷数の合計。回数は1試合あたり（両チーム合わせて）",
                   "rule": "2回まで・q≥0.5・当たっても減る・見直す人1人",
                   "formula_err_rate": ERR_K / 4, **base,
                   "over_rate_over_err_rate": base["over_rate"] / base["err_rate"],
                   "by_c": bins}
    out["thresholds"] = [{"threshold": th, **summary(accs[th])} for th in thrs]
    print("main", round(time.time() - t0, 1))

    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        a = new_acc()
        for F in iter_field(seed=sd, seasons=200):
            tally(F, review(F), 0.5, a)
        seeds.append({"seed": sd, "seasons": 200, **summary(a)})
        print("seed", sd, round(time.time() - t0, 1))
    out["seeds"] = seeds
    # 参考：企画の詳しい決まり の見込みの幅（60.06〜60.43%）は 2289 と同じ種 228901〜228905 の値と合うので、その種でも数える
    seeds_ref = []
    for k in range(1, 6):
        sd = 2289 * 100 + k
        a = new_acc()
        for F in iter_field(seed=sd, seasons=200):
            tally(F, review(F), 0.5, a)
        seeds_ref.append({"seed": sd, "seasons": 200, **summary(a)})
        print("seed", sd, round(time.time() - t0, 1))
    out["seeds_2289_ref"] = seeds_ref
    out["seeds_2289_ref_over_rate_range"] = [min(s["over_rate"] for s in seeds_ref), max(s["over_rate"] for s in seeds_ref)]
    out["seeds_over_rate_range"] = [min(s["over_rate"] for s in seeds), max(s["over_rate"] for s in seeds)]
    out["seeds_err_rate_range"] = [min(s["err_rate"] for s in seeds), max(s["err_rate"] for s in seeds)]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        ks = list(rows[0].keys())
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_c.csv", bins)
    cols = ["over_rate", "chal_wrong_rate", "err_rate", "over_correct_rate", "chal_per_game", "fixed_per_game", "bad_per_game"]
    rob = [{"variant": f"threshold_{r['threshold']}", **{k: r[k] for k in cols}} for r in out["thresholds"]]
    rob += [{"variant": f"seed_{s['seed']}_200seasons", **{k: s[k] for k in cols}} for s in seeds + seeds_ref]
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "threshold_rates.csv", [{"threshold": r["threshold"], "over_rate": r["over_rate"],
                                         "chal_wrong_rate": r["chal_wrong_rate"], "chal_per_game": r["chal_per_game"]}
                                        for r in out["thresholds"]])

    # ---- 図1：3つの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    vals = [100 * base["err_rate"], 100 * base["chal_wrong_rate"], 100 * base["over_rate"]]
    labs = ["審判の誤りの割合\n（誤り÷120場面）", "求めたうち\n本当に誤りだった割合", "求めたうち\n覆った割合"]
    ax.bar([0, 1, 2], vals, color=[GRAY, LIGHT, BLUE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylim(0, 80); ax.set_ylabel("割合（%）")
    ax.set_title("覆った割合は、審判の誤りの割合とは別の数（2回まで・q≥0.5）")
    save(fig, f"a{NO}_three_rates.png", SRC)

    # ---- 図2：際どさごとの誤りの割合と、求めた場面の分かれ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(4); xl = ["0〜0.25", "0.25〜0.5", "0.5〜0.75", "0.75〜1"]
    ax = axes[0]
    v = [100 * b["err_rate"] for b in bins]
    ax.bar(x, v, color=GRAY, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.3, f"{vv:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=9); ax.set_xlabel("際どさ c")
    ax.set_ylim(0, 13.5); ax.set_ylabel("審判の誤りの割合（%）"); ax.set_title("際どい場面ほど誤りが多い", fontsize=12)
    ax = axes[1]
    w = 0.38
    v1 = [100 * b["share_of_scenes"] for b in bins]; v2 = [100 * b["share_of_chal"] for b in bins]
    ax.bar(x - w / 2, v1, width=w, color=LIGHT, label="すべての場面")
    ax.bar(x + w / 2, v2, width=w, color=BLUE, label="見直しを求めた場面")
    for i in range(4):
        ax.text(i - w / 2, v1[i] + 1, f"{v1[i]:.1f}%", ha="center", fontsize=8.5)
        ax.text(i + w / 2, v2[i] + 1, f"{v2[i]:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=9); ax.set_xlabel("際どさ c")
    ax.set_ylim(0, 75); ax.set_ylabel("場面の分かれ方（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("求めた場面は際どい所に集まる", fontsize=12)
    save(fig, f"a{NO}_by_closeness.png", SRC)

    # ---- 図3：q の線で覆る割合が動く ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    th = [r["threshold"] for r in out["thresholds"]]
    ov = [100 * r["over_rate"] for r in out["thresholds"]]
    cw = [100 * r["chal_wrong_rate"] for r in out["thresholds"]]
    ax.plot(th, cw, "s--", color=LIGHT, label="求めたうち本当に誤りだった割合")
    ax.plot(th, ov, "o-", color=BLUE, label="求めたうち覆った割合")
    for a_, b_ in zip(th, ov):
        ax.text(a_, b_ - 6, f"{b_:.2f}%", ha="center", fontsize=8.5)
    ax.axhline(100 * base["err_rate"], color=GRAY, ls=":", lw=1)
    ax.text(0.8, 100 * base["err_rate"] + 1.5, f"審判の誤りの割合 {100 * base['err_rate']:.2f}%（線によらない）",
            ha="right", fontsize=9, color=GRAY)
    ax.set_xticks(th); ax.set_xlabel("求める q の線（q がこの値以上なら求める）")
    ax.set_ylim(0, 100); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("求める線を上げるほど、覆る割合は上がる（審判の誤りは同じ）")
    save(fig, f"a{NO}_threshold.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
