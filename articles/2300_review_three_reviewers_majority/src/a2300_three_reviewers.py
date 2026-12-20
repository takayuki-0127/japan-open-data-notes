"""2300 別の3人が映像を見て多い方に決めると、1人で見るより覆った判定の正しさはどれだけ上がるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン）で、既定の見直しの決まり（1試合1チーム2回まで・q≥0.5・
当たっても回数は減る）の見直す人を、1人（k=0、既定）と3人（n_rev=3、「誤り」と読んだ人が2人以上なら覆す）で比べる。
3人はそれぞれ u_rev[k]＜0.3×c×(1−v) で読み違える（同じ場面では同じ割合で外す）。
覆った判定の正しさ＝覆った判定のうち本当に誤りだった割合（合計÷合計）。
式：場面ごとの読み違い p＝0.3c(1−v) なら、3人の多い方が外す割合は 3p²−2p³。求めた場面で平均して比べる。
求めるかどうかは見直しの結果で変わらない（当たっても外れても回数は1減る）ので、1人と3人で求めた場面は同じ。
確かめ：0.3 を0.2・0.5 にする（common.REV_K）、際どい場面（c≥0.75）だけ、場の種 230001〜230005（200シーズン）。
この場面は場面の乱数を使わない（場面の種2300は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2300
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（乱数 seed 2289、1,000シーズン）"
C_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0001]


def run(seed=common.FIELD_SEED, seasons=common.SEASONS):
    nb = len(C_EDGES) - 1
    acc = dict(games=0, chal=0, chal_close=0, same_chal=True, sum_p=0.0, sum_maj_formula=0.0)
    for nm in ("one", "three"):
        for k in ("over", "fixed", "bad", "verdict_err", "over_close", "fixed_close", "bad_close", "chal_wrong_close_left"):
            acc[f"{nm}_{k}"] = 0
    byc = {k: np.zeros(nb) for k in ("chal", "err_one", "err_three", "sum_p", "sum_f", "over_one", "fixed_one",
                                     "over_three", "fixed_three")}
    for F in iter_field(seed=seed, seasons=seasons):
        R1 = review(F, n_rev=1); R3 = review(F, n_rev=3)
        acc["same_chal"] &= bool(np.array_equal(R1["chal"], R3["chal"]))
        ch = R1["chal"]; W = F["wrong"]; close = F["c"] >= 0.75
        p = common.REV_K * F["c"] * (1.0 - F["v"])
        err1 = F["rev_err"][..., 0]
        err3 = F["rev_err"][..., :3].sum(axis=2) >= 2
        acc["games"] += ch.shape[0]; acc["chal"] += int(ch.sum()); acc["chal_close"] += int((ch & close).sum())
        acc["sum_p"] += float(p[ch].sum()); acc["sum_maj_formula"] += float((3 * p[ch] ** 2 - 2 * p[ch] ** 3).sum())
        for nm, R, e in (("one", R1, err1), ("three", R3, err3)):
            ov = R["over"]
            acc[f"{nm}_over"] += int(ov.sum()); acc[f"{nm}_fixed"] += int((ov & W).sum()); acc[f"{nm}_bad"] += int((ov & ~W).sum())
            acc[f"{nm}_verdict_err"] += int((ch & e).sum())
            acc[f"{nm}_over_close"] += int((ov & close).sum()); acc[f"{nm}_fixed_close"] += int((ov & W & close).sum())
            acc[f"{nm}_bad_close"] += int((ov & ~W & close).sum())
            acc[f"{nm}_chal_wrong_close_left"] += int((ch & W & close & ~ov).sum())
        cb = np.digitize(F["c"], C_EDGES) - 1
        for b in range(nb):
            m = ch & (cb == b)
            byc["chal"][b] += m.sum(); byc["err_one"][b] += (m & err1).sum(); byc["err_three"][b] += (m & err3).sum()
            byc["sum_p"][b] += p[m].sum(); byc["sum_f"][b] += (3 * p[m] ** 2 - 2 * p[m] ** 3).sum()
            byc["over_one"][b] += (m & R1["over"]).sum(); byc["fixed_one"][b] += (m & R1["over"] & W).sum()
            byc["over_three"][b] += (m & R3["over"]).sum(); byc["fixed_three"][b] += (m & R3["over"] & W).sum()
    n = acc["games"]
    pbar = acc["sum_p"] / acc["chal"]
    out = {"games": n, "rev_k": common.REV_K, "same_challenges_one_three": acc["same_chal"],
           "mean_chal": acc["chal"] / n,
           "formula_one_err_rate": pbar, "formula_three_err_rate": acc["sum_maj_formula"] / acc["chal"],
           "formula_three_if_same_p_for_all": 3 * pbar ** 2 - 2 * pbar ** 3}
    for nm in ("one", "three"):
        out[nm] = {"over_per_game": acc[f"{nm}_over"] / n, "fixed_per_game": acc[f"{nm}_fixed"] / n,
                   "bad_per_game": acc[f"{nm}_bad"] / n,
                   "over_accuracy": acc[f"{nm}_fixed"] / acc[f"{nm}_over"],
                   "verdict_err_rate_in_chal": acc[f"{nm}_verdict_err"] / acc["chal"],
                   "close_over_accuracy": acc[f"{nm}_fixed_close"] / acc[f"{nm}_over_close"],
                   "close_fixed_per_game": acc[f"{nm}_fixed_close"] / n,
                   "close_bad_per_game": acc[f"{nm}_bad_close"] / n,
                   "close_chal_wrong_left_per_game": acc[f"{nm}_chal_wrong_close_left"] / n}
    out["close_chal_share"] = acc["chal_close"] / acc["chal"]
    out["by_c"] = [{"c_from": C_EDGES[b], "c_to": min(C_EDGES[b + 1], 1.0), "chal": int(byc["chal"][b]),
                    "chal_share": float(byc["chal"][b] / acc["chal"]),
                    "err_one": float(byc["err_one"][b] / byc["chal"][b]), "err_three": float(byc["err_three"][b] / byc["chal"][b]),
                    "formula_one": float(byc["sum_p"][b] / byc["chal"][b]), "formula_three": float(byc["sum_f"][b] / byc["chal"][b]),
                    "over_acc_one": float(byc["fixed_one"][b] / byc["over_one"][b]),
                    "over_acc_three": float(byc["fixed_three"][b] / byc["over_three"][b])} for b in range(len(C_EDGES) - 1)]
    return out


def main():
    t0 = time.time()
    got = field_check()
    res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    m = run()
    res["main"] = m
    print("main", round(time.time() - t0, 1))

    def row(name, o, seed=2289, seasons=1000):
        return {"variant": name, "rev_k": o["rev_k"], "seed": seed, "seasons": seasons,
                "over_acc_one": o["one"]["over_accuracy"], "over_acc_three": o["three"]["over_accuracy"],
                "fixed_one": o["one"]["fixed_per_game"], "fixed_three": o["three"]["fixed_per_game"],
                "bad_one": o["one"]["bad_per_game"], "bad_three": o["three"]["bad_per_game"],
                "err_one": o["one"]["verdict_err_rate_in_chal"], "err_three": o["three"]["verdict_err_rate_in_chal"],
                "formula_one": o["formula_one_err_rate"], "formula_three": o["formula_three_err_rate"]}
    rob = [row("既定（読み違い0.3、主な比べ）", m)]
    rob.append({**row("際どい場面（c≥0.75）だけ", m),
                "over_acc_one": m["one"]["close_over_accuracy"], "over_acc_three": m["three"]["close_over_accuracy"],
                "fixed_one": m["one"]["close_fixed_per_game"], "fixed_three": m["three"]["close_fixed_per_game"],
                "bad_one": m["one"]["close_bad_per_game"], "bad_three": m["three"]["close_bad_per_game"],
                "err_one": m["by_c"][3]["err_one"], "err_three": m["by_c"][3]["err_three"],
                "formula_one": m["by_c"][3]["formula_one"], "formula_three": m["by_c"][3]["formula_three"]})
    orig = common.REV_K
    try:
        for kk in (0.2, 0.5):
            common.REV_K = kk
            o = run()
            rob.append(row(f"読み違い{kk}×c×(1−v)", o))
            print(kk, round(time.time() - t0, 1))
    finally:
        common.REV_K = orig
    for k in range(1, 6):
        sd = NO * 100 + k
        o = run(seed=sd, seasons=200)
        rob.append(row(f"場の種{sd}（200シーズン）", o, seed=sd, seasons=200))
        print(sd, round(time.time() - t0, 1))
    res["robust"] = rob
    sds = [r for r in rob if r["seasons"] == 200]
    res["robust_seed_range"] = {"acc_one_min": min(r["over_acc_one"] for r in sds), "acc_one_max": max(r["over_acc_one"] for r in sds),
                                "acc_three_min": min(r["over_acc_three"] for r in sds), "acc_three_max": max(r["over_acc_three"] for r in sds)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "by_closeness.csv", m["by_c"])

    # ---- 図1：覆った判定の正しさ・直った誤り・正しい判定を覆した数 ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.0))
    lab = ["1人で見る", "3人の多い方"]
    for ax, v, tt, fmt, lo in [
            (axes[0], [100 * m["one"]["over_accuracy"], 100 * m["three"]["over_accuracy"]], "覆った判定の正しさ（%、縦軸は90から）", "{:.2f}%", 90),
            (axes[1], [m["one"]["fixed_per_game"], m["three"]["fixed_per_game"]], "直った誤り（1試合）", "{:.4f}", 0),
            (axes[2], [m["one"]["bad_per_game"], m["three"]["bad_per_game"]], "正しい判定を覆した数（1試合）", "{:.4f}", 0)]:
        top = max(v)
        if lo > 0:  # 縦軸を0から始めない所は棒にせず点で描く
            ax.plot([0, 1], v, color=GRAY, lw=1, zorder=1)
            ax.scatter([0, 1], v, color=[GRAY, BLUE], s=70, zorder=2)
            for i, vv in enumerate(v):
                ax.text(i, vv + (top - lo) * 0.04, fmt.format(vv), ha="center", fontsize=9.5)
            ax.set_xlim(-0.5, 1.5)
        else:
            ax.bar([0, 1], v, color=[GRAY, BLUE], width=0.55)
            for i, vv in enumerate(v):
                ax.text(i, vv + (top - lo) * 0.02, fmt.format(vv), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9.5)
        ax.set_ylim(lo, lo + (top - lo) * 1.18); ax.set_title(tt, fontsize=11)
    fig.suptitle("見直す人を1人から3人にする（両チーム合わせて、90,000試合）", y=1.03)
    save(fig, f"a{NO}_one_vs_three.png", SRC)

    # ---- 図2：際どさごとの読み違いの割合（求めた場面） ----
    bc = m["by_c"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(bc)); wdt = 0.2
    ax.bar(x - 1.5 * wdt, [100 * b["err_one"] for b in bc], width=wdt, color=GRAY, label="1人（数えた値）")
    ax.bar(x - 0.5 * wdt, [100 * b["formula_one"] for b in bc], width=wdt, color=GRAY, alpha=0.45, label="1人（式 p の平均）")
    ax.bar(x + 0.5 * wdt, [100 * b["err_three"] for b in bc], width=wdt, color=BLUE, label="3人の多い方（数えた値）")
    ax.bar(x + 1.5 * wdt, [100 * b["formula_three"] for b in bc], width=wdt, color=LIGHT, label="3人の多い方（式 3p²−2p³ の平均）")
    ax.set_xticks(x); ax.set_xticklabels([f"{b['c_from']:.2f}〜{b['c_to']:.2f}\n（求めた場面の{100 * b['chal_share']:.1f}%）" for b in bc], fontsize=9)
    ax.set_xlabel("際どさ c"); ax.set_ylabel("見直しの結論が本当と逆になる割合（%）")
    ax.set_title("求めた場面の際どさごとの、見直しの読み違い")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, f"a{NO}_err_by_closeness.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(rob))[::-1]
    # 横軸を0から始めないので、棒にせず点で描く
    for yy, r in zip(y, rob):
        ax.plot([100 * r["over_acc_one"], 100 * r["over_acc_three"]], [yy, yy], color=GRAY, lw=1, zorder=1)
    ax.scatter([100 * r["over_acc_one"] for r in rob], y, color=GRAY, s=45, zorder=2, label="1人で見る")
    ax.scatter([100 * r["over_acc_three"] for r in rob], y, color=BLUE, s=45, zorder=2, label="3人の多い方")
    for yy, r in zip(y, rob):
        ax.text(100 * r["over_acc_one"] - 0.15, yy, f"{100 * r['over_acc_one']:.2f}%", va="center", ha="right", fontsize=8)
        ax.text(100 * r["over_acc_three"] + 0.15, yy, f"{100 * r['over_acc_three']:.2f}%", va="center", ha="left", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"].replace("（200シーズン）", "\n（200シーズン）") for r in rob], fontsize=8.5)
    lo = 5 * np.floor(min(100 * r["over_acc_one"] for r in rob) / 5) - 5
    ax.set_xlim(lo, 101.5); ax.set_xlabel(f"覆った判定の正しさ（%、横軸は{lo:.0f}%から）")
    ax.set_title("覆った判定の正しさ（置き方を変えた確かめ）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
