"""2374 刻みが5cmだと同じ高さで終わる人が何人並び、失敗の少ない方で決めても同じ順位は何組残るのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の乱数をそのまま使う。始まり180cm のまま刻みを5cm（比べに2cm・3cm）にして、
大会ごとに
  ・記録だけで並べたとき、2人以上が同じ順位になった組の数と、その組の人数の合計（同じ高さで終わる人）
  ・順位①〜③（記録→記録の高さでの失敗→記録の高さまでの失敗の合計）で並べたあとも残る同じ順位の組の数と人数
を数え、1,000大会で平均する。記録なしの人は全員最後の同じ順位なので、2人以上いれば1組と数える。
確かめ：刻み2〜6cm、順位を②で止めた場合、記録なしを組に入れない数え方。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, heights, simulate, ranks, field_check, FIELD_EXPECTED, START, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2374
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の跳ぶ競技、共通の場（24人・1,000大会、乱数 seed 2373）"


def ranks_upto2(res):
    """順位を②（記録の高さでの失敗の少ない方）で止めた並べ方"""
    rec = np.where(np.isnan(res["rec"]), -1e9, res["rec"])
    key = rec * 1e6 - res["fail_at_rec"] * 1e3
    return (key[:, None, :] > key[:, :, None]).sum(axis=2) + 1


def tie_stats(rk, norec=None):
    """大会ごとの同じ順位の組の数・人数・いちばん大きい組の人数、1位が2人以上か。
    norec を渡すと記録なしの人を組から外す"""
    g = np.zeros(rk.shape[0]); p = np.zeros(rk.shape[0]); big = np.zeros(rk.shape[0]); top = np.zeros(rk.shape[0])
    for m in range(rk.shape[0]):
        r = rk[m] if norec is None else rk[m][~norec[m]]
        _, c = np.unique(r, return_counts=True)
        g[m] = (c >= 2).sum(); p[m] = c[c >= 2].sum(); big[m] = c.max() if len(c) else 0
        top[m] = (r == 1).sum() >= 2
    return g, p, big, top


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def measure(b, d, e, step, keep=False):
    r = simulate(b, d, e, hs=heights(START, step))
    norec = np.isnan(r["rec"])
    out = {"step": step, "no_rec": int(norec.sum())}
    per = {}
    for name, rk in (("rec_only", ranks(r, tiebreak=False)), ("upto2", ranks_upto2(r)), ("after_tiebreak", ranks(r))):
        g, p, big, top = tie_stats(rk)
        g2, p2, _, _ = tie_stats(rk, norec)
        out[name] = {"groups": summ(g), "people": summ(p), "largest_group": summ(big), "top_tied_pct": float(100 * top.mean()),
                     "groups_excl_norec": float(g2.mean()), "people_excl_norec": float(p2.mean())}
        per[name] = (g, p)
    return (out, per) if keep else out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    rows = {}; per5 = None
    for s in range(2, 7):
        if s == 5:
            rows[s], per5 = measure(b, d, e, s, keep=True)
        else:
            rows[s] = measure(b, d, e, s)
        print("step", s, round(time.time() - t0, 1))
    out["main"] = {"step5": rows[5], "step2": rows[2], "step3": rows[3],
                   "people_after_tiebreak_ratio_5_over_2": rows[5]["after_tiebreak"]["people"]["mean"] / rows[2]["after_tiebreak"]["people"]["mean"],
                   "people_drop_by_rule3_step5": rows[5]["upto2"]["people"]["mean"] - rows[5]["after_tiebreak"]["people"]["mean"],
                   "people_drop_by_rule3_step2": rows[2]["upto2"]["people"]["mean"] - rows[2]["after_tiebreak"]["people"]["mean"]}
    out["by_step"] = [rows[s] for s in range(2, 7)]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    flat = []
    for s in range(2, 7):
        x = rows[s]
        for nm in ("rec_only", "upto2", "after_tiebreak"):
            y = x[nm]
            flat.append({"step": s, "ranking": nm, "groups_mean": y["groups"]["mean"], "people_mean": y["people"]["mean"],
                         "groups_q10": y["groups"]["q10"], "groups_q90": y["groups"]["q90"],
                         "people_q10": y["people"]["q10"], "people_q90": y["people"]["q90"],
                         "largest_group_mean": y["largest_group"]["mean"], "top_tied_pct": y["top_tied_pct"],
                         "groups_excl_norec": y["groups_excl_norec"], "people_excl_norec": y["people_excl_norec"],
                         "no_rec": x["no_rec"]})
    with open(RES / "ties_by_step.csv", "w", encoding="utf-8") as f:
        ks = list(flat[0].keys()); f.write(",".join(ks) + "\n")
        for x in flat:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "ties_per_meet_step5.csv", "w", encoding="utf-8") as f:
        f.write("meet,groups_rec_only,people_rec_only,groups_upto2,people_upto2,groups_after_tiebreak,people_after_tiebreak\n")
        for m in range(len(per5["rec_only"][0])):
            f.write(f"{m + 1}," + ",".join(f"{int(per5[nm][i][m])}" for nm in ("rec_only", "upto2", "after_tiebreak") for i in (0, 1)) + "\n")

    # ---- 図1：刻み2・3・5cm、記録だけ と ①〜③のあと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    steps = [2, 3, 5]; x = np.arange(3); w = 0.36
    for ax, key, yl, tt in ((axes[0], "people", "同じ順位の組に入った人数（1大会平均）", "同じ順位に並ぶ人数"),
                            (axes[1], "groups", "同じ順位の組の数（1大会平均）", "同じ順位の組の数")):
        v0 = [rows[s]["rec_only"][key]["mean"] for s in steps]
        v1 = [rows[s]["after_tiebreak"][key]["mean"] for s in steps]
        ax.bar(x - w / 2, v0, w, color=LIGHT, label="記録だけで並べる")
        ax.bar(x + w / 2, v1, w, color=BLUE, label="①〜③で並べたあと")
        for xi, v in zip(x - w / 2, v0):
            ax.text(xi, v * 1.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        for xi, v in zip(x + w / 2, v1):
            ax.text(xi, v * 1.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([f"刻み{s}cm" for s in steps])
        ax.set_ylim(0, max(v0 + v1) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("刻み5cm では、失敗の数で決めても17人あまりが同じ順位に残る（24人・1,000大会の平均）", y=1.02, fontsize=12)
    save(fig, f"a{NO}_ties_step2_3_5.png", SRC + "。記録なしの人も2人以上なら1組と数える")

    # ---- 図2：刻み2〜6cm、人数の変わり方 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    st = np.arange(2, 7)
    for nm, c, lab, mk in (("rec_only", GRAY, "記録だけ", "o"), ("upto2", ORANGE, "②まで（記録の高さでの失敗）", "s"),
                           ("after_tiebreak", BLUE, "③まで（記録の高さまでの失敗の合計）", "D")):
        y = [rows[s][nm]["people"]["mean"] for s in st]
        ax.plot(st, y, marker=mk, color=c, label=lab)
        for xi, yi in zip(st, y):
            below = nm == "after_tiebreak"
            ax.text(xi, yi + (-0.7 if below else 0.6), f"{yi:.1f}", fontsize=8, color=c, ha="center", va="top" if below else "bottom")
    ax.set_xticks(st); ax.set_xticklabels([f"{s}cm" for s in st])
    ax.set_ylim(0, 24); ax.set_xlim(1.7, 6.4)
    ax.set_xlabel("高さの刻み（始まり180cm）"); ax.set_ylabel("同じ順位の組に入った人数（1大会平均、24人中）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("刻みが粗いほど、失敗の数で決めても割れずに残る")
    save(fig, f"a{NO}_people_by_step.png", SRC)

    # ---- 図3：刻み5cm、1大会ごとの残る組の数 ----
    g0, g1 = per5["rec_only"][0], per5["after_tiebreak"][0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    kk = np.arange(0, int(max(g0.max(), g1.max())) + 1)
    c0 = [(g0 == k).sum() for k in kk]; c1 = [(g1 == k).sum() for k in kk]
    ax.bar(kk - 0.2, c0, 0.4, color=LIGHT, label="記録だけ")
    ax.bar(kk + 0.2, c1, 0.4, color=BLUE, label="①〜③で並べたあと")
    ax.set_xlabel("同じ順位の組の数（1大会）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.set_xticks(kk)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("刻み5cm：大きな組が割れて、組の数はかえって増える")
    save(fig, f"a{NO}_groups_hist_step5.png", SRC + "。刻み5cm")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
