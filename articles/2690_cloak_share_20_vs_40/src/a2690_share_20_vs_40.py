"""2690 棚が埋まるほど窓口から遠い棚に置くことになると、預ける割合が2割の日と4割の日とで、
返す1件の時間の平均は何秒違うのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・窓口4つ・空いた近い棚）で、預ける割合だけを
2割（p=0.2）と4割（p=0.4）にして、同じ人・同じ乱数で数え直す（3割は共通の場のまま）。
比べる式：返す1件の差≒置いた場所の距離の平均の差×2÷1.25（棚の形どおり）。
確かめ：2.5割・3.5割、窓口6つ、1列の棚を5棚・20棚にした置き方（棚の形を変える）。
この場面は新しい乱数を使わない（場面の種2690は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, fifo, entry_time, tri_inv, FIELD_EXPECTED,
                    N_VISIT, COUNTERS, DEP_BASE, RET_BASE, LOOK_S, END_S, WALK_MPS, ROW0_M, ROW_M,
                    SLOT_PER_DAN, DAN_PER_TANA, TANA_PER_ROW, WAIT_EPS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2690）。企画158の共通の場（乱数 seed 2685、100日）"
SHARES = (0.2, 0.25, 0.3, 0.35, 0.4)


def build_near(D, p, c=COUNTERS, per_row=TANA_PER_ROW):
    """空いた近い棚に置く置き方の1日（build_day の policy="near"・batch=1 と同じ作り）。
    1列の棚の数 per_row だけを変えられるようにしたもの。per_row=10 で build_day と同じ値になる"""
    idx = np.flatnonzero(D["u_dep"][:N_VISIT] < p)
    t_in = entry_time(D["u_in"][idx])
    o = np.argsort(t_in, kind="stable"); idx = idx[o]; t_in = t_in[o]
    n = len(idx)
    h_in = D["h_in"][idx]; h_out = D["h_out"][idx]
    slot = np.arange(n)
    dist0 = ROW0_M + ROW_M * (slot // (SLOT_PER_DAN * DAN_PER_TANA * per_row))
    d_svc = DEP_BASE * h_in + 2.0 * dist0 / WALK_MPS
    d_start, d_end, _ = fifo(t_in, d_svc, c)
    t_out = END_S + tri_inv(D["u_out"][idx])
    dist = dist0.astype(float)
    hand = RET_BASE * h_out
    lookv = np.full(n, LOOK_S)
    r = np.argsort(t_out, kind="stable")
    r_svc = hand[r] + lookv[r] + 2.0 * dist[r] / WALK_MPS
    s_, e_, _ = fifo(t_out[r], r_svc, c)
    r_start = np.empty(n); r_end = np.empty(n)
    r_start[r] = s_; r_end[r] = e_
    r_wait = r_start - t_out
    waited = r_wait > WAIT_EPS
    clear = (r_end[waited].max() - END_S) if waited.any() else 0.0
    return {"n": n, "dist": dist, "ret_svc": r_end - r_start, "ret_wait": r_wait, "clear_s": max(clear, 0.0),
            "hand": hand, "dep_svc": d_end - d_start}


def stats(B):
    walk = 2.0 * B["dist"] / WALK_MPS
    return {"n": B["n"], "ret_svc": float(B["ret_svc"].mean()), "dist": float(B["dist"].mean()),
            "walk": float(walk.mean()), "hand": float(B["hand"].mean()) if "hand" in B else float((B["ret_svc"] - LOOK_S - walk).mean()),
            "ret_wait_min": float(B["ret_wait"].mean() / 60), "clear_min": B["clear_s"] / 60,
            "dep_svc": float(B["dep_svc"].mean())}


def add_guide(st, c=COUNTERS):
    """目安：人数×返す1件の平均÷窓口の数（分）。列がずっと途切れないときの片づけの時間"""
    st["guide_min"] = st["n"] * st["ret_svc"] / c / 60
    return st


def dist_formula(n):
    """人数 n のときの距離の平均（棚の形どおり。場所0〜n−1 に詰める）"""
    s = np.arange(int(n))
    return float((ROW0_M + ROW_M * (s // (SLOT_PER_DAN * DAN_PER_TANA * TANA_PER_ROW))).mean())


def agg(lst):
    keys = lst[0].keys()
    d = {k: float(np.mean([x[k] for x in lst])) for k in keys}
    cl = np.array([x["clear_min"] for x in lst])
    d["clear_q10"] = float(q_inv(cl, 0.1)); d["clear_q90"] = float(q_inv(cl, 0.9))
    return d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    by_p = {p: [] for p in SHARES}
    rob = {("c6", 0.2): [], ("c6", 0.4): [], ("row5", 0.2): [], ("row5", 0.4): [], ("row20", 0.2): [], ("row20", 0.4): []}
    same = True
    for D in iter_field():
        for p in SHARES:
            B = build_day(D, p=p)
            if p in (0.2, 0.4):   # 自分の作りが build_day と同じ値になることの確かめ
                C = build_near(D, p)
                same &= bool(np.array_equal(B["ret_svc"], C["ret_svc"]) and B["clear_s"] == C["clear_s"])
            st = stats(B); st["hand"] = float((RET_BASE * D["h_out"][B["idx"]]).mean())
            by_p[p].append(add_guide(st))
        for p in (0.2, 0.4):
            rob[("c6", p)].append(add_guide(stats(build_near(D, p, c=6)), c=6))
            rob[("row5", p)].append(add_guide(stats(build_near(D, p, per_row=5))))
            rob[("row20", p)].append(add_guide(stats(build_near(D, p, per_row=20))))
    print("days", round(time.time() - t0, 1))

    A = {p: agg(by_p[p]) for p in SHARES}
    a2, a4 = A[0.2], A[0.4]
    per_day_diff = np.array([y["ret_svc"] - x["ret_svc"] for x, y in zip(by_p[0.2], by_p[0.4])])
    out["main"] = {
        "p20": a2, "p30": A[0.3], "p40": a4,
        "ret_svc_diff_s": a4["ret_svc"] - a2["ret_svc"],
        "ret_svc_diff_by_day": {"mean": float(per_day_diff.mean()), "min": float(per_day_diff.min()), "max": float(per_day_diff.max())},
        "formula_diff_from_dist_s": (a4["dist"] - a2["dist"]) * 2 / WALK_MPS,
        "dist_diff_m": a4["dist"] - a2["dist"],
        "hand_diff_s": a4["hand"] - a2["hand"],
        "dist_formula_expected_n": {"n20": 1000, "n40": 2000, "dist20": dist_formula(1000), "dist40": dist_formula(2000),
                                    "diff_s": (dist_formula(2000) - dist_formula(1000)) * 2 / WALK_MPS},
        "clear_ratio_40_over_20": a4["clear_min"] / a2["clear_min"],
        "clear_diff_min": a4["clear_min"] - a2["clear_min"],
        "n_ratio_40_over_20": a4["n"] / a2["n"],
        "ret_svc_ratio_40_over_20": a4["ret_svc"] / a2["ret_svc"],
        "build_near_equals_build_day": same,
    }
    rb = []
    for name, lab in [("base", "窓口4つ・1列10棚（主な比べ）"), ("c6", "窓口6つ"), ("row5", "1列5棚"), ("row20", "1列20棚")]:
        if name == "base":
            x2, x4 = a2, a4
        else:
            x2, x4 = agg(rob[(name, 0.2)]), agg(rob[(name, 0.4)])
        rb.append({"variant": lab, "ret_svc_20": x2["ret_svc"], "ret_svc_40": x4["ret_svc"],
                   "ret_svc_diff": x4["ret_svc"] - x2["ret_svc"], "dist_20": x2["dist"], "dist_40": x4["dist"],
                   "formula_diff": (x4["dist"] - x2["dist"]) * 2 / WALK_MPS,
                   "clear_20": x2["clear_min"], "clear_40": x4["clear_min"], "clear_ratio": x4["clear_min"] / x2["clear_min"],
                   "guide_20": x2["guide_min"], "guide_40": x4["guide_min"],
                   "sim_minus_formula": (x4["ret_svc"] - x2["ret_svc"]) - (x4["dist"] - x2["dist"]) * 2 / WALK_MPS})
    out["robust"] = rb
    for i, p in enumerate(SHARES):
        A[p]["svc_step_from_prev"] = A[p]["ret_svc"] - A[SHARES[i - 1]]["ret_svc"] if i else 0.0
        A[p]["clear_step_from_prev"] = A[p]["clear_min"] - A[SHARES[i - 1]]["clear_min"] if i else 0.0
        A[p]["dist_step_from_prev"] = A[p]["dist"] - A[SHARES[i - 1]]["dist"] if i else 0.0
    out["by_share"] = [{"p": p, **A[p]} for p in SHARES]

    with open(RES / "a2690_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_share.csv", [{"p": p, **A[p]} for p in SHARES])
    wcsv(RES / "robust.csv", rb)
    daily = []
    for i in range(len(by_p[0.2])):
        daily.append({"day": i + 1, "n_20": by_p[0.2][i]["n"], "n_40": by_p[0.4][i]["n"],
                      "ret_svc_20": by_p[0.2][i]["ret_svc"], "ret_svc_40": by_p[0.4][i]["ret_svc"],
                      "dist_20": by_p[0.2][i]["dist"], "dist_40": by_p[0.4][i]["dist"],
                      "clear_20": by_p[0.2][i]["clear_min"], "clear_40": by_p[0.4][i]["clear_min"]})
    wcsv(DATA / "daily.csv", daily)

    # ---- 図1：返す1件の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(SHARES))
    hand = [A[p]["hand"] for p in SHARES]; walk = [A[p]["walk"] for p in SHARES]
    ax.bar(x, hand, 0.6, color=LIGHT, label="手の時間（8秒×ばらつき）")
    ax.bar(x, [LOOK_S] * len(SHARES), 0.6, bottom=hand, color=GRAY, label="控えで棚を見る5秒")
    ax.bar(x, walk, 0.6, bottom=[h + LOOK_S for h in hand], color=BLUE, label="棚までの往復")
    for xi, p in zip(x, SHARES):
        ax.text(xi, A[p]["ret_svc"] + 0.3, f"{A[p]['ret_svc']:.2f}秒", ha="center", fontsize=9)
        ax.text(xi, hand[xi] + LOOK_S + walk[xi] / 2, f"{walk[xi]:.2f}", ha="center", va="center", fontsize=8.5, color="white")
    ax.set_xticks(x); ax.set_xticklabels([f"預ける割合\n{p * 10:g}割" for p in SHARES], fontsize=9)
    ax.set_ylabel("返す1件の時間の平均（秒）"); ax.set_ylim(0, max(A[p]["ret_svc"] for p in SHARES) * 1.3)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    ax.set_title("割合が上がると、延びるのは棚までの往復だけ")
    save(fig, "a2690_svc_parts.png", SRC + "。100日の日ごとの平均を平均")

    # ---- 図2：列が消えるまで ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cm = [A[p]["clear_min"] for p in SHARES]
    lo = [A[p]["clear_min"] - A[p]["clear_q10"] for p in SHARES]; hi = [A[p]["clear_q90"] - A[p]["clear_min"] for p in SHARES]
    ax.bar(x, cm, 0.6, color=[BLUE, LIGHT, GRAY, LIGHT, ORANGE])
    ax.errorbar(x, cm, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1)
    for xi, v in zip(x, cm):
        ax.text(xi + 0.32, v, f"{v:.1f}分", ha="left", va="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{p * 10:g}割" for p in SHARES])
    ax.set_xlabel("預ける割合"); ax.set_ylabel("受け取りの列が消えるまで（分）"); ax.set_ylim(0, max(cm) * 1.2)
    ax.set_title("列が消えるまでは、2割と4割で2.4倍ほど違う")
    save(fig, "a2690_clear_by_share.png", SRC + "。棒は100日の平均、線は10%点〜90%点")

    # ---- 図3：棚の形・窓口の数を変えたときの返す1件の差 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xx = np.arange(len(rb))
    ax.bar(xx, [r["ret_svc_diff"] for r in rb], 0.55, color=[BLUE, GREEN, LIGHT, LIGHT], label="数えた差（4割−2割）")
    ax.plot(xx, [r["formula_diff"] for r in rb], "o", color=INK, ms=6, label="式：距離の平均の差×2÷1.25")
    for xi, r in zip(xx, rb):
        ax.text(xi, r["ret_svc_diff"] + 0.3, f"{r['ret_svc_diff']:.3f}秒", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels([r["variant"].replace("（主な比べ）", "\n（主な比べ）") for r in rb], fontsize=9)
    ax.set_ylabel("返す1件の時間の平均の差（秒）"); ax.set_ylim(0, max(r["ret_svc_diff"] for r in rb) * 1.3)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("差は棚の形で決まり、窓口の数では変わらない")
    save(fig, "a2690_diff_by_shape.png", SRC + "。窓口6つは1列10棚、1列5棚・20棚は窓口4つ")
    print("done", round(time.time() - t0, 1), same)


if __name__ == "__main__":
    main()
