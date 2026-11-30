"""1658 月曜と金曜の当番を重く見ると、回数がそろっていても、重さの合計は人によってどれだけ偏るのか？（架空のデータ）

企画72の共通の場：架空の職場の大人の集まりの当番（9人 A〜I、1日1人）。架空の1年＝260日、休業日10日で営業日250日。
休みは1人1営業日あたり4%。回し方は「飛ばす」決まり（札の人から順に見て最初に休んでいない人、札はその次へ）。
この場面だけ：当番の重さを月曜と金曜1.5、火〜木1.0と置く。くり返しは10,000年（seed 1658）。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED_FIELD, SEED = 1653, 1658
SRC = "架空の職場の当番（企画72の共通の場に重さを足した場面、作成者が置いた暦・休みの乱数、seed 1653・1658）"
DAYS = 260
HOLIDAYS = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5]
OPEN = np.array([d for d in range(1, DAYS + 1) if d not in HOLIDAYS])
WDAY = (OPEN - 1) % 5          # 0=月 … 4=金
YEARS, P_ABS = 10_000, 0.04
NAMES = "ABCDEFGHIJ"
WD = "月火水木金"


def weights(w_heavy):
    return np.where((WDAY == 0) | (WDAY == 4), w_heavy, 1.0)


def qpt(x, q):
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(q * len(s) - 1e-9)) - 1, 0)]


def draw_absent(rng, n, p, years):
    out = np.empty((years, len(OPEN), n), bool)
    for y in range(years):
        out[y] = (rng.random((DAYS, n)) < p)[OPEN - 1]
    return out


def rotate(absent):
    """飛ばす決まり。戻り値：who[年, 営業日]（当番なしは −1）"""
    years, nd, n = absent.shape
    avail = ~absent
    ptr = np.zeros(years, int)
    rows = np.arange(years)
    who = np.full((years, nd), -1)
    for d in range(nd):
        order = (ptr[:, None] + np.arange(n)) % n
        av = avail[rows[:, None], d, order]
        ok = av.any(1)
        w = order[rows, av.argmax(1)]
        who[:, d] = np.where(ok, w, -1)
        ptr = np.where(ok, (w + 1) % n, ptr)
    return who


def tally(who, n, wvec):
    years = who.shape[0]
    cnt = np.zeros((years, n)); wt = np.zeros((years, n)); byday = np.zeros((years, n, 5), int)
    for i in range(n):
        m = who == i
        cnt[:, i] = m.sum(1)
        wt[:, i] = (m * wvec).sum(1)
        for k in range(5):
            byday[:, i, k] = (m & (WDAY == k)).sum(1)
    return cnt, wt, byday


def summarize(cnt, wt):
    n = cnt.shape[1]
    cgap = cnt.max(1) - cnt.min(1)
    wgap = wt.max(1) - wt.min(1)
    wratio = wt.max(1) / (wt.sum(1) / n)
    cratio = cnt.max(1) / (cnt.sum(1) / n)
    # 回数が同じ2人の重さの差
    same_pairs, same_diff = 0, []
    for i in range(n):
        for j in range(i + 1, n):
            m = cnt[:, i] == cnt[:, j]
            same_pairs += int(m.sum())
            same_diff.append(np.abs(wt[m, i] - wt[m, j]))
    sd = np.concatenate(same_diff)
    # 回数がいちばん多い人に、重さがいちばん多い人が入っていない年
    topc = cnt == cnt.max(1, keepdims=True)
    topw = wt == wt.max(1, keepdims=True)
    miss = ~(topc & topw).any(1)
    return {"count_gap_mean": round(float(cgap.mean()), 3), "count_gap_p50": int(qpt(cgap, .5)),
            "count_gap_p90": int(qpt(cgap, .9)),
            "weight_gap_mean_raw": float(wgap.mean()), "weight_gap_mean": round(float(wgap.mean()), 3),
            "weight_gap_p10": float(qpt(wgap, .1)), "weight_gap_p50": float(qpt(wgap, .5)), "weight_gap_p90": float(qpt(wgap, .9)),
            "count_max_ratio_mean": round(float(cratio.mean()), 3),
            "weight_max_ratio_mean": round(float(wratio.mean()), 3),
            "weight_max_ratio_p10": round(float(qpt(wratio, .1)), 4), "weight_max_ratio_p90": round(float(qpt(wratio, .9)), 4),
            "same_count_pairs": same_pairs, "same_count_pair_share_pct": round(same_pairs / (len(cnt) * n * (n - 1) / 2) * 100, 2),
            "same_count_weight_diff_mean": round(float(sd.mean()), 3),
            "same_count_weight_diff_ge_2_pct": round(float((sd >= 2).mean() * 100), 2),
            "same_count_weight_diff_max": float(sd.max()),
            "top_weight_not_top_count_pct": round(float(miss.mean() * 100), 2),
            "years_count_gap_le1_pct": round(float((cgap <= 1).mean() * 100), 2),
            "weight_gap_mean_when_count_gap_le1": round(float(wgap[cgap <= 1].mean()), 3) if (cgap <= 1).any() else None}


def main():
    t0 = time.time()
    frng = np.random.default_rng(SEED_FIELD)
    field = frng.random((DAYS, 10)) < P_ABS
    check = {"absent_all_260x10": int(field.sum()), "absent_open_AtoI": int(field[OPEN - 1][:, :9].sum()),
             "expected_260x10": 132, "expected_open_AtoI": 118}
    check["match"] = check["absent_all_260x10"] == 132 and check["absent_open_AtoI"] == 118
    w15 = weights(1.5)
    cal = {"open_by_weekday": {WD[k]: int((WDAY == k).sum()) for k in range(5)},
           "total_weight": float(w15.sum()), "weight_per_person_9": round(float(w15.sum() / 9), 3)}

    # 休みなし（作りどおり）：9人
    noabs = np.zeros((1, len(OPEN), 9), bool)
    who0 = rotate(noabs)
    c0, w0, b0 = tally(who0, 9, w15)
    det = pd.DataFrame({"person": list(NAMES[:9]), "count": c0[0].astype(int), "weight": w0[0],
                        **{f"n_{WD[k]}": b0[0, :, k] for k in range(5)}})
    det.to_csv(RES / "no_absence_9.csv", index=False)

    # 例の1年：共通の場の休みの表（A〜I）
    ex = field[OPEN - 1][:, :9][None]
    whoe = rotate(ex)
    ce, we, be = tally(whoe, 9, w15)
    exdf = pd.DataFrame({"person": list(NAMES[:9]), "count": ce[0].astype(int), "weight": we[0],
                         **{f"n_{WD[k]}": be[0, :, k] for k in range(5)}})
    exdf.to_csv(RES / "example_year_9.csv", index=False)
    pd.DataFrame({"day": OPEN, "weekday": [WD[k] for k in WDAY], "weight": w15,
                  "duty": [NAMES[i] for i in whoe[0]]}).to_csv(DATA / "example_year_duty.csv", index=False)

    # 基本：9人・休み4%・10,000年
    rng = np.random.default_rng(SEED)
    ab = draw_absent(rng, 9, P_ABS, YEARS)
    who = rotate(ab)
    none_days = int((who < 0).sum())
    cnt, wt, bd = tally(who, 9, w15)
    base = summarize(cnt, wt)
    pd.DataFrame({"year": np.repeat(np.arange(1, YEARS + 1), 9), "person": list(NAMES[:9]) * YEARS,
                  "count": cnt.ravel().astype(int), "weight": wt.ravel()}).to_csv(DATA / "counts_weights_10000years.csv", index=False)
    # 重さの差のうち、回数の差で説明できない分：重さ−1.2×回数（1.2＝1年の重さ÷回数）
    per = w15.sum() / len(OPEN)
    resid = wt - per * cnt
    base["weight_per_duty"] = round(float(per), 3)
    base["weight_beyond_count_gap_mean"] = round(float((resid.max(1) - resid.min(1)).mean()), 3)
    # 曜日：重い日（月・金）の回数の人ごとの散らばり
    heavy = bd[:, :, 0] + bd[:, :, 4]
    hg = heavy.max(1) - heavy.min(1)
    base["heavy_days_gap_mean"] = round(float(hg.mean()), 3)
    base["heavy_days_per_person_mean"] = round(float(heavy.mean()), 3)

    # 確かめ：人数 7・9・10 × 重さ 1.2・1.5・2.0（休み4%、各10,000年）と休みなし
    rob = []
    absent_by_n = {9: ab}
    who_by_n = {9: who}
    for n in (7, 10):
        absent_by_n[n] = draw_absent(rng, n, P_ABS, YEARS)
        who_by_n[n] = rotate(absent_by_n[n])
    for n in (7, 9, 10):
        whon = rotate(np.zeros((1, len(OPEN), n), bool))
        for wh in (1.2, 1.5, 2.0):
            wv = weights(wh)
            c1, w1, _ = tally(whon, n, wv)
            c2, w2, _ = tally(who_by_n[n], n, wv)
            s = summarize(c2, w2)
            rob.append({"people": n, "heavy_weight": wh,
                        "no_absence_count_gap": int(c1.max() - c1.min()), "no_absence_weight_gap": round(float(w1.max() - w1.min()), 3),
                        "no_absence_weight_max_ratio": round(float(w1.max() / (w1.sum() / n)), 4),
                        "count_gap_mean": s["count_gap_mean"], "weight_gap_mean": s["weight_gap_mean"],
                        "weight_max_ratio_mean": s["weight_max_ratio_mean"],
                        "same_count_weight_diff_mean": s["same_count_weight_diff_mean"],
                        "top_weight_not_top_count_pct": s["top_weight_not_top_count_pct"],
                        "no_duty_days": int((who_by_n[n] < 0).sum())})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    out = {"field_check": check, "calendar": cal,
           "no_absence_9": {"count_gap": int(c0.max() - c0.min()), "weight_gap": float(w0.max() - w0.min()),
                            "weight_min": float(w0.min()), "weight_max": float(w0.max()),
                            "weight_max_ratio": round(float(w0.max() / (w0.sum() / 9)), 4),
                            "count28_weight_min": float(w0[0][c0[0] == 28].min()), "count28_weight_max": float(w0[0][c0[0] == 28].max()),
                            "count28_people": int((c0[0] == 28).sum())},
           "example_year_9": {"count_min": int(ce.min()), "count_max": int(ce.max()),
                              "weight_min": float(we.min()), "weight_max": float(we.max())},
           "base_9_absent4": base, "no_duty_days": none_days,
           "robust_weight_gap_mean_range": [float(rob.weight_gap_mean.min()), float(rob.weight_gap_mean.max())],
           "robust_same_count_diff_range": [float(rob.same_count_weight_diff_mean.min()), float(rob.same_count_weight_diff_mean.max())]}

    # 図1：休みなしの1年（回数と重さ）
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    x = np.arange(9)
    axes[0].bar(x, det["count"], color=BLUE)
    axes[1].bar(x, det["weight"], color=ORANGE)
    for i in range(9):
        axes[0].text(i, det["count"][i] + .5, str(det["count"][i]), ha="center", fontsize=8)
        axes[1].text(i, det["weight"][i] + .5, f"{det['weight'][i]:g}", ha="center", fontsize=8)
    for a, t in zip(axes, ["回数", "重さの合計（月・金＝1.5、火〜木＝1.0）"]):
        a.set_xticks(x, list(NAMES[:9])); a.set_title(t, fontsize=11)
    axes[0].set_ylim(0, 40); axes[1].set_ylim(0, 40)
    fig.suptitle(f"休みのない1年（9人、順に回す）：回数の差は{int(c0.max() - c0.min())}回、重さの差は{float(w0.max() - w0.min()):g}", fontsize=13, y=1.05)
    save(fig, "a1658_no_absence.png", SRC)

    # 図2：10,000年の回数の差と重さの差
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    cg = (cnt.max(1) - cnt.min(1)).astype(int)
    wg = wt.max(1) - wt.min(1)
    vc = np.arange(0, cg.max() + 1)
    axes[0].bar(vc, [(cg == v).sum() for v in vc], color=BLUE)
    axes[0].set_xlabel("回数の差（いちばん多い人−少ない人）"); axes[0].set_ylabel("年の数（10,000年のうち）")
    vw = np.arange(0, wg.max() + 0.5, 0.5)
    axes[1].bar(vw, [(np.isclose(wg, v)).sum() for v in vw], width=0.4, color=ORANGE)
    axes[1].set_xlabel("重さの合計の差（いちばん多い人−少ない人）")
    pd.DataFrame({"gap": vw, "years_weight_gap": [int(np.isclose(wg, v).sum()) for v in vw]}).to_csv(RES / "weight_gap_dist.csv", index=False)
    pd.DataFrame({"gap": vc, "years_count_gap": [int((cg == v).sum()) for v in vc]}).to_csv(RES / "count_gap_dist.csv", index=False)
    fig.suptitle(f"休み4%の10,000年：回数の差は平均{base['count_gap_mean']}回、重さの差は平均{base['weight_gap_mean']}", fontsize=12, y=1.03)
    save(fig, "a1658_gaps.png", SRC)

    # 図3：人数と重さを変えた確かめ（休み4%の重さの差の平均）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, (wh, colr) in enumerate([(1.2, LIGHT), (1.5, ORANGE), (2.0, BLUE)]):
        v = rob[rob.heavy_weight == wh]
        ax.bar(np.arange(3) + (i - 1) * .27, v.weight_gap_mean, .27, color=colr, label=f"月・金＝{wh}")
        for j, val in enumerate(v.weight_gap_mean):
            ax.text(j + (i - 1) * .27, val + .2, f"{val:g}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ["7人", "9人", "10人"])
    ax.set_ylim(0, rob.weight_gap_mean.max() * 1.2)
    ax.set_ylabel("重さの合計の差の平均"); ax.set_title("休み4%：人数と重さを変えたときの重さの差（各10,000年）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1658_robust.png", SRC)

    with open(RES / "a1658_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(det.to_string()); print(exdf.to_string()); print(rob.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
