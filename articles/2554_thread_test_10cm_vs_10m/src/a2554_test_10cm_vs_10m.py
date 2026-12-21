"""2554 10cmで試験した切れる力の平均は、10mの糸の切れる力の平均より何%高く出るのか？（糸の強さ）

企画147の共通の場（場の種2553）：架空の糸10,000本×1cmの区間1,000個。
10cm の片100万片の切れる力の平均と、10m の糸10,000本の切れる力の平均を比べる（何%高い＝平均どうしの比−1）。
確かめに、10cm を各糸の先頭の1片だけにする、弱い所の割合（1mあたり0.3・1.0）・倍率（0.5〜0.9）を変える、
場を作り直す（seed 255401〜255405）。場面の乱数は使わない（場面の種2554は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2554）。企画147の共通の場、乱数 seed 2553"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q01": float(q_inv(x, 0.01)), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "n": int(x.size)}


def compare(F):
    S = F["S"]
    p10 = pieces(S, 10)
    m10 = pieces(S, 1000)[:, 0]
    r = {"mean_10cm": float(p10.mean()), "mean_10cm_head": float(p10[:, 0].mean()), "mean_10m": float(m10.mean())}
    r["pct_higher"] = 100 * (r["mean_10cm"] / r["mean_10m"] - 1)
    r["pct_higher_head"] = 100 * (r["mean_10cm_head"] / r["mean_10m"] - 1)
    return r, p10, m10


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    r, p10, m10 = compare(F)
    S = F["S"]
    by_len = []
    for L, name in [(10, "10cm"), (50, "50cm"), (100, "1m"), (1000, "10m")]:
        x = pieces(S, L)
        by_len.append({"length": name, "length_cm": L, "pieces": int(x.size), "mean": float(x.mean()),
                       "pct_10cm_higher_than_this": 100 * (r["mean_10cm"] / float(x.mean()) - 1)})
    out["main"] = dict(r)
    out["main"]["ratio_10cm_over_10m"] = r["mean_10cm"] / r["mean_10m"]
    out["main"]["dist_10cm"] = summ(p10)
    out["main"]["dist_10m"] = summ(m10)
    out["main"]["share_10m_below_10cm_q01"] = float(np.mean(m10 < q_inv(p10, 0.01)))
    out["main"]["by_length"] = by_len
    # 図2のもと：ヒストグラム（10cm は100万片、10m は10,000本）
    bins = np.arange(0, 126, 2.5)
    h10 = np.histogram(p10, bins)[0]; hm = np.histogram(m10, bins)[0]
    with open(DATA / "hist_10cm_10m.csv", "w", encoding="utf-8") as f:
        f.write("bin_from,bin_to,count_10cm,share_10cm,count_10m,share_10m\n")
        for i in range(len(bins) - 1):
            f.write(f"{bins[i]:.1f},{bins[i + 1]:.1f},{h10[i]},{h10[i] / p10.size:.6f},{hm[i]},{hm[i] / m10.size:.6f}\n")
    with open(DATA / "thread_10m_and_head10cm.csv", "w", encoding="utf-8") as f:
        f.write("thread,break_10m,break_head_10cm\n")
        for i in range(m10.size):
            f.write(f"{i + 1},{m10[i]:.6f},{p10[i, 0]:.6f}\n")
    del F, S, p10, m10
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [{"variant": "共通の場（主な比べ）", "seed": 2553, **r}]
    for name, kw in [("弱い所 1mあたり0.3か所（p=0.003）", {"p": 0.003}), ("弱い所 1mあたり1.0か所（p=0.010）", {"p": 0.010}),
                     ("弱い所の倍率 0.5〜0.9", {"mult": (0.5, 0.9)})]:
        G = make_field(**kw)
        rr = compare(G)[0]; del G
        rob.append({"variant": name, "seed": 2553, **rr})
    for k in range(1, 6):
        sd = 2554 * 100 + k
        G = make_field(seed=sd)
        rr = compare(G)[0]; del G
        rob.append({"variant": f"場を作り直す（seed {sd}）", "seed": sd, **rr})
    out["robust"] = rob
    re = [x["pct_higher"] for x in rob if x["variant"].startswith("場を作り直す")]
    out["reseed_pct_range"] = [min(re), max(re)]
    print("robust", round(time.time() - t0, 1))

    with open(RES / "a2554_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "mean_by_length.csv", by_len)

    # ---- 図1：長さごとの平均 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    v = [b["mean"] for b in by_len]
    ax.bar(range(4), v, color=[BLUE, LIGHT, LIGHT, ORANGE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{vv:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["10cm（試験）\n100万片", "50cm\n20万片", "1m\n10万片", "10m（使う長さ）\n10,000本"])
    ax.set_ylim(0, 110); ax.set_ylabel("切れる力の平均（単位「1」）")
    ax.set_title(f"10cmの平均は10mの平均より{out['main']['pct_higher']:.2f}%高い")
    save(fig, "a2554_mean_by_length.png", SRC)

    # ---- 図2：分布 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    c = 0.5 * (bins[:-1] + bins[1:])
    ax.bar(c, 100 * h10 / h10.sum(), width=2.4, color=BLUE, alpha=0.75, label="10cm の片（100万片）")
    ax.bar(c, 100 * hm / hm.sum(), width=2.4, color=ORANGE, alpha=0.75, label="10m の糸（10,000本）")
    ax.axvline(out["main"]["mean_10cm"], color=BLUE, lw=1.2, ls="--")
    ax.axvline(out["main"]["mean_10m"], color=ORANGE, lw=1.2, ls="--")
    ax.text(out["main"]["mean_10cm"] - 1, 31, f"平均 {out['main']['mean_10cm']:.3f}", ha="right", fontsize=9, color=BLUE)
    ax.text(out["main"]["mean_10m"] - 1, 31, f"平均 {out['main']['mean_10m']:.3f}", ha="right", fontsize=9, color=ORANGE)
    ax.set_xlim(0, 125); ax.set_ylim(0, 35)
    ax.set_xlabel("切れる力（単位「1」、2.5ごと）"); ax.set_ylabel("割合（%）")
    ax.set_title("10cm と10m の切れる力の分かれ方")
    ax.legend(loc="center", bbox_to_anchor=(0.55, 0.6), fontsize=9, frameon=False)
    save(fig, "a2554_hist_10cm_10m.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labs = ["共通の場", "先頭の1片だけ", "弱い所0.3か所/m", "弱い所1.0か所/m", "倍率0.5〜0.9"] + [f"作り直し{k}" for k in range(1, 6)]
    vals = [rob[0]["pct_higher"], rob[0]["pct_higher_head"]] + [x["pct_higher"] for x in rob[1:]]
    cols = [BLUE, LIGHT, GRAY, GRAY, GRAY] + [LIGHT] * 5
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yy, vv in zip(y, vals):
        ax.text(vv + 3, yy, f"{vv:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18); ax.set_xlabel("10cm の平均が10m の平均より高い割合（%）")
    ax.set_title("置き方を変えた確かめ")
    save(fig, "a2554_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
