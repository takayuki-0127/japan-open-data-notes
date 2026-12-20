"""2485 すれ違える場所を0から6か所まで1つずつ増やすと、1か所目と6か所目とで、足したことで減る待ち時間は何倍違うのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・1時間20往復・先に待ち始めた方が先・30日。
すれ違える場所を k＝0〜6か所、等間隔（120×j÷(k＋1)）に置き、1回あたりの待ち時間の平均（0秒も入れる）を数える。
k か所目で減る待ち時間＝（k−1か所の平均）−（kか所の平均）。数える量＝1か所目の減り÷6か所目の減り。
確かめ：40往復、通路200m（等間隔 200×j÷(k＋1)）、入口に寄せた置き方（60×j÷(k＋1)：入口から60m の中に等間隔。
2か所なら20・40m で 2484 の入口に寄せる置き方と同じ）、場の種を変える（make_field(seed=248501〜248505)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2485×100+k）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, LENGTH, DAYS)

NO = 2485
KMAX = 6
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def eq_bays(k, length=LENGTH):
    """等間隔：length×j÷(k＋1)"""
    return [length * (j + 1) / (k + 1) for j in range(k)]


def entrance_bays(k, span=60.0):
    """入口に寄せる：入口から span m の中に等間隔（span×j÷(k＋1)）"""
    return [span * (j + 1) / (k + 1) for j in range(k)]


def series(label, field, per_h=20, length=LENGTH, place=eq_bays):
    rows = []
    for k in range(KMAX + 1):
        bays = place(k) if place is not eq_bays else eq_bays(k, length)
        r = run(field, per_h, length=length, bays=bays)
        w = r["wait"].astype(float); g = r["dir"] == 1
        rows.append({"setting": label, "k": k, "bays_m": [float(b) for b in bays],
                     "mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()),
                     "mean_wait_back": float(w[~g].mean()), "share_wait0": float((w == 0).mean()),
                     "max_wait": int(w.max()), "n": int(len(w))})
    for k in range(KMAX + 1):
        rows[k]["drop"] = None if k == 0 else rows[k - 1]["mean_wait"] - rows[k]["mean_wait"]
    d = [rows[k]["drop"] for k in range(1, KMAX + 1)]
    summ = {"setting": label, "per_h": per_h, "length": length,
            "mean_k0": rows[0]["mean_wait"], "mean_k6": rows[KMAX]["mean_wait"],
            "total_drop_0_to_6": rows[0]["mean_wait"] - rows[KMAX]["mean_wait"],
            "drop_1st": d[0], "drop_6th": d[-1], "ratio_1st_over_6th": d[0] / d[-1],
            "drops_all_positive": all(x > 0 for x in d),
            "drops_decreasing": all(d[i] > d[i + 1] for i in range(len(d) - 1)),
            "share_of_total_drop_by_1st": d[0] / (rows[0]["mean_wait"] - rows[KMAX]["mean_wait"])}
    return rows, summ


def write_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows:
            w.writerow([("" if r[k] is None else (" ".join(f"{b:g}" for b in r[k]) if isinstance(r[k], list) else r[k]))
                        for k in keys])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    main_rows, main_s = series("共通の場（20往復・120m・等間隔）", F)
    out["main"] = {"rows": main_rows, "summary": main_s,
                   "segment_len_m": [LENGTH / (k + 1) for k in range(KMAX + 1)]}
    print("main", round(time.time() - t0, 1))

    robust_rows, robust_s = [], [main_s]
    for label, kw in (("40往復", dict(per_h=40)), ("通路200m", dict(length=200.0)),
                      ("入口に寄せる（60×j÷(k＋1)）", dict(place=entrance_bays))):
        rows, s = series(label, F, **kw)
        robust_rows += rows; robust_s.append(s)
        print(label, round(time.time() - t0, 1))
    for k in range(1, 6):
        seed = NO * 100 + k
        rows, s = series(f"場の種{seed}", make_field(seed=seed))
        s["seed"] = seed
        robust_rows += rows; robust_s.append(s)
    print("seeds", round(time.time() - t0, 1))
    out["robust"] = {"summary": robust_s, "rows": robust_rows}

    seed_ratio = [s["ratio_1st_over_6th"] for s in robust_s if "seed" in s]
    out["seed_ratio_range"] = [min(seed_ratio), max(seed_ratio)]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["setting", "k", "bays_m", "mean_wait", "drop", "mean_wait_go", "mean_wait_back", "share_wait0", "max_wait", "n"]
    write_csv(RES / "by_k.csv", main_rows, keys)
    write_csv(DATA / "by_k_settings.csv", main_rows + robust_rows, keys)
    write_csv(RES / "robust.csv", robust_s, ["setting", "per_h", "length", "mean_k0", "mean_k6", "total_drop_0_to_6", "drop_1st", "drop_6th",
                                            "ratio_1st_over_6th", "drops_all_positive", "drops_decreasing",
                                            "share_of_total_drop_by_1st"])

    # ---- 図1：k ごとの平均の待ち ----
    ks = np.arange(KMAX + 1)
    mw = [r["mean_wait"] for r in main_rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(ks, mw, color=BLUE, width=0.6)
    for k, v in zip(ks, mw):
        ax.text(k, v + 0.4, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}か所" for k in ks])
    ax.set_ylabel("1回あたりの待ち時間の平均（秒）"); ax.set_ylim(0, max(mw) * 1.15)
    ax.set_title("すれ違える場所を等間隔に増やしたときの待ち時間（120m・1時間20往復）")
    save(fig, f"a{NO}_mean_wait_by_k.png", SRC + "。30日・9,575台の平均（待たなかった車の0秒も入れる）")

    # ---- 図2：k か所目で減る待ち時間 ----
    d = [r["drop"] for r in main_rows[1:]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(ks[1:], d, color=ORANGE, width=0.6)
    for k, v in zip(ks[1:], d):
        ax.text(k, v + 0.2, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(ks[1:]); ax.set_xticklabels([f"{k}か所目" for k in ks[1:]])
    ax.set_ylabel("足したことで減る待ち時間（秒）"); ax.set_ylim(0, max(d) * 1.15)
    ax.set_title(f"1か所目の減りは6か所目の{main_s['ratio_1st_over_6th']:.2f}倍")
    save(fig, f"a{NO}_drop_by_kth.png", SRC + "。k か所目の減り＝（k−1か所の平均）−（kか所の平均）")

    # ---- 図3：置き方を変えた確かめ（k ごとの平均を k＝0 の値で割る） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    styles = [(main_s["setting"], main_rows, BLUE, "-", 2.2)]
    for s, col in zip(robust_s[1:4], (ORANGE, GREEN, INK)):
        styles.append((s["setting"], [r for r in robust_rows if r["setting"] == s["setting"]], col, "-", 1.5))
    for i, s in enumerate(robust_s[4:]):
        styles.append((("場の種248501〜248505" if i == 0 else None),
                       [r for r in robust_rows if r["setting"] == s["setting"]], GRAY, "--", 1.0))
    for label, rows, col, ls, lw in styles:
        y = [r["mean_wait"] / rows[0]["mean_wait"] * 100 for r in rows]
        ax.plot(ks, y, color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=label)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}か所" for k in ks])
    ax.set_ylabel("すれ違える場所なしを100とした待ち時間"); ax.set_ylim(0, 105)
    ax.set_title("どの置き方でも、減りの大半は1か所目で起きる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, f"a{NO}_robust.png", SRC + "。確かめの場の種は make_field(seed=248501〜248505)")

    out_sec = round(time.time() - t0, 1)
    print("sec", out_sec, "ratio", main_s["ratio_1st_over_6th"])


if __name__ == "__main__":
    main()
