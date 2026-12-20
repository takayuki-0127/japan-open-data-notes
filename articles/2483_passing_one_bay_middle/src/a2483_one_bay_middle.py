"""2483 120mの通路の真ん中にすれ違える場所を1か所足すと、待ち時間は何%減るのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・1時間20往復・先に待ち始めた方が先のまま、
すれ違える場所なし と 60m に1か所（bays=[60]）で、1回あたりの待ち時間の平均の減り（%）を数える。
確かめ：40往復でも同じ比べ、1か所を30・90m に置く（10〜110m を10mずつ並べる）、通路200m の真ん中（100m）、
場の種を変える（make_field(seed=248301〜248305)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2483×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS)

NO = 2483
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def stats(r):
    w = r["wait"].astype(float); g = r["dir"] == 1
    return {"mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_waited": float((w > 0).mean()), "q90": float(q_inv(w, 0.9)), "max_wait": int(w.max()),
            "wait_day_min": float(w.sum() / DAYS / 60)}


def compare(F, trips=20, length=120, bay=60, label=""):
    a = stats(run(F, trips, length=length)); b = stats(run(F, trips, length=length, bays=(bay,)))
    return {"variant": label, "trips_per_h": trips, "length": length, "bay_m": bay,
            "none_mean": a["mean_wait"], "bay_mean": b["mean_wait"],
            "cut_sec": a["mean_wait"] - b["mean_wait"], "cut_pct": (1 - b["mean_wait"] / a["mean_wait"]) * 100,
            "none_go": a["mean_wait_go"], "bay_go": b["mean_wait_go"], "none_back": a["mean_wait_back"], "bay_back": b["mean_wait_back"],
            "none_share_waited": a["share_waited"], "bay_share_waited": b["share_waited"],
            "none_q90": a["q90"], "bay_q90": b["q90"], "none_max": a["max_wait"], "bay_max": b["max_wait"],
            "none_day_min": a["wait_day_min"], "bay_day_min": b["wait_day_min"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な比べ：20往復、なし と 60m ----
    m20 = compare(F, 20, label="20往復・真ん中60m")
    m40 = compare(F, 40, label="40往復・真ん中60m")
    out["main"] = m20
    out["trips40"] = m40
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：置く位置（10〜110m、10mずつ）、20・40往復 ----
    by_pos = []
    for tr in (20, 40):
        none = stats(run(F, tr))["mean_wait"]
        for x in range(10, 120, 10):
            b = stats(run(F, tr, bays=(x,)))
            by_pos.append({"trips_per_h": tr, "bay_m": x, "none_mean": none, "bay_mean": b["mean_wait"],
                           "cut_pct": (1 - b["mean_wait"] / none) * 100,
                           "bay_go": b["mean_wait_go"], "bay_back": b["mean_wait_back"]})
    out["by_pos"] = by_pos
    print("pos", round(time.time() - t0, 1))

    # ---- 確かめ2：通路200m の真ん中、場の種 ----
    robust = [m20, m40,
              compare(F, 20, bay=30, label="20往復・30m"), compare(F, 20, bay=90, label="20往復・90m"),
              compare(F, 20, length=200, bay=100, label="通路200m・真ん中100m")]
    for k in range(1, 6):
        seed = NO * 100 + k
        robust.append(compare(make_field(seed=seed), 20, label=f"場の種{seed}"))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "by_bay_position.csv", by_pos)

    # ---- 図1：なし と 真ん中1か所（20・40往復、行き・帰り） ----
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, m, tr in ((axs[0], m20, 20), (axs[1], m40, 40)):
        x = np.arange(3); wd = 0.36
        v0 = [m["none_mean"], m["none_go"], m["none_back"]]; v1 = [m["bay_mean"], m["bay_go"], m["bay_back"]]
        ax.bar(x - wd / 2, v0, wd, color=GRAY, label="すれ違える場所なし")
        ax.bar(x + wd / 2, v1, wd, color=BLUE, label="真ん中（60m）に1か所")
        top = max(v0) * 1.18
        for xi, v in zip(x - wd / 2, v0):
            ax.text(xi, v + top * 0.01, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
        for xi, v in zip(x + wd / 2, v1):
            ax.text(xi, v + top * 0.01, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(["全部", "行き", "帰り"])
        ax.set_ylim(0, top); ax.set_ylabel("待ち時間の平均（秒）")
        ax.set_title(f"1時間{tr}往復：{m['cut_pct']:.2f}%減", fontsize=11)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("真ん中に1か所足すと、20往復で6割あまり、40往復で9割近く減った", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_none_vs_middle.png", SRC)

    # ---- 図2：置く位置 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for tr, c in ((20, BLUE), (40, ORANGE)):
        rows = [x for x in by_pos if x["trips_per_h"] == tr]
        xs = [x["bay_m"] for x in rows]; ys = [x["cut_pct"] for x in rows]
        ax.plot(xs, ys, "o-", color=c, label=f"1時間{tr}往復")
        for xx, yy in zip(xs, ys):
            if xx in (30, 60, 90):
                ax.text(xx, yy + 1.5, f"{yy:.1f}%", ha="center", va="bottom", fontsize=8.5, color=c)
    ax.set_xlabel("すれ違える場所の位置（入口からの距離 m、通路120m）"); ax.set_ylabel("なしと比べた待ち時間の平均の減り（%）")
    ax.set_xticks(range(10, 120, 10)); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, loc="lower center")
    ax.set_title("10mおきに置くと、真ん中の60mがいちばん大きく減った")
    save(fig, f"a{NO}_by_position.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    labs = [x["variant"] for x in robust]; vals = [x["cut_pct"] for x in robust]
    yy = np.arange(len(robust))[::-1]
    ax.barh(yy, vals, color=[BLUE] + [GRAY] * (len(robust) - 1))
    for y, v in zip(yy, vals):
        ax.text(v + 1, y, f"{v:.2f}%", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlim(0, 100); ax.set_xlabel("なしと比べた待ち時間の平均の減り（%）")
    ax.set_title("置き方を変えた確かめ")
    save(fig, f"a{NO}_robust.png", SRC + "。場の種を変えた5通りは make_field(seed=248301〜248305)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
