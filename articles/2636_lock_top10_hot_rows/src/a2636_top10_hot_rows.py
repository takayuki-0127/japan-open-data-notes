"""2636 よく触る上位10件のデータに処理の2割が集まると、1件ずつのロックにしても、待った件の何%がその10件で起きるのか？（ロックの待ち）

企画153の共通の場（場の種2625）のまま：1秒400件・1時間・触るデータ1件・1件ずつのロック（来た順に並んで待つ）。
上位10件＝よく触る順0〜9（番号 5372・5029・3290…）。待った件＝待ちが0より大きい件。
式：データ i で待つ件の割合は、その使われている割合（使われている割合0.8×触る割合 p_i）なので、
    待った件のうち上位10件の割合＝Σ_{上位10} p_i²÷Σ p_i²。
確かめ：いちばん上の1件・上位100件、塊100個のロック、偏りの強さ s＝0.7・1.1、1秒200件。場面の乱数は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, popularity, rank_to_item, field_check, FIELD_EXPECTED,
                    round_half_up, BLOCK, N_ITEMS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2636
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（1時間、乱数 seed 2625）"
r4 = lambda x: round_half_up(float(x), 4)
TOPS = (1, 10, 100)


def measure(F, s=0.9, block=False):
    rk = F["rank"][:, 0]
    key = F["item"][:, 0] // BLOCK if block else F["item"][:, 0]
    w = fifo_single(F["t"], F["S"], key)["wait"]
    wd = w > 0
    p = popularity(s)
    res = {"rate": F["rate"], "s": s, "lock": "block100" if block else "row", "n_tx": int(len(w)),
           "n_waited": int(wd.sum()), "waited_pct": r4(wd.mean() * 100)}
    for k in TOPS:
        top = rk < k
        res[f"top{k}_tx_pct"] = r4(top.mean() * 100)
        res[f"top{k}_formula_tx_pct"] = r4(p[:k].sum() * 100)
        res[f"top{k}_waited_share_pct"] = r4(top[wd].mean() * 100)
        res[f"top{k}_waittime_share_pct"] = r4(w[top].sum() / w.sum() * 100)
        if not block:
            res[f"top{k}_formula_waited_share_pct"] = r4((p[:k] ** 2).sum() / (p ** 2).sum() * 100)
        res[f"top{k}_waited_pct_inside"] = r4(wd[top].mean() * 100)
        res[f"rest{k}_waited_pct_inside"] = r4(wd[~top].mean() * 100)
    return res, rk, w


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field(400)
    m, rk, w = measure(F)
    out["main"] = m
    p = popularity()
    r2i = rank_to_item()

    # data：よく触る順ごと（上位100件）
    wd = w > 0
    ntx = np.bincount(rk, minlength=N_ITEMS); nwd = np.bincount(rk[wd], minlength=N_ITEMS)
    wt = np.bincount(rk, weights=w, minlength=N_ITEMS)
    p2 = p ** 2 / (p ** 2).sum()
    drows = [{"rank": int(r + 1), "item": int(r2i[r]), "touch_share_pct": r4(p[r] * 100), "n_tx": int(ntx[r]),
              "n_waited": int(nwd[r]), "waited_pct_inside": r4(nwd[r] / ntx[r] * 100),
              "share_of_waited_pct": r4(nwd[r] / wd.sum() * 100), "formula_share_of_waited_pct": r4(p2[r] * 100),
              "wait_total_ms": r4(wt[r])} for r in range(100)]
    wcsv(DATA / "by_rank_top100.csv", drows)
    cum_tx = np.cumsum(ntx) / ntx.sum() * 100
    cum_wd = np.cumsum(nwd) / nwd.sum() * 100
    cum_f = np.cumsum(p2) * 100
    del w, wd

    robust = {"row_s0.9_400": m}
    robust["block100_s0.9_400"] = measure(F, block=True)[0]
    del F
    for s in (0.7, 1.1):
        robust[f"row_s{s}_400"] = measure(make_field(400, s=s), s=s)[0]
    robust["row_s0.9_200"] = measure(make_field(200))[0]
    out["robust"] = {k: v for k, v in robust.items() if k != "row_s0.9_400"}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    labels = {"row_s0.9_400": "1件ずつ・偏り0.9・1秒400件", "block100_s0.9_400": "塊100個・偏り0.9・1秒400件",
              "row_s0.7_400": "1件ずつ・偏り0.7・1秒400件", "row_s1.1_400": "1件ずつ・偏り1.1・1秒400件",
              "row_s0.9_200": "1件ずつ・偏り0.9・1秒200件"}
    rrows = []
    for c, v in robust.items():
        d = {"case": c, "label": labels[c], "rate": v["rate"], "s": v["s"], "lock": v["lock"], "waited_pct": v["waited_pct"]}
        for k in TOPS:
            d[f"top{k}_tx_pct"] = v[f"top{k}_tx_pct"]
            d[f"top{k}_waited_share_pct"] = v[f"top{k}_waited_share_pct"]
            d[f"top{k}_formula_waited_share_pct"] = v.get(f"top{k}_formula_waited_share_pct", "")
        rrows.append(d)
    wcsv(RES / "robust.csv", rrows)

    # 図1：処理の割合と待った件の割合（上位1・10・100件）
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    xb = np.arange(3); wdt = 0.27
    a = [m[f"top{k}_tx_pct"] for k in TOPS]
    b = [m[f"top{k}_waited_share_pct"] for k in TOPS]
    c = [m[f"top{k}_formula_waited_share_pct"] for k in TOPS]
    ax.bar(xb - wdt, a, wdt, color=GRAY, label="触った処理のうちの割合")
    ax.bar(xb, b, wdt, color=ORANGE, label="待った件のうちの割合（数えた値）")
    ax.bar(xb + wdt, c, wdt, color=LIGHT, label="同（式：Σ上位 p²÷Σ p²）")
    for xx, v in list(zip(xb - wdt, a)) + list(zip(xb, b)) + list(zip(xb + wdt, c)):
        ax.text(xx, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb); ax.set_xticklabels(["いちばん上の1件", "上位10件", "上位100件"])
    ax.set_ylabel("割合（%）"); ax.set_ylim(0, 118)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("1件ずつのロック・1秒400件：よく触るデータに待ちが集まる", pad=18)
    save(fig, f"a{NO}_top_share.png", SRC + "。1秒400件・触るデータ1件・1件ずつのロック")

    # 図2：よく触る順の上から何件までで、処理と待った件の何%か（累積）
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    xr = np.arange(1, N_ITEMS + 1)
    ax.plot(xr, cum_tx, color=GRAY, label="触った処理（累積）")
    ax.plot(xr, cum_wd, color=ORANGE, label="待った件（累積、数えた値）")
    ax.plot(xr, cum_f, color=INK, ls=":", lw=1.2, label="待った件（式）")
    ax.axvline(10, color=BLUE, lw=0.8, ls="--")
    ax.text(11, 8, "上位10件", color=BLUE, fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(1, N_ITEMS); ax.set_ylim(0, 102)
    ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("よく触る順の上から何件まで（対数目盛）"); ax.set_ylabel("累積の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("触る割合は少しずつ積み上がるが、待った件は上の数件で埋まる")
    save(fig, f"a{NO}_cum_by_rank.png", SRC + "。1秒400件・1件ずつのロック")

    # 図3：置き方を変えた確かめ（上位10件）
    order = ["row_s0.7_400", "row_s0.9_400", "row_s1.1_400", "row_s0.9_200", "block100_s0.9_400"]
    short = ["偏り0.7\n400件", "偏り0.9\n400件", "偏り1.1\n400件", "偏り0.9\n200件", "塊100個\n偏り0.9・400件"]
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    xb = np.arange(len(order)); wdt = 0.36
    a = [robust[o]["top10_tx_pct"] for o in order]
    b = [robust[o]["top10_waited_share_pct"] for o in order]
    ax.bar(xb - wdt / 2, a, wdt, color=GRAY, label="上位10件を触った処理の割合")
    ax.bar(xb + wdt / 2, b, wdt, color=ORANGE, label="待った件のうち上位10件の割合")
    for xx, v in list(zip(xb - wdt / 2, a)) + list(zip(xb + wdt / 2, b)):
        ax.text(xx, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb); ax.set_xticklabels(short, fontsize=9); ax.set_ylabel("割合（%）"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("置き方を変えた確かめ（上位10件）", pad=18)
    save(fig, f"a{NO}_robust.png", SRC + "。偏り＝よく触る順 k 番目の重み k^(−s) の s。塊100個は塊のロックで、上位10件を触った件を数えた")
    print(out["field_check"]["all_equal"], json.dumps({k: m[k] for k in ("top10_tx_pct", "top10_waited_share_pct", "top10_formula_waited_share_pct")}))


if __name__ == "__main__":
    main()
