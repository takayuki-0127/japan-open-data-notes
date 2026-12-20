"""2486 行きと帰りの車の数が7対3に偏ると、5対5のときより待ち時間は何%増えるのか、減るのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・すれ違える場所なし・先に待ち始めた方が先・30日。
合計は1時間40台（20往復分）のまま、5対5＝行き20・帰り20、7対3＝行き28・帰り12（run(F, 28, 12)）。
数える量＝1回あたりの待ち時間の平均（0秒も入れる）の増減（%）。向きごとの平均も並べる。
確かめ：3対7（行き12・帰り28）、6対4・8対2（と4対6・2対8）、合計60台（30・30 と 42・18）、
1対9〜9対1 の並び、場の種を変える（make_field(seed=248601〜248605)）。
足した物差し：向かい合う組の数の目安＝行きの台数×帰りの台数（5対5を1とした比）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2486×100+k）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS)

NO = 2486
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def measure(field, go, back, label=""):
    r = run(field, go, back)
    w = r["wait"].astype(float); g = r["dir"] == 1
    return {"label": label, "go_per_h": go, "back_per_h": back, "total_per_h": go + back,
            "n": int(len(w)), "n_go": int(g.sum()), "n_back": int((~g).sum()),
            "mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_wait0": float((w == 0).mean()), "share_waited_go": float((w[g] > 0).mean()),
            "share_waited_back": float((w[~g] > 0).mean()), "max_wait": int(w.max()),
            "wait_day_min": float(w.sum() / DAYS / 60),
            "pair_product": go * back}


def add_vs(row, base):
    row["pct_vs_base"] = 100 * (row["mean_wait"] / base["mean_wait"] - 1)
    row["base_mean_wait"] = base["mean_wait"]
    row["pair_product_ratio"] = row["pair_product"] / base["pair_product"]
    return row


def write_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, "") for k in keys])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    b55 = measure(F, 20, 20, "5対5")
    b55 = add_vs(b55, b55)
    r73 = add_vs(measure(F, 28, 12, "7対3"), b55)
    r37 = add_vs(measure(F, 12, 28, "3対7"), b55)
    out["main"] = {"split_5_5": b55, "split_7_3": r73, "split_3_7": r37}
    print("main", round(time.time() - t0, 1))

    # 1対9〜9対1（合計40台）
    sweep = []
    for go in range(4, 37, 4):
        r = b55 if go == 20 else add_vs(measure(F, go, 40 - go, f"{go // 4}対{10 - go // 4}"), b55)
        sweep.append(r)
    out["sweep_total40"] = sweep
    print("sweep", round(time.time() - t0, 1))

    # 合計60台
    b60 = measure(F, 30, 30, "合計60台 5対5"); b60 = add_vs(b60, b60)
    r60 = add_vs(measure(F, 42, 18, "合計60台 7対3"), b60)
    r60b = add_vs(measure(F, 18, 42, "合計60台 3対7"), b60)
    out["total60"] = [b60, r60, r60b]

    # 場の種を変える
    seeds = []
    for k in range(1, 6):
        seed = NO * 100 + k
        Fk = make_field(seed=seed)
        a = measure(Fk, 20, 20, f"場の種{seed} 5対5"); a = add_vs(a, a)
        b = add_vs(measure(Fk, 28, 12, f"場の種{seed} 7対3"), a)
        c = add_vs(measure(Fk, 12, 28, f"場の種{seed} 3対7"), a)
        seeds += [a, b, c]
    out["seeds"] = seeds
    p73 = [r["pct_vs_base"] for r in seeds if r["label"].endswith("7対3")]
    p37 = [r["pct_vs_base"] for r in seeds if r["label"].endswith("3対7")]
    out["seed_pct_range"] = {"7対3": [min(p73), max(p73)], "3対7": [min(p37), max(p37)]}
    print("seeds", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["label", "go_per_h", "back_per_h", "n", "n_go", "n_back", "mean_wait", "pct_vs_base", "mean_wait_go",
            "mean_wait_back", "share_wait0", "share_waited_go", "share_waited_back", "max_wait", "wait_day_min",
            "pair_product_ratio"]
    write_csv(RES / "main_5_5_vs_7_3.csv", [b55, r73, r37], keys)
    write_csv(RES / "robust.csv", [b60, r60, r60b] + seeds, keys)
    write_csv(DATA / "split_sweep_total40.csv", sweep, keys)

    # ---- 図1：5対5・7対3・3対7 の全体と向きごとの平均 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    rows = [b55, r73, r37]
    x = np.arange(3); wdt = 0.26
    for j, (key, col, lab) in enumerate((("mean_wait", BLUE, "全体"), ("mean_wait_go", ORANGE, "行き（荷あり）"),
                                         ("mean_wait_back", GREEN, "帰り（空）"))):
        v = [r[key] for r in rows]
        ax.bar(x + (j - 1) * wdt, v, width=wdt, color=col, label=lab)
        for xi, vi in zip(x + (j - 1) * wdt, v):
            ax.text(xi, vi + 0.4, f"{vi:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['label']}\n（行き{r['go_per_h']}・帰り{r['back_per_h']}台／時）" for r in rows])
    ax.set_ylabel("1回あたりの待ち時間の平均（秒）")
    ax.set_ylim(0, max(max(r["mean_wait_go"], r["mean_wait_back"]) for r in rows) * 1.18)
    ax.set_title(f"7対3では全体の待ちが5対5より{-r73['pct_vs_base']:.2f}%短い（合計1時間40台）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    save(fig, f"a{NO}_split_main.png", SRC + "。すれ違える場所なし・先に待ち始めた方が先")

    # ---- 図2：1対9〜9対1 の並び ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    sh = [r["go_per_h"] / 40 * 10 for r in sweep]
    ax.plot(sh, [r["mean_wait"] for r in sweep], color=BLUE, marker="o", lw=2, label="全体")
    ax.plot(sh, [r["mean_wait_go"] for r in sweep], color=ORANGE, marker="o", lw=1.3, label="行き（荷あり）")
    ax.plot(sh, [r["mean_wait_back"] for r in sweep], color=GREEN, marker="o", lw=1.3, label="帰り（空）")
    ax.set_xticks(sh); ax.set_xticklabels([r["label"] for r in sweep])
    ax.set_xlabel("行き対帰りの台数（合計1時間40台）")
    ax.set_ylabel("1回あたりの待ち時間の平均（秒）"); ax.set_ylim(0, None)
    ax.set_title("合計40台の中では5対5の待ちがいちばん長かった")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_split_sweep.png", SRC + "。同じ場の乱数を台数に合わせて伸び縮みさせて使う")

    # ---- 図3：増減の割合の確かめ ----
    labs, vals, cols = [], [], []
    for r in [r73, r37, r60, r60b]:
        labs.append(r["label"] if not r["label"].startswith("合計") else r["label"].replace("合計60台 ", "60台 "))
        vals.append(r["pct_vs_base"]); cols.append(BLUE)
    for r in seeds:
        if r["label"].endswith("5対5"):
            continue
        labs.append(r["label"].replace("場の種", "種")); vals.append(r["pct_vs_base"]); cols.append(GRAY)
    labs[0] = "7対3（共通の場）"; labs[1] = "3対7（共通の場）"
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.65)
    for yi, v in zip(y, vals):
        ax.text(v - 0.6, yi, f"{v:.2f}%", ha="right", va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(min(vals) * 1.3, 2)
    ax.set_xlabel("5対5と比べた待ち時間の平均の増減（%）")
    ax.set_title("どの確かめでも偏ると全体の待ちは減った")
    save(fig, f"a{NO}_split_robust.png", SRC + "。種＝make_field(seed=248601〜248605)、60台＝合計1時間60台")

    print("sec", round(time.time() - t0, 1), r73["pct_vs_base"], r37["pct_vs_base"])


if __name__ == "__main__":
    main()
