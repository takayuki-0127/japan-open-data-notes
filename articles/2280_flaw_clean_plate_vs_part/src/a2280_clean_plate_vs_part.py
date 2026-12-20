"""2280 板1枚に欠点が1つもない割合から部品の良品の割合を見込むと、本当の良品の割合よりどれだけ低く見るのか？（板の欠点）

企画124の共通の場（場の種2277）を使う。
読み違い（主）：欠点が1つもない板の割合を、そのまま20cm 角の部品の良品の割合と読む。
正しいやり方の照らし：面積の比で割り戻す読み方（板の割合の（部品の面積÷板の面積）乗。20cm なら1/50乗）。
確かめ：40cm（0.08乗）ほか10〜50cm、かたまって集まる欠点の場（clus）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, part_counts, formula_good, field_check, FIELD_EXPECTED, PLATES,
                    PLATE_AREA, MEAN_DEFECTS, PART_SIZES_CM, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2280
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def row(f, name, a_cm):
    clean = float(np.mean(f["n"] == 0))
    e = (a_cm * 10.0) ** 2 / PLATE_AREA            # 部品の面積÷板の面積
    good = float(np.mean(part_counts(f, a_cm) == 0))
    root = clean ** e
    return {"field": name, "part_cm": a_cm, "area_frac": e, "clean_plates": int(np.sum(f["n"] == 0)),
            "clean_plate_pct": 100 * clean, "good_pct": 100 * good,
            "naive_minus_good_pt": 100 * (clean - good),
            "root_pct": 100 * root, "root_minus_good_pt": 100 * (root - good),
            "formula_clean_pct": 100 * float(np.exp(-MEAN_DEFECTS)), "formula_good_pct": 100 * formula_good(MEAN_DEFECTS, a_cm),
            "formula_root_pct": 100 * float(np.exp(-MEAN_DEFECTS)) ** e}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R, C = F["rand"], F["clus"]

    rows = [row(R, "rand", a) for a in PART_SIZES_CM] + [row(C, "clus", a) for a in PART_SIZES_CM]
    get = {(x["field"], x["part_cm"]): x for x in rows}
    r20, c20, r40, c40 = get[("rand", 20)], get[("clus", 20)], get[("rand", 40)], get[("clus", 40)]
    out["main"] = {"rand_20cm": r20, "clus_20cm": c20,
                   "rand_naive_low_by_pt": r20["good_pct"] - r20["clean_plate_pct"],
                   "rand_good_over_clean": r20["good_pct"] / r20["clean_plate_pct"],
                   "clus_naive_low_by_pt": c20["good_pct"] - c20["clean_plate_pct"]}
    out["check_40cm"] = {"rand_40cm": r40, "clus_40cm": c40}
    out["by_size"] = rows
    # 1枚の欠点の数の分布
    mx = int(max(R["n"].max(), C["n"].max()))
    hr, hc = np.bincount(R["n"], minlength=mx + 1), np.bincount(C["n"], minlength=mx + 1)
    out["defects_per_plate"] = {"rand_mean": float(R["n"].mean()), "clus_mean": float(C["n"].mean()),
                                "rand_var": float(R["n"].var()), "clus_var": float(C["n"].var()),
                                "rand_max": int(R["n"].max()), "clus_max": int(C["n"].max()),
                                "rand_ge10_pct": float(100 * np.mean(R["n"] >= 10)),
                                "clus_ge10_pct": float(100 * np.mean(C["n"] >= 10))}
    print("main", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "by_size.csv", rows)
    wcsv(DATA / "defects_per_plate_dist.csv",
         [{"defects": k, "rand_plates": int(hr[k]), "clus_plates": int(hc[k])} for k in range(mx + 1)])

    # ---- 図1：板の割合と部品の割合（20cm） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    labs = ["でたらめに散らばる", "かたまって集まる"]
    xs = np.arange(2); w = 0.26
    v1 = [r20["clean_plate_pct"], c20["clean_plate_pct"]]
    v2 = [r20["root_pct"], c20["root_pct"]]
    v3 = [r20["good_pct"], c20["good_pct"]]
    for off, v, col, lb in ((-w, v1, GRAY, "欠点が1つもない板の割合（そのまま読む）"),
                            (0, v2, LIGHT, "板の割合の1/50乗（面積の比で割り戻す）"),
                            (w, v3, BLUE, "20cm 角の部品の本当の良品の割合")):
        ax.bar(xs + off, v, width=w * 0.95, color=col, label=lb)
        for i, vv in enumerate(v):
            ax.text(i + off, vv + 1.2, f"{vv:.3f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(labs)
    ax.set_ylabel("割合（%）"); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20))
    ax.set_title("板の割合をそのまま読むと、部品の良品の割合を大きく低く見る", fontsize=12)
    ax.legend(fontsize=8.8, frameon=False, loc="upper left")
    save(fig, f"a{NO}_plate_vs_part.png", SRC)

    # ---- 図2：割り戻しと本当の割合の差（大きさごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    A = np.array(PART_SIZES_CM)
    dr = [get[("rand", a)]["root_minus_good_pt"] for a in A]
    dc = [get[("clus", a)]["root_minus_good_pt"] for a in A]
    ax.axhline(0, color=INK, lw=0.8)
    ax.plot(A, dr, "o-", color=BLUE, ms=7, label="でたらめに散らばる")
    ax.plot(A, dc, "s-", color=GREEN, ms=7, label="かたまって集まる")
    for a, y1, y2 in zip(A, dr, dc):
        ax.annotate(f"{y1:+.3f}", (a, y1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=BLUE)
        ax.annotate(f"{y2:+.3f}", (a, y2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=GREEN)
    ax.set_xticks(A); ax.set_xticklabels([f"{a}cm 角\n（{(a * 10) ** 2 / PLATE_AREA:g}乗）" for a in A], fontsize=9)
    ax.set_xlabel("部品の大きさ（板の割合を何乗するか）")
    ax.set_ylabel("割り戻した値 − 本当の良品の割合（ポイント）")
    ax.set_ylim(-0.5, max(dr + dc) + 1.0)
    ax.set_title("面積の比で割り戻す読み方は、かたまって集まると高く出る", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_root_minus_good.png", SRC)

    # ---- 図3：1枚の欠点の数の分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    k = np.arange(0, 21)
    ax.bar(k - 0.2, 100 * hr[k] / PLATES, width=0.4, color=BLUE, label=f"でたらめに散らばる（平均{R['n'].mean():.4f}個）")
    ax.bar(k + 0.2, 100 * hc[k] / PLATES, width=0.4, color=GREEN, label=f"かたまって集まる（平均{C['n'].mean():.4f}個）")
    ax.text(-0.45, 100 * hr[0] / PLATES, f"{100 * hr[0] / PLATES:.3f}%", ha="right", va="center", fontsize=8.5, color=BLUE)
    ax.set_xlim(-2.0, 20.8)
    ax.text(0.2, 100 * hc[0] / PLATES + 0.8, f"{100 * hc[0] / PLATES:.3f}%", ha="center", fontsize=8.5, color=GREEN)
    ax.set_xticks(k)
    ax.set_xlabel("1枚の板の欠点の数（20個まで）"); ax.set_ylabel("板の割合（%）")
    ax.set_ylim(0, 42)
    ax.set_title("平均は同じ約4個でも、欠点が1つもない板の割合は大きく違う", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, f"a{NO}_defects_per_plate.png", SRC)
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
