"""2711 縮める割合を70%から80%に上げると使える回数は何倍になり、10%から20%に上げたときと何倍違うのか？（技の待ち時間）

企画160の共通の場（場の種2709）の100,000回の戦いの長さを使う。技3（待ち時間20秒）を1つだけ見て、
縮める割合10・20・70・80%の使える回数の平均を出し、70→80% と 10→20% の倍率とその比を数える。
確かめに、縮める割合0〜70% から10ポイント上げたときの倍率（1%刻み）、技1〜技4、長さを固定、場の作り直しを数える。
この場面は新しい乱数を使わない。場の作り直しの種は 271101〜271105。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, reduced_ms, field_check, FIELD_EXPECTED, CD_MS, SKILLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2711
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の技に待ち時間があるゲーム、共通の場の乱数 seed 2709"
CD3 = 20000


def cd_at(cd, r):
    """縮める割合 r（整数%）の待ち時間（ms）"""
    return int(reduced_ms(cd, (100 - r) / 100))


def means(L, cd, rs=(10, 20, 70, 80)):
    return {r: float(uses_alone(L, cd_at(cd, r)).mean()) for r in rs}


def pair(L, cd):
    m = means(L, cd)
    hi, lo = m[80] / m[70], m[20] / m[10]
    return {"cd_ms": int(cd), "cd_10_20_70_80_ms": [cd_at(cd, r) for r in (10, 20, 70, 80)],
            "mean_10": m[10], "mean_20": m[20], "mean_70": m[70], "mean_80": m[80],
            "ratio_70to80": hi, "ratio_10to20": lo, "ratio_of_ratios": hi / lo,
            "formula_70to80": 0.3 / 0.2, "formula_10to20": 0.9 / 0.8, "formula_ratio_of_ratios": (0.3 / 0.2) / (0.9 / 0.8),
            "gain_uses_70to80": m[80] - m[70], "gain_uses_10to20": m[20] - m[10]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = make_field()["L_ms"]

    # ---- 主な値：技3 ----
    m = pair(L, CD3)
    # 戦いごとの比
    u10, u20, u70, u80 = [uses_alone(L, cd_at(CD3, r)) for r in (10, 20, 70, 80)]
    m["per_battle_ratio_70to80_mean"] = float((u80 / u70).mean())
    m["per_battle_ratio_10to20_mean"] = float((u20 / u10).mean())
    m["share_same_10to20_pct"] = float((u20 == u10).mean() * 100)
    m["share_same_70to80_pct"] = float((u80 == u70).mean() * 100)
    out["main"] = m

    # ---- 縮める割合 r から r＋10 に上げたときの倍率（技3、r＝0〜70、1%刻み） ----
    steps = []
    mean_by_r = {r: float(uses_alone(L, cd_at(CD3, r)).mean()) for r in range(0, 81)}
    for r in range(0, 71):
        steps.append({"from_pct": r, "to_pct": r + 10, "cd_from_ms": cd_at(CD3, r), "cd_to_ms": cd_at(CD3, r + 10),
                      "mean_from": mean_by_r[r], "mean_to": mean_by_r[r + 10],
                      "ratio": mean_by_r[r + 10] / mean_by_r[r], "formula_ratio": (100 - r) / (90 - r),
                      "gain_uses": mean_by_r[r + 10] - mean_by_r[r]})
    out["step10"] = steps
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：技1〜技4 ----
    by_skill = []
    for name, c in zip(SKILLS, CD_MS):
        r = pair(L, int(c)); r["skill"] = name
        by_skill.append(r)
    out["by_skill"] = by_skill

    # ---- 確かめ2：長さを固定（30・60・300秒）、技3 ----
    fixed = []
    for s in (30, 60, 120, 300):
        n = {r: int(uses_alone(s * 1000, cd_at(CD3, r))) for r in (10, 20, 70, 80)}
        fixed.append({"L_s": s, "uses_10": n[10], "uses_20": n[20], "uses_70": n[70], "uses_80": n[80],
                      "ratio_70to80": n[80] / n[70], "ratio_10to20": n[20] / n[10], "ratio_of_ratios": (n[80] / n[70]) / (n[20] / n[10])})
    out["fixed_L"] = fixed

    # ---- 確かめ3：場の作り直し（技3） ----
    ref = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        r = pair(Lk, CD3)
        ref.append({"seed": NO * 100 + k, "L_mean_s": float(Lk.mean() / 1000), "mean_10": r["mean_10"], "mean_20": r["mean_20"],
                    "mean_70": r["mean_70"], "mean_80": r["mean_80"], "ratio_70to80": r["ratio_70to80"],
                    "ratio_10to20": r["ratio_10to20"], "ratio_of_ratios": r["ratio_of_ratios"]})
    out["refield"] = ref
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["skill", "cd_ms", "mean_10", "mean_20", "mean_70", "mean_80", "ratio_70to80", "ratio_10to20", "ratio_of_ratios",
            "formula_70to80", "formula_10to20", "formula_ratio_of_ratios"]
    wcsv(RES / "by_skill.csv", [{k: r[k] for k in keys} for r in by_skill])
    wcsv(RES / "fixed_length.csv", fixed)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "step10_skill3.csv", steps)

    # ---- 図1：10ポイント上げたときの倍率（技3） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xr = [s["from_pct"] for s in steps]
    ax.plot(xr, [s["formula_ratio"] for s in steps], color=ORANGE, lw=1.4, ls="--", label="待ち時間の比（式どおり）（100−r）÷（90−r）")
    ax.plot(xr, [s["ratio"] for s in steps], color=BLUE, lw=1.6, label="100,000回の平均の回数の比")
    for r, lab in ((10, "10→20%"), (70, "70→80%")):
        v = steps[r]["ratio"]
        ax.scatter([r], [v], color=INK, zorder=3, s=18)
        ax.annotate(f"{lab}：{v:.4f}倍", (r, v), xytext=(r + 2, v + 0.12) if r < 50 else (r - 22, v - 0.04), fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(0, 70); ax.set_ylim(1.0, 1.6)
    ax.set_xlabel("上げる前の縮める割合 r（%）"); ax.set_ylabel("r から r＋10% に上げたときの倍率")
    ax.set_title("技3（20秒）：同じ10ポイントでも、上げる前の割合が高いほど効く")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_step10_ratio.png", SRC)

    # ---- 図2：技ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(4)
    v1 = [r["ratio_10to20"] for r in by_skill]; v2 = [r["ratio_70to80"] for r in by_skill]
    ax.bar(x - 0.18, v1, width=0.36, color=LIGHT, label="10→20%")
    ax.bar(x + 0.18, v2, width=0.36, color=BLUE, label="70→80%")
    for i in range(4):
        ax.text(x[i] - 0.18, v1[i] - 0.09, f"{v1[i]:.4f}", ha="center", fontsize=8.5, color=INK)
        ax.text(x[i] + 0.18, v2[i] - 0.09, f"{v2[i]:.4f}", ha="center", fontsize=8.5, color="white")
    ax.axhline(1.5, color=ORANGE, lw=1.0, ls="--", label="1.5倍（式どおり 70→80%）")
    ax.axhline(1.125, color=GRAY, lw=1.0, ls=":", label="1.125倍（式どおり 10→20%）")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}（{int(c) // 1000}秒）" for n, c in zip(SKILLS, CD_MS)])
    ax.set_ylim(0, 1.9); ax.set_ylabel("使える回数の平均の倍率")
    ax.set_title("縮める割合を10ポイント上げたときの倍率（技ごと）")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_ratio_by_skill.png", SRC + "。技1は待ち時間が動き1秒に当たる")

    # ---- 図3：縮める割合ごとの回数の平均（技3） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    rr = np.arange(0, 81)
    ax.plot(rr, [mean_by_r[r] for r in rr], color=BLUE, lw=1.6)
    for r in (10, 20, 70, 80):
        ax.scatter([r], [mean_by_r[r]], color=ORANGE, zorder=3, s=20)
        ax.text(r, mean_by_r[r] + 1.0, f"{r}%：{mean_by_r[r]:.3f}回", ha="center" if r < 80 else "right", fontsize=8.5)
    ax.set_xlim(0, 82); ax.set_ylim(0, 33)
    ax.set_xlabel("縮める割合（%）"); ax.set_ylabel("使える回数の平均")
    ax.set_title("技3（20秒）：縮める割合と使える回数の平均（100,000回）")
    save(fig, f"a{NO}_mean_by_cut.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
