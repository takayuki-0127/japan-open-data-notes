"""2710 待ち時間を10%縮める道具を4つ重ねるとき、足して40%にするのと掛けて約34%にするのとで、使える回数は何%違うのか？（技の待ち時間）

企画160の共通の場（場の種2709）の100,000回の戦いの長さを使う。技3（待ち時間20秒）を1つだけ見て、
10%の道具4つを足して重ねた待ち時間（40%→12,000ms）と掛けて重ねた待ち時間（34.39%→13,122ms）の使える回数を比べる。
この場面は新しい乱数を使わない（共通の場の道具の並びは使わない）。場の作り直しの種は 271001〜271005。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, reduced_ms, factor_add, factor_mul, field_check, FIELD_EXPECTED, CD_MS, SKILLS,
                    q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2710
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の技に待ち時間があるゲーム、共通の場の乱数 seed 2709"
CD3 = 20000
GRID = np.arange(300, 3001, dtype=np.int64) * 100   # 30.0〜300.0秒の0.1秒刻み（2,701通り）
L_FIX_S = [30, 45, 60, 90, 120, 180, 240, 300]


def compare(L, cd, pcts):
    fa, fm = float(factor_add(pcts)), float(factor_mul(pcts))
    pa, pm = int(reduced_ms(cd, fa)), int(reduced_ms(cd, fm))
    ua, um = uses_alone(L, pa), uses_alone(L, pm)
    d = ua - um
    return {"items_pct": list(pcts), "cd_ms": int(cd), "cut_add_pct": (1 - fa) * 100, "cut_mul_pct": (1 - fm) * 100,
            "cut_gap_points": (fm - fa) * 100,
            "cd_add_ms": pa, "cd_mul_ms": pm, "formula_rate_pct": (pm / pa - 1) * 100,
            "mean_add": float(ua.mean()), "mean_mul": float(um.mean()),
            "diff_of_means_pct": float((ua.mean() / um.mean() - 1) * 100),
            "diff_mean_uses": float(d.mean()),
            "per_battle_diff_mean_pct": float(((ua / um) - 1).mean() * 100),
            "per_battle_diff_q10_pct": float(q_inv((ua / um - 1) * 100, 0.1)),
            "per_battle_diff_q50_pct": float(q_inv((ua / um - 1) * 100, 0.5)),
            "per_battle_diff_q90_pct": float(q_inv((ua / um - 1) * 100, 0.9)),
            "share_same_pct": float((d == 0).mean() * 100), "share_add_more_pct": float((d > 0).mean() * 100),
            "share_mul_more_pct": float((d < 0).mean() * 100)}, ua, um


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

    # ---- 主な値：技3、10%×4 ----
    m, ua, um = compare(L, CD3, [10] * 4)
    m["fixed_L"] = [{"L_s": s, "uses_add": int(uses_alone(s * 1000, m["cd_add_ms"])), "uses_mul": int(uses_alone(s * 1000, m["cd_mul_ms"]))}
                    for s in L_FIX_S]
    vals, cnts = np.unique(ua - um, return_counts=True)
    m["diff_uses_dist"] = [{"diff_uses": int(v), "share_pct": float(c / len(L) * 100)} for v, c in zip(vals, cnts)]
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：技1〜技4（10%×4）と（20%×4） ----
    rows = []
    for pcts in ([10] * 4, [20] * 4):
        for name, c in zip(SKILLS, CD_MS):
            r = compare(L, int(c), pcts)[0]
            rows.append({"items": "×".join([f"{pcts[0]}%", "4"]), "skill": name, **{k: v for k, v in r.items() if k != "items_pct"}})
    out["by_skill"] = rows

    # ---- 確かめ2：場の作り直し（技3、10%×4） ----
    ref = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        r = compare(Lk, CD3, [10] * 4)[0]
        ref.append({"seed": NO * 100 + k, "L_mean_s": float(Lk.mean() / 1000), "mean_add": r["mean_add"], "mean_mul": r["mean_mul"],
                    "diff_of_means_pct": r["diff_of_means_pct"], "per_battle_diff_mean_pct": r["per_battle_diff_mean_pct"],
                    "share_same_pct": r["share_same_pct"]})
    out["refield"] = ref
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["items", "skill", "cd_ms", "cut_add_pct", "cut_mul_pct", "cut_gap_points", "cd_add_ms", "cd_mul_ms", "formula_rate_pct",
            "mean_add", "mean_mul", "diff_of_means_pct", "per_battle_diff_mean_pct", "share_same_pct"]
    wcsv(RES / "by_skill.csv", [{k: r[k] for k in keys} for r in rows])
    wcsv(RES / "refield.csv", ref)
    ga, gm = uses_alone(GRID, m["cd_add_ms"]), uses_alone(GRID, m["cd_mul_ms"])
    with open(DATA / "uses_by_length.csv", "w", encoding="utf-8") as f:
        f.write("L_s,uses_add,uses_mul,diff_pct\n")
        for x, p, q in zip(GRID, ga, gm):
            f.write(f"{x / 1000:.1f},{p},{q},{(p / q - 1) * 100:.6f}\n")

    # ---- 図1：戦いの長さごとの回数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.plot(GRID / 1000, ga, color=BLUE, lw=1.3, drawstyle="steps-post", label="足して40%（12.0秒）")
    ax.plot(GRID / 1000, gm, color=ORANGE, lw=1.3, drawstyle="steps-post", label="掛けて34.39%（13.122秒）")
    ax.set_xlim(30, 300); ax.set_ylim(0, max(ga) * 1.08)
    ax.set_xlabel("戦いの長さ（秒）"); ax.set_ylabel("使える回数")
    ax.set_title("技3（待ち時間20秒）に10%の道具を4つ：重ね方ごとの使える回数")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    save(fig, f"a{NO}_uses_by_length.png", SRC + "。0.1秒刻みの長さ")

    # ---- 図2：技ごとの式どおりと戦いの回数の差 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    r10 = [r for r in rows if r["items"] == "10%×4"]
    x = np.arange(4)
    v1 = [r["formula_rate_pct"] for r in r10]; v2 = [r["diff_of_means_pct"] for r in r10]
    ax.bar(x - 0.18, v1, width=0.36, color=LIGHT, label="待ち時間の比（式どおり、1秒あたり）")
    ax.bar(x + 0.18, v2, width=0.36, color=BLUE, label="100,000回の平均の回数の差")
    for i in range(4):
        ax.text(x[i] - 0.18, v1[i] + 0.15, f"{v1[i]:.2f}%", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.18, v2[i] + 0.15, f"{v2[i]:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}（{int(c) // 1000}秒）" for n, c in zip(SKILLS, CD_MS)])
    ax.set_ylim(0, 11.5); ax.set_ylabel("足した方が多い割合（%）")
    ax.set_title("10%の道具4つ：足した方が掛けた方より何%多く使えるか")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_diff_by_skill.png", SRC)

    # ---- 図3：戦いごとの回数の差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    dd = m["diff_uses_dist"]
    xs = [r["diff_uses"] for r in dd]; ys = [r["share_pct"] for r in dd]
    ax.bar(xs, ys, color=[GRAY if v == 0 else BLUE for v in xs], width=0.6)
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ + 0.8, f"{y_:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{v}回" for v in xs])
    ax.set_ylim(0, max(ys) * 1.18)
    ax.set_xlabel("戦いごとの回数の差（足した方−掛けた方）"); ax.set_ylabel("戦いの割合（%）")
    ax.set_title("技3：100,000回の戦いの回数の差")
    save(fig, f"a{NO}_diff_dist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
