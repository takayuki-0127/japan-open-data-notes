"""2715 技を使う動きに1秒かかると、待ち時間を縮めていったとき、待ち時間3秒の技の使える回数の伸びはどこで止まるのか？（技の待ち時間）

企画160の共通の場（場の種2709）の100,000回の戦いの長さ。技1（3秒）を1つだけ見る（uses_alone）。
縮める割合0〜80% を1%刻み（81通り）。縮めた待ち時間＝floor(3000×(100−割合)÷100＋0.5) ms。
使う間隔＝max(縮めた待ち時間, 動き)。動き1秒（共通の場）と動き0 を並べる。
確かめ：動き0.5秒・2秒、4つの技を全部同じ割合で縮めて4つを1人で使う（simulate、明けた順）、場の作り直し（seed 271501〜271505）。
場面のくり返しの乱数は使わない（場面の種2715は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, reduced_ms, simulate, field_check, FIELD_EXPECTED, round_half_up, CD_MS, SKILLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2715
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場（乱数 seed 2709）"
R4 = lambda x: round_half_up(x, 4)
RS = np.arange(0, 81)
SIM_RS = (0, 10, 20, 30, 40, 50, 60, 67, 70, 80)
MOTIONS = (0, 500, 1000, 2000)


def curve(L, motion):
    return np.array([uses_alone(L, reduced_ms(3000, (100 - r) / 100), motion).mean() for r in RS])


def stop_pct(m):
    """伸びが止まる最初の割合：その割合から80% まで回数の平均が変わらない最初の割合（80% まで伸び続けるなら None）"""
    for i in range(len(m) - 1):
        if np.all(m[i:] == m[i]):
            return int(RS[i])
    return None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = make_field()["L_ms"]
    cds = reduced_ms(3000, (100 - RS) / 100)

    curves = {mm: curve(L, mm) for mm in MOTIONS}
    m1, m0 = curves[1000], curves[0]
    s1 = stop_pct(m1)
    pick = (0, 10, 30, 50, 60, 66, 67, 70, 80)
    out["main"] = {
        "stop_pct_motion1": s1, "cd_at_stop_ms": int(cds[s1]), "cd_at_66_ms": int(cds[66]),
        "formula_stop_pct": R4(100 * (1 - 1000 / 3000)),
        "mean_motion1": {str(r): R4(m1[r]) for r in pick}, "mean_motion0": {str(r): R4(m0[r]) for r in pick},
        "lost_at80_pct": R4((1 - m1[80] / m0[80]) * 100), "lost_at80_uses": R4(m0[80] - m1[80]),
        "ratio_80_vs_0_motion1": R4(m1[80] / m1[0]), "ratio_80_vs_0_motion0": R4(m0[80] / m0[0]),
        "formula_ratio_80_vs_0_motion0": R4(1 / 0.2), "formula_ratio_stop_vs_0_motion1": R4(3000 / 1000),
    }
    out["motions"] = []
    for mm in MOTIONS:
        m = curves[mm]; s = stop_pct(m)
        out["motions"].append({"motion_ms": mm, "stop_pct": s, "cd_at_stop_ms": (int(cds[s]) if s is not None else None),
                               "formula_stop_pct": (R4(100 * (1 - mm / 3000)) if mm > 0 else None),
                               "mean_0": R4(m[0]), "mean_50": R4(m[50]), "mean_80": R4(m[80]),
                               "lost_at80_vs_motion0_pct": R4((1 - m[80] / m0[80]) * 100)})

    # ---- 確かめ：4つの技を全部同じ割合で縮める（simulate、明けた順） ----
    sim = []
    for r in SIM_RS:
        cnt, tot = simulate(L, cd_ms=reduced_ms(CD_MS, (100 - r) / 100))
        cm = cnt.mean(axis=0)
        sim.append({"pct": r, "skill1": R4(cm[0]), "skill2": R4(cm[1]), "skill3": R4(cm[2]), "skill4": R4(cm[3]),
                    "uses_all": R4(cnt.sum(axis=1).mean()), "total_power": R4(tot.mean()), "skill1_alone": R4(m1[r])})
        print("sim", r, round(time.time() - t0, 1))
    out["sim4"] = sim
    b = max(sim, key=lambda x: x["skill1"])
    out["sim4_skill1_peak"] = {"pct": b["pct"], "skill1": b["skill1"]}
    # 60秒の戦い1回（乱数を使わない）
    out["sim4_L60"] = []
    for r in SIM_RS:
        cnt, tot = simulate(np.array([60000]), cd_ms=reduced_ms(CD_MS, (100 - r) / 100))
        out["sim4_L60"].append({"pct": r, "counts": [int(x) for x in cnt[0]], "total_power": int(tot[0]),
                                "skill1_alone": int(uses_alone(60000, reduced_ms(3000, (100 - r) / 100)))})

    # ---- 確かめ：場の作り直し ----
    rob = [{"variant": "共通の場（seed 2709）", "seed": 2709, "stop_pct": s1, "mean_0": R4(m1[0]), "mean_stop": R4(m1[s1]),
            "mean80_motion0": R4(m0[80]), "lost_at80_pct": out["main"]["lost_at80_pct"]}]
    for k in range(1, 6):
        s = NO * 100 + k
        Lk = make_field(seed=s)["L_ms"]
        a1, a0 = curve(Lk, 1000), curve(Lk, 0)
        sk = stop_pct(a1)
        rob.append({"variant": f"作り直し seed {s}", "seed": s, "stop_pct": sk, "mean_0": R4(a1[0]), "mean_stop": R4(a1[sk]),
                    "mean80_motion0": R4(a0[80]), "lost_at80_pct": R4((1 - a1[80] / a0[80]) * 100)})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(str(x[k]) for k in ks) + "\n")
    wcsv(RES / "motions.csv", out["motions"])
    wcsv(RES / "sim4.csv", sim)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "curve_by_pct.csv", "w", encoding="utf-8") as f:
        f.write("pct,cd_ms," + ",".join(f"mean_motion_{mm}ms" for mm in MOTIONS) + "\n")
        for i, r in enumerate(RS):
            f.write(f"{r},{cds[i]}," + ",".join(f"{curves[mm][i]:.6f}" for mm in MOTIONS) + "\n")

    # ---- 図1：縮める割合と技1 の回数（動き0・1秒） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(RS, m0, color=GRAY, lw=1.8, ls="--", label="動き0")
    ax.plot(RS, m1, color=BLUE, lw=2.2, label="動き1秒（共通の場）")
    ax.axvline(s1, color=ORANGE, lw=1, ls=":")
    ax.annotate(f"{s1}% から先は伸びない\n（待ち時間{cds[s1]}ms、平均{m1[s1]:.4f}回）", (s1, m1[s1]), (30, 150), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.annotate(f"動き0 なら80% で{m0[80]:.4f}回", (80, m0[80]), (44, 188), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(0, 81); ax.set_ylim(0, 210)
    ax.set_xlabel("縮める割合（%、1% 刻み）"); ax.set_ylabel("技1 の使える回数（100,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("待ち時間3秒の技：動き1秒にぶつかる所で伸びが止まる")
    save(fig, f"a{NO}_curve_motion.png", SRC + "。技1 を1つだけ見る")

    # ---- 図2：動きの長さを変える ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    cols = {0: GRAY, 500: GREEN, 1000: BLUE, 2000: ORANGE}
    for mm in MOTIONS:
        lab = f"動き{mm / 1000:g}秒" + ("（共通の場）" if mm == 1000 else "") + ("（0.5秒の線と重なる）" if mm == 0 else "")
        ax.plot(RS, curves[mm], color=cols[mm], lw=2 if mm == 1000 else 1.5, ls="--" if mm == 0 else "-", label=lab)
    ax.set_xlim(0, 81); ax.set_ylim(0, 210)
    ax.set_xlabel("縮める割合（%、1% 刻み）"); ax.set_ylabel("技1 の使える回数（100,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("止まる所は動きの長さで決まる（2秒なら34%、0.5秒なら80% まで伸びる）")
    save(fig, f"a{NO}_curve_by_motion.png", SRC + "。技1 を1つだけ見る")

    # ---- 図3：4つの技を一緒に縮めたときの技1 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = [s["pct"] for s in sim]
    ax.plot(xs, [s["skill1_alone"] for s in sim], "o--", color=GRAY, ms=4, label="技1 だけを使う（図1 の動き1秒）")
    ax.plot(xs, [s["skill1"] for s in sim], "o-", color=BLUE, ms=5, label="4つの技を一緒に縮めて使うときの技1")
    for s in sim:
        up = s["pct"] == 70
        ax.text(s["pct"], s["skill1"] + (4 if up else -9), f"{s['skill1']:.1f}", ha="center", fontsize=8, color=BLUE)
    ax.set_xlim(-2, 82); ax.set_ylim(0, 130)
    ax.set_xlabel("4つの技の縮める割合（%）"); ax.set_ylabel("技1 の使える回数（100,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("4つの技を一緒に縮めると、技1 の回数は50% より先で増えず、80% で減る")
    save(fig, f"a{NO}_sim4_skill1.png", SRC + "。4つの技を明けた順に使う")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
