"""2717 2秒縮める道具と20%縮める道具を両方持つとき、先に2秒を引くか先に20%を掛けるかで、待ち時間8秒の技の使える回数は何%違うのか？（技の待ち時間）

企画160の共通の場（場の種2709、戦いの長さ100,000回）のまま。技2（8秒）を1つだけ見る（uses_alone）。
先に引く：reduced_ms(8000−2000, 0.8)＝4,800ms、先に掛ける：reduced_ms(8000, 0.8)−2000＝4,400ms。
式どおりの1秒あたりの差＝4,800÷4,400−1。新しく数えるのは、戦いごとの回数（最初にすぐ使える1回と切り上げ）の平均どうしの差。
確かめ：技1〜技4、秒の道具1・2・3秒×割合10・20・30%、場を作り直す（seed 271701〜271705）。乱数はこの場面では引かない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, uses_alone, reduced_ms, naive_uses, round_half_up,
                    CD_MS, SKILLS, MOTION_MS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2717
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場、乱数 seed 2709"
GRID = np.arange(300, 3001, dtype=np.int64) * 100     # 30.0〜300.0秒の0.1秒刻み（2,701通り）
R = round_half_up


def orders(cd_ms, sec_ms, pct):
    """先に引く・先に掛けるの縮めた待ち時間（ms の整数）。残る割合は整数の%から作る。0ms 未満にはしない"""
    f = (100 - pct) / 100.0
    sub_first = max(int(reduced_ms(max(cd_ms - sec_ms, 0), f)), 0)
    mul_first = max(int(reduced_ms(cd_ms, f)) - sec_ms, 0)
    return sub_first, mul_first


def compare(L, cd_ms, sec_ms=2000, pct=20):
    s, m = orders(cd_ms, sec_ms, pct)
    us, um = uses_alone(L, s), uses_alone(L, m)
    ps, pm = max(s, MOTION_MS), max(m, MOTION_MS)
    return {"cd_ms": int(cd_ms), "sec_ms": sec_ms, "pct": pct, "cd_sub_first_ms": s, "cd_mul_first_ms": m,
            "interval_sub_first_ms": ps, "interval_mul_first_ms": pm,
            "rate_formula_pct": R((ps / pm - 1) * 100, 4),
            "rate_cd_only_pct": R((s / m - 1) * 100, 4) if m > 0 else None,
            "mean_sub_first": R(us.mean(), 4), "mean_mul_first": R(um.mean(), 4),
            "diff_pct_of_means": R((um.mean() / us.mean() - 1) * 100, 4),
            "diff_pct_mean_per_battle": R(((um / us) - 1).mean() * 100, 4),
            "diff_uses_mean": R((um - us).mean(), 4),
            "share_same_pct": R((us == um).mean() * 100, 3)}, us, um


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    F = make_field()
    L = F["L_ms"]
    got = field_check(F)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    # ---- 主な値：技2（8秒）、2秒と20% ----
    main_r, us, um = compare(L, 8000)
    d = um - us
    main_r["diff_uses_share"] = {str(k): R((d == k).mean() * 100, 3) for k in range(int(d.min()), int(d.max()) + 1)}
    main_r["naive_mean_sub_first"] = R(naive_uses(L, main_r["cd_sub_first_ms"]).mean(), 4)
    main_r["naive_mean_mul_first"] = R(naive_uses(L, main_r["cd_mul_first_ms"]).mean(), 4)
    main_r["no_item_mean"] = R(uses_alone(L, 8000).mean(), 4)
    for s in (30, 60, 120, 300):
        main_r[f"L{s}"] = [int(uses_alone(s * 1000, main_r["cd_sub_first_ms"])), int(uses_alone(s * 1000, main_r["cd_mul_first_ms"]))]
    ratio = um / us - 1
    main_r["per_battle_diff_pct_min_max"] = [R(ratio.min() * 100, 4), R(ratio.max() * 100, 4)]

    # 0.1秒刻みの長さ
    gs, gm = uses_alone(GRID, 4800), uses_alone(GRID, 4400)
    main_r["grid_share_same_pct"] = R((gs == gm).mean() * 100, 3)
    main_r["grid_diff_pct_of_means"] = R((gm.mean() / gs.mean() - 1) * 100, 4)

    # ---- 技ごと ----
    by_skill = []
    for nm, c in zip(SKILLS, CD_MS):
        r, _, _ = compare(L, int(c))
        r["skill"] = nm
        by_skill.append(r)

    # ---- 秒の道具・割合を変える（技2） ----
    robust = []
    for sec in (1000, 2000, 3000):
        for pct in (10, 20, 30):
            r, _, _ = compare(L, 8000, sec, pct)
            robust.append(r)

    # ---- 場を作り直す ----
    refield = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        r, _, _ = compare(Lk, 8000)
        refield.append({"seed": NO * 100 + k, "L_mean_s": R(Lk.mean() / 1000, 4), "mean_sub_first": r["mean_sub_first"],
                        "mean_mul_first": r["mean_mul_first"], "diff_pct_of_means": r["diff_pct_of_means"],
                        "share_same_pct": r["share_same_pct"]})

    out = {"no": NO, "field_check": fc, "main": main_r, "by_skill": by_skill, "robust_sec_pct": robust,
           "refield": refield, "run_note": "乱数はこの場面では引かない（共通の場の戦いの長さだけを使う）"}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_skill.csv", [{k: r[k] for k in ("skill", "cd_ms", "cd_sub_first_ms", "cd_mul_first_ms", "interval_sub_first_ms",
                                                   "interval_mul_first_ms", "rate_formula_pct", "mean_sub_first", "mean_mul_first",
                                                   "diff_pct_of_means", "diff_pct_mean_per_battle", "share_same_pct")} for r in by_skill])
    wcsv(RES / "robust_sec_pct.csv", [{k: r[k] for k in ("sec_ms", "pct", "cd_sub_first_ms", "cd_mul_first_ms", "rate_formula_pct",
                                                        "mean_sub_first", "mean_mul_first", "diff_pct_of_means", "share_same_pct")} for r in robust])
    wcsv(RES / "refield.csv", refield)
    with open(DATA / "grid_uses.csv", "w", encoding="utf-8") as f:
        f.write("L_s,uses_sub_first,uses_mul_first\n")
        for a, b, c in zip(GRID, gs, gm):
            f.write(f"{a / 1000:.1f},{b},{c}\n")

    # ---- 図1：長さごとの使える回数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = GRID / 1000
    ax.step(x, gm, where="post", color=ORANGE, lw=1.3, label="先に20%を掛ける（4.4秒）")
    ax.step(x, gs, where="post", color=BLUE, lw=1.3, label="先に2秒を引く（4.8秒）")
    ax.set_xlabel("戦いの長さ（秒、0.1秒刻み）"); ax.set_ylabel("技2 の使える回数（回）")
    ax.set_xlim(30, 300); ax.set_ylim(0, gm.max() * 1.05)
    ax.set_title("待ち時間8秒の技2：道具を当てる順と使える回数")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_uses_by_length.png", SRC + "。最初の1回は0秒、使った時刻が戦いの長さより前なら数える")

    # ---- 図2：戦いごとの差（回） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ks = np.arange(int(d.min()), int(d.max()) + 1)
    pc = np.array([(d == k).mean() * 100 for k in ks])
    ax.bar(ks, pc, color=[GRAY if k == 0 else ORANGE for k in ks], width=0.6)
    for k, p in zip(ks, pc):
        ax.text(k, p + 1.0, f"{p:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_ylim(0, pc.max() * 1.18)
    ax.set_xlabel("先に掛ける順の回数 − 先に引く順の回数（回）")
    ax.set_ylabel("戦いの割合（%、100,000回）")
    ax.set_title(f"戦いごとの回数の差（平均で {main_r['diff_pct_of_means']:.2f}% 多い）")
    save(fig, f"a{NO}_diff_per_battle.png", SRC + "。灰色は同じ回数の戦い")

    # ---- 図3：技ごとの式どおりの差と数えた差 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    xx = np.arange(4); wd = 0.36
    fv = [r["rate_formula_pct"] for r in by_skill]; cv = [r["diff_pct_of_means"] for r in by_skill]
    ax.bar(xx - wd / 2, fv, wd, color=LIGHT, label="式どおり（使う間隔の比、1秒あたり）")
    ax.bar(xx + wd / 2, cv, wd, color=BLUE, label="戦いの回数の平均どうし（100,000回）")
    for i in range(4):
        ax.text(xx[i] - wd / 2, fv[i] + max(fv) * 0.02, f"{fv[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(xx[i] + wd / 2, cv[i] + max(fv) * 0.02, f"{cv[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{nm}（{c // 1000}秒）" for nm, c in zip(SKILLS, CD_MS)])
    ax.set_ylabel("先に掛ける順が多い割合（%）"); ax.set_ylim(0, max(fv + cv) * 1.25)
    ax.set_title("技ごとの、道具を当てる順による回数の差（2秒と20%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_by_skill.png", SRC + "。技1 はどちらの順でも動き1秒に当たり、使う間隔は1秒")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
