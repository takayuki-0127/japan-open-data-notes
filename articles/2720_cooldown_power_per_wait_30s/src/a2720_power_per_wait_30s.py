"""2720 「効き目÷待ち時間」で技の強さを並べると、戦いの長さ30秒では、最初にすぐ使える分を数えない分で、待ち時間60秒の技をどれだけ低く見るのか？（技の待ち時間）

企画160の共通の場（場の種2709、戦いの長さ100,000回）のまま、技1〜技4 を1つずつ単独で使ったときの効き目の合計を比べる。
見込み＝効き目×L÷待ち時間（効き目÷待ち時間×長さ）、本当＝uses_alone(L, 待ち時間)×効き目（最初にすぐ使える1回と切り上げを入れる）。
低く見る割合＝1−見込み÷本当。
確かめ：長さ30.0〜300.0秒の0.1秒刻み（2,701通り）で技4 が合計でいちばん上（ほかの技より真に大きい）になる長さ、
共通の場の長さの平均、4つの技を一緒に使う simulate（明けた順・効き目の大きい順）の回数で数えた場合、場を作り直す（seed 272001〜272005）。
乱数はこの場面では引かない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, uses_alone, simulate, round_half_up,
                    CD_MS, POWER, SKILLS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2720
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場、乱数 seed 2709"
R = round_half_up
GRID = np.arange(300, 3001, dtype=np.int64) * 100
COLS = [GRAY, BLUE, GREEN, ORANGE]


def real_totals(L):
    return np.stack([uses_alone(L, c) * p for c, p in zip(CD_MS, POWER)], 1)


def naive_totals(L):
    return np.stack([p * np.asarray(L) / c for c, p in zip(CD_MS, POWER)], 1)


def rank_of(v):
    """大きい順の順位（1始まり、同じ値は番号の小さい技を上）"""
    order = sorted(range(4), key=lambda i: (-v[i], i))
    rk = [0] * 4
    for r, i in enumerate(order):
        rk[i] = r + 1
    return rk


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

    ratio = POWER / (CD_MS / 1000)
    real30 = real_totals(np.array([30000]))[0]
    naive30 = naive_totals(np.array([30000]))[0]
    uses30 = uses_alone(30000, CD_MS)
    main_r = {"ratio_per_s": [R(x, 4) for x in ratio], "rank_by_ratio": rank_of(list(ratio)),
              "uses30": [int(x) for x in uses30], "naive_uses30": [R(30000 / c, 4) for c in CD_MS],
              "real30": [int(x) for x in real30], "naive30": [R(x, 4) for x in naive30],
              "rank_real30": rank_of(list(real30)), "rank_naive30": rank_of(list(naive30)),
              "under_pct_30": [R((1 - naive30[i] / real30[i]) * 100, 4) for i in range(4)],
              "skill4_under_pct_30": R((1 - naive30[3] / real30[3]) * 100, 4),
              "skill4_real_over_naive_30": R(real30[3] / naive30[3], 4)}

    # 0.1秒刻みの長さ
    rg, ng = real_totals(GRID), naive_totals(GRID)
    top = rg.argmax(1)
    top4 = top == 3
    main_r.update({"grid_share_top_pct": [R((top == i).mean() * 100, 3) for i in range(4)],
                   "grid_share_skill4_top": R(top4.mean() * 100, 3),
                   "grid_skill4_top_max_s": R(GRID[top4].max() / 1000, 1),
                   "grid_skill4_top_min_s": R(GRID[top4].min() / 1000, 1),
                   "grid_skill4_under_pct_mean": R((1 - ng[:, 3] / rg[:, 3]).mean() * 100, 4),
                   "grid_skill4_under_pct_max": R((1 - ng[:, 3] / rg[:, 3]).max() * 100, 4)})
    # 技4 が1位の長さを、まとまった区間で並べる
    runs, start = [], None
    for i, f in enumerate(top4):
        if f and start is None:
            start = i
        if (not f) and start is not None:
            runs.append([R(GRID[start] / 1000, 1), R(GRID[i - 1] / 1000, 1)]); start = None
    if start is not None:
        runs.append([R(GRID[start] / 1000, 1), R(GRID[-1] / 1000, 1)])
    main_r["grid_skill4_top_ranges_s"] = runs

    # 共通の場の長さ
    rf = real_totals(L)
    nf = POWER * L.mean() / CD_MS
    ftop = rf.argmax(1)
    main_r.update({"field_real_mean": [R(x, 4) for x in rf.mean(0)], "field_naive_mean": [R(x, 4) for x in nf],
                   "field_under_pct": [R((1 - nf[i] / rf[:, i].mean()) * 100, 4) for i in range(4)],
                   "field_skill4_under_pct": R((1 - nf[3] / rf[:, 3].mean()) * 100, 4),
                   "field_share_top_pct": [R((ftop == i).mean() * 100, 3) for i in range(4)],
                   "field_share_skill4_top": R((ftop == 3).mean() * 100, 3),
                   "field_rank_real_mean": rank_of(list(rf.mean(0)))})

    # 4つの技を一緒に使う
    together = {}
    for rule in ("ready", "power"):
        c30, _ = simulate(np.array([30000]), rule=rule)
        cF, _ = simulate(L, rule=rule)
        tF = (cF * POWER).mean(0)
        together[rule] = {"L30_counts": [int(x) for x in c30[0]], "L30_totals": [int(x) for x in c30[0] * POWER],
                          "L30_rank": rank_of(list(c30[0] * POWER)),
                          "field_totals_mean": [R(x, 4) for x in tF], "field_rank": rank_of(list(tF)),
                          "field_skill4_under_pct": R((1 - nf[3] / tF[3]) * 100, 4)}

    # 場を作り直す
    refield = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        rk = real_totals(Lk); nk = POWER * Lk.mean() / CD_MS
        refield.append({"seed": NO * 100 + k, "L_mean_s": R(Lk.mean() / 1000, 4),
                        "skill4_under_pct": R((1 - nk[3] / rk[:, 3].mean()) * 100, 4),
                        "share_skill4_top": R((rk.argmax(1) == 3).mean() * 100, 3)})

    out = {"no": NO, "field_check": fc, "main": main_r, "together": together, "refield": refield,
           "run_note": "乱数はこの場面では引かない（共通の場の戦いの長さだけを使う）"}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_skill_30s.csv", [{"skill": SKILLS[i], "cd_ms": int(CD_MS[i]), "power": int(POWER[i]),
                                     "power_per_s": main_r["ratio_per_s"][i], "uses30": main_r["uses30"][i],
                                     "real30": main_r["real30"][i], "naive30": main_r["naive30"][i],
                                     "under_pct_30": main_r["under_pct_30"][i], "field_real_mean": main_r["field_real_mean"][i],
                                     "field_naive_mean": main_r["field_naive_mean"][i], "field_under_pct": main_r["field_under_pct"][i],
                                     "field_share_top_pct": main_r["field_share_top_pct"][i]} for i in range(4)])
    wcsv(RES / "refield.csv", refield)
    with open(DATA / "grid_totals.csv", "w", encoding="utf-8") as f:
        f.write("L_s," + ",".join(f"real_{i + 1}" for i in range(4)) + "," + ",".join(f"naive_{i + 1}" for i in range(4)) + ",top_skill\n")
        for j in range(len(GRID)):
            f.write(f"{GRID[j] / 1000:.1f}," + ",".join(str(int(x)) for x in rg[j]) + "," +
                    ",".join(f"{x:.4f}" for x in ng[j]) + f",{top[j] + 1}\n")

    # ---- 図1：30秒の見込みと本当 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xx = np.arange(4); wd = 0.36
    ax.bar(xx - wd / 2, naive30, wd, color=LIGHT, label="見込み：効き目÷待ち時間×30秒")
    ax.bar(xx + wd / 2, real30, wd, color=BLUE, label="本当：使える回数×効き目（0秒にすぐ使える）")
    for i in range(4):
        ax.text(xx[i] - wd / 2, naive30[i] + 3, f"{naive30[i]:.0f}", ha="center", fontsize=9)
        ax.text(xx[i] + wd / 2, real30[i] + 3, f"{real30[i]}点\n（{uses30[i]}回）", ha="center", fontsize=8.5)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{SKILLS[i]}\n待ち{CD_MS[i] // 1000}秒・{ratio[i]:.1f}点/秒" for i in range(4)], fontsize=9)
    ax.set_ylabel("30秒の効き目の合計（点）"); ax.set_ylim(0, max(real30) * 1.25)
    ax.set_title("戦いの長さ30秒：見込みでは技4 が最下位、本当は1位")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_30s_naive_vs_real.png", SRC + "。技は1つずつ単独で使う")

    # ---- 図2：長さごとの本当の合計 ----
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x = GRID / 1000
    for i in range(4):
        ax.step(x, rg[:, i], where="post", color=COLS[i], lw=1.1, label=f"{SKILLS[i]}（{CD_MS[i] // 1000}秒）")
    ymax = rg.max() * 1.05
    for a, b in runs:
        ax.axvspan(a, b + 0.1, color=ORANGE, alpha=0.12, lw=0)
    ax.set_xlim(30, 300); ax.set_ylim(0, ymax)
    ax.set_xlabel("戦いの長さ（秒、0.1秒刻み）"); ax.set_ylabel("単独で使ったときの効き目の合計（点）")
    ax.set_title(f"技4 がいちばん上になる長さ（薄いだいだい色、{main_r['grid_share_skill4_top']:.2f}%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_totals_by_length.png", SRC + "。いちばん上は、ほかの技より合計が真に大きいこと")

    # ---- 図3：長さごとの、見込みが本当より低い割合 ----
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for i in range(4):
        ax.plot(x, (1 - ng[:, i] / rg[:, i]) * 100, color=COLS[i], lw=0.9, label=f"{SKILLS[i]}（{CD_MS[i] // 1000}秒）")
    ax.set_xlim(30, 300); ax.set_ylim(0, 52)
    ax.set_xlabel("戦いの長さ（秒、0.1秒刻み）"); ax.set_ylabel("見込みが本当より低い割合（%）")
    ax.set_title("効き目÷待ち時間×長さの見込みが、本当の合計より低い割合")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_under_by_length.png", SRC + "。低い割合＝1−見込み÷本当")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
