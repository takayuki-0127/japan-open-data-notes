"""2730 1台の止まりで止まる台数の平均が1.3台でも、止まる台数はどれだけ「0台か全部か」の両端に分かれるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、台10・ばらつき±5ポイント・残り全部で均等・20,000回）。
使用の割合の平均を85.0〜86.0% で0.1ポイント刻みに並べ、止まる台数の平均が1.3台に最も近い置き方（85.6%）を主にする。
数える量：止まる台数0〜9台の回数と割合、平均、中央値、90%点（補間しない分位点）。
確かめ：85.5%・85.7%、幅±15・±25ポイント（平均が初めて1.3台以上になる使用の割合を0.1ポイント刻みで探す）、
台20（同じく初めて1.3台以上）、場を作り直す（seed 2730×100＋1〜5、平均85.6%）、使用の割合の平均80〜90%（0.1ポイント刻み）。
場面の乱数は使っていない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, FIELD_EXPECTED,
                    q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2730
TARGET = 1.3
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場、乱数 seed 2721"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def stopped(F, n, m, d):
    f0 = first_mask(F, n)
    return n_stopped(cascade_equal(loads(F, n, m, d), f0), f0)


def dist(x, n, m, d):
    cnt = np.bincount(x, minlength=n)
    return {"n": n, "m": m, "d": d, "mean": float(x.mean()), "zero_pct": float((x == 0).mean() * 100),
            "all_pct": float((x == n - 1).mean() * 100), "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100),
            "median": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "q80": float(q_inv(x, 0.8)),
            "count_by_stopped": [int(c) for c in cnt]}


def first_at_least(F, n, d, lo, step=0.001):
    """止まる台数の平均が初めて TARGET 以上になる使用の割合（0.1ポイント刻み）"""
    for mm in np.arange(lo, 1 - d - 1e-9, step):
        mm = round(float(mm), 4)
        x = stopped(F, n, mm, d)
        if x.mean() >= TARGET:
            return mm, x
    return None, None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な値を決める：85.0〜86.0% で平均が1.3台に最も近い置き方 ----
    pick = []
    for mm in np.round(np.arange(0.850, 0.8601, 0.001), 3):
        x = stopped(F, 10, float(mm), 0.05)
        pick.append({"m": float(mm), "mean": float(x.mean()), "abs_diff_from_1_3": abs(float(x.mean()) - TARGET),
                     "zero_pct": float((x == 0).mean() * 100), "all_pct": float((x == 9).mean() * 100),
                     "middle_pct": float(((x > 0) & (x < 9)).mean() * 100)})
    best = min(pick, key=lambda r: r["abs_diff_from_1_3"])
    M = best["m"]
    out["pick_m"] = {"rows": pick, "chosen_m": M}
    x = stopped(F, 10, M, 0.05)
    main_ = dist(x, 10, M, 0.05)
    main_["mean_equals_9_times_all_share"] = bool(np.isclose(x.mean(), 9 * (x == 9).mean()))
    out["main"] = main_
    out["near"] = [dist(stopped(F, 10, mm, 0.05), 10, mm, 0.05) for mm in (0.855, 0.857)]
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：幅±15・±25ポイント、台20 ----
    wide = []
    for d, lo in ((0.15, 0.70), (0.25, 0.60)):
        mm, xx = first_at_least(F, 10, d, lo)
        wide.append(dist(xx, 10, mm, d))
    out["wide"] = wide
    mm, xx = first_at_least(F, 20, 0.05, 0.88)
    out["n20"] = dist(xx, 20, mm, 0.05)
    print("wide", round(time.time() - t0, 1))
    # ---- 確かめ2：場を作り直す（85.6%） ----
    ref = []
    for k in range(1, 6):
        s = NO * 100 + k
        r = dist(stopped(make_field(seed=s), 10, M, 0.05), 10, M, 0.05)
        ref.append({"seed": s, "mean": r["mean"], "zero_pct": r["zero_pct"], "all_pct": r["all_pct"], "middle_pct": r["middle_pct"]})
    out["refield"] = ref
    # ---- 確かめ3：使用の割合の平均80〜90%（0.1ポイント刻み）で、間の台数が出るか ----
    sweep = []
    for mm in np.round(np.arange(0.800, 0.9001, 0.001), 3):
        r = dist(stopped(F, 10, float(mm), 0.05), 10, float(mm), 0.05)
        sweep.append({"m": r["m"], "mean": r["mean"], "zero_pct": r["zero_pct"], "all_pct": r["all_pct"], "middle_pct": r["middle_pct"]})
    out["sweep_80_90"] = {"middle_pct_max": max(r["middle_pct"] for r in sweep),
                          "n_settings": len(sweep), "rows": sweep}
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for r_ in rows_:
                f.write(",".join(f"{r_[k]:.6f}" if isinstance(r_[k], float) else str(r_[k]) for k in ks) + "\n")
    rows = []
    for r in [out["near"][0], main_, out["near"][1]] + wide + [out["n20"]]:
        rows.append({"n": r["n"], "m": r["m"], "d": r["d"], "mean": r["mean"], "zero_pct": r["zero_pct"],
                     "middle_pct": r["middle_pct"], "all_pct": r["all_pct"], "median": r["median"], "q90": r["q90"]})
    wcsv(RES / "settings.csv", rows)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "sweep_80_90.csv", sweep)
    with open(DATA / "count_by_stopped.csv", "w", encoding="utf-8") as f:
        f.write("stopped,runs_m85.6_d5,runs_d15,runs_d25\n")
        for i in range(10):
            f.write(f"{i},{main_['count_by_stopped'][i]},{wide[0]['count_by_stopped'][i]},{wide[1]['count_by_stopped'][i]}\n")

    # ---- 図1：止まる台数の分かれ方（85.6%） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    pct = np.array(main_["count_by_stopped"]) / len(x) * 100
    ax.bar(range(10), pct, color=[BLUE] + [GRAY] * 8 + [ORANGE], width=0.65)
    for i, p in enumerate(pct):
        ax.text(i, p + 1.5, fmt(p, 2) + "%", ha="center", fontsize=8.5)
    ax.axvline(main_["mean"], color=INK, lw=1, ls="--")
    ax.text(main_["mean"] + 0.1, 70, f"平均 {fmt(main_['mean'], 3)}台", fontsize=9.5)
    ax.set_xticks(range(10)); ax.set_ylim(0, 100)
    ax.set_xlabel("1台の止まりのあと、続けて止まった台数（9台＝全部）"); ax.set_ylabel("回の割合（%）")
    ax.set_title(f"使用の割合の平均{fmt(M * 100, 1)}%・10台で、止まる台数の分かれ方")
    save(fig, f"a{NO}_count_by_stopped.png", SRC + "。ばらつき±5ポイント、残り全部で均等に受け持つ。20,000回")

    # ---- 図2：0台・間・全部の割合（幅ごと） ----
    sets = [main_] + wide
    labs = [f"±{int(round(r['d'] * 100))}ポイント\n（平均{fmt(r['m'] * 100, 1)}%、{fmt(r['mean'], 3)}台）" for r in sets]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for j, r in enumerate(sets):
        left = 0
        for v_, c in ((r["zero_pct"], BLUE), (r["middle_pct"], GREEN), (r["all_pct"], ORANGE)):
            ax.barh(j, v_, left=left, color=c, height=0.55)
            left += v_
        ax.text(r["zero_pct"] / 2, j, f"0台 {fmt(r['zero_pct'], 2)}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(100.5, j, f"間 {fmt(r['middle_pct'], 3)}%\n全部 {fmt(r['all_pct'], 3)}%", ha="left", va="center", fontsize=8.5)
    ax.set_yticks(range(len(sets))); ax.set_yticklabels(labs, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("回の割合（%）　青＝0台、緑＝1〜8台（間）、橙＝全部（9台）")
    ax.set_title("ばらつきの幅を広げ、平均がほぼ1.3台になる使用の割合で比べる")
    save(fig, f"a{NO}_by_spread.png", SRC + "。10台、残り全部で均等に受け持つ。±15・±25ポイントは平均が初めて1.3台以上になる使用の割合")

    # ---- 図3：使用の割合の平均80〜90%で、平均と全部の割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    xs = [r["m"] * 100 for r in sweep]
    ax.plot(xs, [r["mean"] for r in sweep], color=INK, lw=1.6, label="止まる台数の平均")
    ax.plot(xs, [r["all_pct"] * 9 / 100 for r in sweep], color=ORANGE, lw=0, marker=".", ms=3,
            label="9台×全部止まる回の割合")
    ax.axhline(TARGET, color=GRAY, lw=0.8, ls=":")
    ax.axvline(M * 100, color=BLUE, lw=0.8, ls="--")
    ax.text(M * 100 + 0.1, 0.5, f"{fmt(M * 100, 1)}%", color=BLUE, fontsize=9)
    ax.text(80.1, TARGET + 0.2, "1.3台", color=GRAY, fontsize=9)
    ax.set_xlabel("使用の割合の平均（%）"); ax.set_ylabel("台数")
    ax.set_ylim(0, 9.5); ax.set_xlim(80, 90)
    ax.set_title("平均80〜90%（0.1ポイント刻み）で、止まる台数の平均は「9台×全部の割合」と重なる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_mean_vs_all.png", SRC + "。10台・ばらつき±5ポイント、残り全部で均等に受け持つ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
