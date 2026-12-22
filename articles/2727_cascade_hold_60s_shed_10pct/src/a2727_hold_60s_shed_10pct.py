"""2727 100%を超えてから止まるまで60秒こらえる決まりにして、その間に仕事の1割を断ると、連鎖で止まる台数は何台減るのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回、台10、ばらつき±5ポイント・一様、残り全部で均等に受け持つ）。
「こらえる」＝100%を超えた台も60秒は止まらない。「断る」＝最初の台が止まったあと60秒の内に、仕事全体の1割を受け付けない
（動いている台の使用の割合に0.9を掛ける）。断った後の使用の割合で、止まるかを決める。
主な値は平均88%（85% ではもとから連鎖が0台で減りようがないため）。断る割合1〜10%、平均85〜94% を並べる。
確かめ：断り始めるまでの時間を一様0〜120秒と置き、60秒を過ぎたら間に合わない（もとの連鎖のまま）とする（種2727）。
場の作り直し（2727×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, loads, first_mask, cascade_equal, n_stopped, field_check,
                    FIELD_EXPECTED, N_RUNS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN)


def fmt(x, nd):
    """図の数字：四捨五入（round half up）"""
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


NO = 2727
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（乱数 seed 2721）"
MS = (0.85, 0.86, 0.88, 0.90, 0.92, 0.94)
SHEDS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
HOLD = 60.0


def stats(x):
    return {"mean_stopped": float(x.mean()), "all_pct": float((x == 9).mean() * 100),
            "any_pct": float((x > 0).mean() * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    f0 = first_mask(F)

    grid = []
    for m in MS:
        u = loads(F, 10, m)
        for s in SHEDS:
            x = n_stopped(cascade_equal(u, f0, shed=s), f0)
            # 作りどおりの上限：1回目の受け持ちのいちばん高い値 (m＋d)×(1＋1/9)×(1−断る割合)
            bound = (m + 0.05) * (1 + 1 / 9) * (1 - s)
            grid.append({"m": m, "shed": s, **stats(x), "first_step_bound": bound})
    out["grid"] = grid
    g = {(r["m"], r["shed"]): r for r in grid}
    base, shed10 = g[(0.88, 0.0)], g[(0.88, 0.10)]
    out["main"] = {"m": 0.88, "hold_sec": HOLD, "shed": 0.10, "base": base, "shed10": shed10,
                   "reduction": base["mean_stopped"] - shed10["mean_stopped"],
                   "shed02": g[(0.88, 0.02)], "shed05": g[(0.88, 0.05)]}
    print("grid", round(time.time() - t0, 1))

    # ---- 確かめ：断り始めるまでの時間が一様0〜120秒（種2727）。60秒を過ぎたら間に合わない ----
    rng = np.random.default_rng(NO)
    T = rng.uniform(0, 120, N_RUNS)
    ok = T <= HOLD
    late = {}
    for m in (0.88, 0.90):
        u = loads(F, 10, m)
        a = n_stopped(cascade_equal(u, f0), f0)
        b = n_stopped(cascade_equal(u, f0, shed=0.10), f0)
        x = np.where(ok, b, a)
        late[f"{m:.2f}"] = {**stats(x), "in_time_pct": float(ok.mean() * 100),
                            "mean_stopped_in_time": float(x[ok].mean()), "mean_stopped_late": float(x[~ok].mean())}
    out["robust_late"] = {"T_first3": [float(t) for t in T[:3]], "by_m": late}
    print("late", round(time.time() - t0, 1))

    # ---- 確かめ：場の作り直し（2727×100＋k）、平均88% ----
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        fk = first_mask(Fk)
        u = loads(Fk, 10, 0.88)
        a = n_stopped(cascade_equal(u, fk), fk)
        row = {"seed": NO * 100 + k, "base": float(a.mean())}
        for s in (0.02, 0.05, 0.10):
            row[f"shed{int(s * 100):02d}"] = float(n_stopped(cascade_equal(u, fk, shed=s), fk).mean())
        ref.append(row)
    out["robust_refield"] = ref
    print("refield", round(time.time() - t0, 1))

    keys = list(grid[0].keys())
    with open(RES / "by_m_shed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in grid:
            w.writerow([r[k] for k in keys])
    with open(RES / "refield.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(ref[0].keys()))
        for r in ref:
            w.writerow(list(r.values()))
    with open(DATA / "shed_curve_88.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["shed_pct", "mean_stopped", "all_stop_pct"])
        for s in SHEDS:
            r = g[(0.88, s)]
            w.writerow([round(s * 100), r["mean_stopped"], r["all_pct"]])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    xs = [s * 100 for s in SHEDS]
    ys = [g[(0.88, s)]["mean_stopped"] for s in SHEDS]
    ax.plot(xs, ys, color=BLUE, marker="o", lw=2)
    for s in (0.0, 0.02, 0.05, 0.10):
        y = g[(0.88, s)]["mean_stopped"]
        ax.annotate(fmt(y, 3) + "台", (s * 100, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color=INK)
    ax.set_xlabel("60秒の内に断る仕事の割合（%）")
    ax.set_ylabel("連鎖で止まる台数の平均（9台のうち）")
    ax.set_xticks(xs)
    ax.set_ylim(0, 9.8)
    ax.set_title("平均88%：4%以上断ると連鎖で止まる台は0台", fontsize=12)
    save(fig, f"a{NO}_shed_curve_88.png", SRC + "。台10・平均88%・ばらつき±5ポイント・均等・20,000回")

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    cols = {0.0: INK, 0.02: ORANGE, 0.05: GREEN, 0.10: BLUE}
    labs = {0.0: "断らない（もとの連鎖）", 0.02: "2%断る", 0.05: "5%断る", 0.10: "1割断る"}
    mx = [m * 100 for m in MS]
    for s in (0.0, 0.02, 0.05, 0.10):
        ax.plot(mx, [g[(m, s)]["mean_stopped"] for m in MS], color=cols[s], marker="o", lw=1.8, label=labs[s])
    ax.set_xlabel("ふだんの使用の割合の平均（%）")
    ax.set_ylabel("連鎖で止まる台数の平均（9台のうち）")
    ax.set_xticks(mx)
    ax.set_ylim(-0.3, 9.8)
    ax.set_title("1割断ると、置いたどの使用の割合でも0台（作りどおり）", fontsize=12)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, f"a{NO}_by_m.png", SRC + "。台10・ばらつき±5ポイント・均等・20,000回")

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    lab = ["断らない", "断り始めが0〜120秒\n（60秒を過ぎたら間に合わない）", "60秒の内に必ず1割断る"]
    vals = [base["mean_stopped"], late["0.88"]["mean_stopped"], shed10["mean_stopped"]]
    ax.bar(range(3), vals, color=[INK, ORANGE, BLUE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, fmt(v, 3) + "台", ha="center", fontsize=10)
    ax.set_xticks(range(3))
    ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylabel("連鎖で止まる台数の平均（9台のうち）")
    ax.set_ylim(0, 9.8)
    ax.set_title("平均88%：間に合わない回が半分あると、減り方も半分ほど", fontsize=12)
    save(fig, f"a{NO}_late.png", SRC + f"。断り始めるまでの時間は乱数 seed {NO}")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
