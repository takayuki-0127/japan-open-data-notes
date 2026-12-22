"""2726 空いている台へ受け持たせる決まりは、残り全部で均等に受け持つ決まりより、最後に残る台数をどれだけ増やすのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回、台10、ばらつき±5ポイント・一様）。
同じ乱数の上で「残り全部で均等に受け持つ」と「空いている台へ受け持たせる」を比べ、最後に残る台数（n−1−止まる台数）を数える。
主な値は平均88%（85% では両方とも誰も止まらず差が0になるため）。85〜94% を並べる。
比べる式：空いている台へは、n 台の使用の割合の合計が (n−1) 台分以下なら誰も止まらず、超えれば全部止まる（作りどおり）。
確かめ：台40、場の作り直し（2726×100＋1〜5）。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, loads, first_mask, cascade_equal, cascade_fill, n_stopped, field_check,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK)


def fmt(x, nd):
    """図の数字：四捨五入（round half up）"""
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


NO = 2726
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（乱数 seed 2721）"
MS = (0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94)


def compare(F, n, m, d=0.05):
    f0 = first_mask(F, n)
    u = loads(F, n, m, d)
    e = n_stopped(cascade_equal(u, f0), f0)
    fl = n_stopped(cascade_fill(u, f0), f0)
    formula_all = float((u.sum(1) > n - 1).mean() * 100)      # 合計が (n−1) 台分を超える回
    row = {"n": n, "m": m,
           "left_equal": float(n - 1 - e.mean()), "left_fill": float(n - 1 - fl.mean()),
           "all_pct_equal": float((e == n - 1).mean() * 100), "all_pct_fill": float((fl == n - 1).mean() * 100),
           "none_pct_equal": float((e == 0).mean() * 100), "none_pct_fill": float((fl == 0).mean() * 100),
           "mid_pct_equal": float(((e > 0) & (e < n - 1)).mean() * 100),
           "mid_pct_fill": float(((fl > 0) & (fl < n - 1)).mean() * 100),
           "fill_all_pct_formula_sum_over": formula_all,
           "share_fill_more_left_pct": float((fl < e).mean() * 100),
           "share_equal_more_left_pct": float((e < fl).mean() * 100),
           "share_same_left_pct": float((e == fl).mean() * 100)}
    row["left_diff_fill_minus_equal"] = row["left_fill"] - row["left_equal"]
    return row, e, fl


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    rows10 = []
    hist88 = None
    for m in MS:
        r, e, fl = compare(F, 10, m)
        rows10.append(r)
        if abs(m - 0.88) < 1e-9:
            hist88 = (np.bincount(e, minlength=10), np.bincount(fl, minlength=10))
    main_ = next(r for r in rows10 if abs(r["m"] - 0.88) < 1e-9)
    out["main"] = {"m": 0.88, **main_, "stopped_hist_equal": [int(x) for x in hist88[0]],
                   "stopped_hist_fill": [int(x) for x in hist88[1]]}
    out["by_m_n10"] = rows10
    print("n10", round(time.time() - t0, 1))

    rows40 = [compare(F, 40, m)[0] for m in MS]
    out["by_m_n40"] = rows40
    print("n40", round(time.time() - t0, 1))

    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        r = compare(Fk, 10, 0.88)[0]
        ref.append({"seed": NO * 100 + k, "left_equal": r["left_equal"], "left_fill": r["left_fill"],
                    "left_diff_fill_minus_equal": r["left_diff_fill_minus_equal"],
                    "all_pct_equal": r["all_pct_equal"], "all_pct_fill": r["all_pct_fill"]})
    out["robust_refield"] = ref
    print("refield", round(time.time() - t0, 1))

    keys = list(rows10[0].keys())
    with open(RES / "by_m.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows10 + rows40:
            w.writerow([r[k] for k in keys])
    with open(RES / "refield.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(ref[0].keys()))
        for r in ref:
            w.writerow(list(r.values()))
    with open(DATA / "stopped_hist_88.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stopped", "runs_equal", "runs_fill"])
        for i in range(10):
            w.writerow([i, int(hist88[0][i]), int(hist88[1][i])])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図 ----
    for n, rows, name, title in ((10, rows10, "left_by_m", "10台：空いている台へは88%まで、ほぼ最初の台しか止まらない"),
                                 (40, rows40, "left_by_m_40", "40台：92%までどちらも誰も止まらず、93%から分かれる")):
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        xs = [r["m"] * 100 for r in rows]
        ax.plot(xs, [r["left_fill"] for r in rows], color=ORANGE, marker="o", lw=2, label="空いている台へ受け持たせる")
        ax.plot(xs, [r["left_equal"] for r in rows], color=BLUE, marker="s", lw=2, label="残り全部で均等に受け持つ")
        ax.axvline(88, color=GRAY, lw=0.8, ls="--")
        ax.set_xlabel("ふだんの使用の割合の平均（%）")
        ax.set_ylabel(f"最後に残る台数の平均（{n - 1}台のうち）")
        ax.set_ylim(0, n - 1 + (0.4 if n == 10 else 1.5))
        ax.set_xticks(xs)
        ax.set_title(title, fontsize=12)
        ax.legend(frameon=False, loc="upper right" if n == 10 else "lower left")
        if n == 40:
            ax.text(88.5, 36.5, "92%までは2本が重なる", fontsize=9, color=GRAY)
        save(fig, f"a{NO}_{name}.png", SRC + f"。台{n}・ばらつき±5ポイント・20,000回")

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(10)
    ax.bar(x - 0.2, hist88[0] / 200, width=0.4, color=BLUE, label="残り全部で均等に受け持つ")
    ax.bar(x + 0.2, hist88[1] / 200, width=0.4, color=ORANGE, label="空いている台へ受け持たせる")
    for i in (0, 9):
        for off, h, c in ((-0.2, hist88[0][i], BLUE), (0.2, hist88[1][i], ORANGE)):
            dx = (0.0 if h / 200 >= 10 else (-0.12 if off < 0 else 0.12))
            ax.text(i + off + dx, h / 200 + 1.5, fmt(h / 200, 1) + "%", ha="center", fontsize=8.5, color=c)
    ax.set_xticks(x)
    ax.set_xlabel("連鎖で止まる台数（最初の台を除く）")
    ax.set_ylabel("回の割合（%）")
    ax.set_ylim(0, 108)
    ax.set_title("平均88%：どちらも「0台か9台か」で、間の台数はない", fontsize=12)
    ax.legend(frameon=False, loc="upper center")
    save(fig, f"a{NO}_stopped_hist_88.png", SRC + "。台10・平均88%・ばらつき±5ポイント・20,000回")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
