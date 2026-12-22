"""2732 止まった台の分を受け持つ台を近い3台までに絞ると、10台と40台とで、止まる台数の平均はどう変わるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、ばらつき±5ポイント・20,000回）。台10 と台40。
受け持たせ方：近い3台（輪の上で後ろに続く動いている3台で等しく分ける）と、残り全部で均等。
数える量：使用の割合の平均72・73・75% の止まる台数の平均・全部止まる割合・間の台数の割合、
全部に広がる線（全部止まる回が初めて50%以上になる平均、0.1ポイント刻み）と連鎖の出はじめ（連鎖が初めて起きる平均）。
線は1ポイント刻みで当たりを付け、その手前の0.1ポイント刻みで探す（使用の割合を上げると止まる台は減らない作りなので、
初めて条件を満たす値は同じになる）。
確かめ：近い1台（隣の1台）・2台・5台、ばらつきなしの線（式どおりの値と照らす）、85%、場を作り直す（seed 2732×100＋1〜5、73%）。
場面の乱数は使っていない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, cascade_local, n_stopped, field_check,
                    FIELD_EXPECTED, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2732
D = 0.05
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場、乱数 seed 2721"


def fmt(x, nd):
    return f"{round_half_up(x, nd):.{nd}f}"


def stopped(F, n, m, d, k):
    """k＝None なら残り全部で均等、整数なら近い k 台"""
    f0 = first_mask(F, n)
    u = loads(F, n, m, d)
    dead = cascade_equal(u, f0) if k is None else cascade_local(u, f0, k=k)
    return n_stopped(dead, f0)


def summ(x, n):
    return {"mean": float(x.mean()), "all_pct": float((x == n - 1).mean() * 100), "zero_pct": float((x == 0).mean() * 100),
            "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100), "stopped_share_pct": float(x.mean() / (n - 1) * 100)}


def lines(F, n, d, k, lo):
    """連鎖の出はじめと全部に広がる線（0.1ポイント刻み）。1ポイント刻みで当たりを付けてから細かく探す"""
    cache = {}

    def ev(m):
        m = round(m, 4)
        if m not in cache:
            x = stopped(F, n, m, d, k)
            cache[m] = (bool((x > 0).any()), float((x == n - 1).mean()))
        return cache[m]
    top = round(1 - d - 1e-9, 4)
    coarse = [round(lo + 0.01 * i, 4) for i in range(200) if lo + 0.01 * i < 1 - d - 1e-9]
    c_any = c_half = None
    for m in coarse:
        a, h = ev(m)
        if c_any is None and a:
            c_any = m
        if h >= 0.5:
            c_half = m
            break

    def fine(c, test):
        if c is None:
            return None
        for i in range(9, -1, -1):
            m = round(c - 0.001 * i, 4)
            if m < lo - 1e-9:
                continue
            if test(ev(m)):
                return m
        return c
    first_any = fine(c_any, lambda t: t[0])
    half = fine(c_half, lambda t: t[1] >= 0.5)
    out = {"n": n, "d": d, "k": k, "first_any": first_any, "half": half,
           "all_pct_at_half": ev(half)[1] * 100 if half is not None else None, "n_evals": len(cache), "top_m": top}
    if first_any is not None and first_any > lo:
        out["any_just_below"] = ev(round(first_any - 0.001, 4))[0]
    if half is not None and half > lo:
        out["all_pct_just_below_half"] = ev(round(half - 0.001, 4))[1] * 100
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な値：72・73・75% ----
    main_ = []
    for n in (10, 40):
        for m in (0.72, 0.73, 0.75):
            row = {"n": n, "m": m}
            for key, k in (("local3", 3), ("equal", None), ("neighbor", 1)):
                s = summ(stopped(F, n, m, D, k), n)
                for a, b in s.items():
                    row[f"{key}_{a}"] = b
            main_.append(row)
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 線：近い3台と均等（主な値）、近い1・2・5台（確かめ） ----
    L = []
    for n in (10, 40):
        for k, lo in ((3, 0.65), (None, 0.80), (1, 0.40), (2, 0.55), (5, 0.72)):
            L.append(lines(F, n, D, k, lo))
            print("line", n, k, round(time.time() - t0, 1))
    out["lines"] = L
    # ばらつきなし（式どおり：近い k 台は m＋m÷k＞1 → m＞k÷(k＋1)、均等は m＞(n−1)÷n）
    L0 = []
    for n in (10, 40):
        for k, lo in ((3, 0.70), (1, 0.45), (None, 0.85 if n == 10 else 0.95)):
            r = lines(F, n, 0.0, k, lo)
            r["formula"] = (k / (k + 1)) if k is not None else (n - 1) / n
            L0.append(r)
    out["lines_d0"] = L0
    print("lines", round(time.time() - t0, 1))

    # ---- 確かめ：85% ----
    out["m85"] = [{"n": n, "local3": summ(stopped(F, n, 0.85, D, 3), n), "equal": summ(stopped(F, n, 0.85, D, None), n)}
                  for n in (10, 40)]
    # ---- 確かめ：場を作り直す（73%） ----
    ref = []
    for kk in range(1, 6):
        s = NO * 100 + kk
        Fk = make_field(seed=s)
        row = {"seed": s}
        for n in (10, 40):
            x = summ(stopped(Fk, n, 0.73, D, 3), n)
            row[f"n{n}_mean"] = x["mean"]; row[f"n{n}_all_pct"] = x["all_pct"]; row[f"n{n}_middle_pct"] = x["middle_pct"]
        ref.append(row)
    out["refield"] = ref
    # ---- 図のための並び：近い3台・均等・隣の1台、平均40〜94%（2ポイント刻み） ----
    sweep = []
    for m in np.round(np.arange(0.40, 0.9401, 0.02), 2):
        row = {"m": float(m)}
        for n in (10, 40):
            for key, k in (("local3", 3), ("equal", None), ("neighbor", 1)):
                row[f"{key}_n{n}_share_pct"] = summ(stopped(F, n, float(m), D, k), n)["stopped_share_pct"]
        sweep.append(row)
    out["sweep_note"] = "data/sweep_40_94.csv（止まる台数÷(n−1) の%）"
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for r_ in rows_:
                f.write(",".join("" if r_[k] is None else (f"{r_[k]:.6f}" if isinstance(r_[k], float) else str(r_[k]))
                                 for k in ks) + "\n")
    wcsv(RES / "by_m.csv", main_)
    keys = ["n", "d", "k", "first_any", "half", "all_pct_at_half"]
    wcsv(RES / "lines.csv", [{kk: (("equal" if r[kk] is None else f"local{r[kk]}") if kk == "k" else r[kk]) for kk in keys}
                             for r in L + L0])
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "sweep_40_94.csv", sweep)

    def line_of(n, k):
        return next(r for r in L if r["n"] == n and r["k"] == k)

    # ---- 図1：73% の止まる台数の平均（近い3台と均等、10台・40台） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    r73 = {r["n"]: r for r in main_ if r["m"] == 0.73}
    xs = np.arange(2); wd = 0.32
    for j, (key, col, lab) in enumerate((("local3", ORANGE, "近い3台で受け持つ"), ("equal", BLUE, "残り全部で均等に受け持つ"))):
        ys = [r73[n][f"{key}_mean"] for n in (10, 40)]
        ax.bar(xs + (j - 0.5) * wd, ys, wd, color=col, label=lab)
        for i, n in enumerate((10, 40)):
            ax.text(i + (j - 0.5) * wd, ys[i] + 0.6, f"{fmt(ys[i], 3)}台\n（{n - 1}台中）", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["10台", "40台"])
    ax.set_ylim(0, 28); ax.set_ylabel("1台の止まりで続けて止まる台数の平均")
    ax.set_title("使用の割合の平均73%（ばらつき±5ポイント）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_mean_73.png", SRC + "。20,000回")

    # ---- 図2：止まる台数÷(n−1)、平均40〜94% ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    xs = [r["m"] * 100 for r in sweep]
    for key, col, lab in (("neighbor", GRAY, "隣の1台"), ("local3", ORANGE, "近い3台"), ("equal", BLUE, "残り全部で均等")):
        ax.plot(xs, [r[f"{key}_n10_share_pct"] for r in sweep], "-", color=col, lw=1.8, label=f"{lab}・10台")
        ax.plot(xs, [r[f"{key}_n40_share_pct"] for r in sweep], "--", color=col, lw=1.8, label=f"{lab}・40台")
    ax.set_xlabel("使用の割合の平均（%）"); ax.set_ylabel("止まる台数÷（台数−1）（%）")
    ax.set_xlim(40, 94); ax.set_ylim(-3, 105)
    ax.set_title("受け持つ台の数で、止まりが広がる使用の割合が動く（2ポイント刻み）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.29, 0.12))
    save(fig, f"a{NO}_share_by_m.png", SRC + "。ばらつき±5ポイント。実線10台・破線40台")

    # ---- 図3：全部に広がる線（受け持つ台の数ごと） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    cats = [(1, "隣の1台"), (2, "近い2台"), (3, "近い3台"), (5, "近い5台"), (None, "残り全部で均等")]
    xs = np.arange(len(cats)); wd = 0.36
    for j, (n, col) in enumerate(((10, LIGHT), (40, INK))):
        ys = [line_of(n, k)["half"] * 100 for k, _ in cats]
        ax.bar(xs + (j - 0.5) * wd, ys, wd, color=col, label=f"{n}台")
        for i, y in enumerate(ys):
            ax.text(i + (j - 0.5) * wd, y + 0.8, fmt(y, 1), ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([c for _, c in cats])
    ax.set_ylim(0, 105); ax.set_ylabel("全部に広がる線（%）")
    ax.set_title("全部止まる回が初めて50%以上になる使用の割合の平均（0.1ポイント刻み）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_line_by_k.png", SRC + "。ばらつき±5ポイント")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
