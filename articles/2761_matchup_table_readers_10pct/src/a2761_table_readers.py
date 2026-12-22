"""2761 遊ぶ人の1割が前の日の勝ちでなく相性表を見て、勝ち越す相手の多い型を選ぶと、使われる割合の波は何割縮むのか？（相性表）

企画164の共通の場（5つの型の表 TABLE5、選び直す人5%）。表を見る人は table_pick の型を1日目から使い続ける。
式の値・乱数を使わない割合のくり返しの値・シミュレーション（1,000回）の値を分けて出す。
"""
import itertools
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, wave_width, equilibrium, table_pick, field_check, q_inv,
                    FIELD_EXPECTED, TABLE3_ADJ, TABLE5, TYPES3, TYPES5, N_PLAYERS, M_DEF,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED, REPS = 2761, 1000
SRC = "出典：作成者が置いた架空のデータ（記事2761）"


def people(K, fixed):
    """選び直さない人（表を見る人）の人数から、残りの人を等分した1日目を作る"""
    fx = np.asarray(fixed, np.int64)
    rest = N_PLAYERS - int(fx.sum())
    st = np.full(K, rest // K); st[:rest % K] += 1
    return {"fixed": fx, "start": st}


def formula_with_fixed(W, fixed):
    """式で出す落ち着く割合（表を見る人がいるとき）：残りの人が使う型の勝率がどれも同じで、
    残りの人が使わない型の勝率はそれ以下になる割合。表を見る人も入れた全体の割合を返す"""
    K = len(W); f = np.asarray(fixed, float) / N_PLAYERS; free = 1 - f.sum()
    for s in range(1, K + 1):
        for S in itertools.combinations(range(K), s):
            S = list(S)
            A = np.zeros((s + 1, s + 1)); b = np.zeros(s + 1)
            A[:s, :s] = W[np.ix_(S, S)]; A[:s, s] = -1; b[:s] = -(W @ f)[S]
            A[s, :s] = 1; b[s] = free
            try:
                z = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                continue
            if z[:s].min() < -1e-9:
                continue
            x = f.copy(); x[S] += z[:s]
            if (W @ x).max() <= z[s] + 1e-9:
                return x
    raise ValueError("no solution")


def run(W, fixed, seed=SEED, m=M_DEF, long=True):
    kw = {"m": m, **people(len(W), fixed)}
    S = simulate(W, reps=REPS, seed=seed, **kw)
    X = S["X"]; ww = wave_width(X) * 100
    r = {"width_mean": float(ww.mean()), "width_by_type": ww.mean(0).tolist(),
         "sd_mean": float((X[:, 100:].std(1) * 100).mean()),
         "sim_share_101_200": (X[:, 100:].mean((0, 1)) * 100).tolist()}
    if long:
        r["formula_share"] = (formula_with_fixed(W, fixed) * 100).tolist()
        it = iterate(W, **kw)["X"]
        r["iter_width_mean"] = float(wave_width(it).mean() * 100)
        r["iter_width_by_type"] = (wave_width(it)[0] * 100).tolist()
        r["iter_share"] = (eq_iter(W, **kw) * 100).tolist()
    return r, ww, X


def shrink(a, b):
    return 100 * (1 - b / a)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    pk = table_pick(TABLE5)

    def put(K, i, n):
        f = [0] * K; f[i] = n; return f

    a, wa, Xa = run(TABLE5, [0] * 5)
    b, wb, Xb = run(TABLE5, put(5, pk, 1000))
    d = wa.mean(1) - wb.mean(1)
    oth = [k for k in range(5) if k != pk]
    chk = np.abs(np.array(a["formula_share"]) / 100 - equilibrium(TABLE5)).max()
    out["main"] = {
        "pick": TYPES5[pk], "beats": (TABLE5 > 0.5).sum(1).tolist(), "table_mean_pct": (TABLE5.mean(1) * 100).tolist(),
        "none": a, "readers10": b,
        "shrink_pct": shrink(a["width_mean"], b["width_mean"]),
        "shrink_sd_pct": shrink(a["sd_mean"], b["sd_mean"]),
        "drop_pt": float(d.mean()), "drop_se_pt": float(d.std(ddof=1) / np.sqrt(REPS)),
        "runs_narrower_pct": float((d > 0).mean() * 100),
        "width_run_q10_q90_none": [float(q_inv(wa.mean(1), q)) for q in (0.1, 0.9)],
        "width_run_q10_q90_readers10": [float(q_inv(wb.mean(1), q)) for q in (0.1, 0.9)],
        "others_width_none": float(wa[:, oth].mean()), "others_width_readers10": float(wb[:, oth].mean()),
        "others_shrink_pct": shrink(wa[:, oth].mean(), wb[:, oth].mean()),
        "others_drop_se_pt": float((wa[:, oth].mean(1) - wb[:, oth].mean(1)).std(ddof=1) / np.sqrt(REPS)),
        "formula_solver_vs_common_maxdiff": float(chk)}

    # ---- 確かめ ----
    rob = []

    def add(name, W, fixed, base, r=None, **kw):
        r = r or run(W, fixed, **kw)[0]
        rob.append({"variant": name, "width_none": base["width_mean"], "width_readers": r["width_mean"],
                    "shrink_pct": shrink(base["width_mean"], r["width_mean"]),
                    "shrink_sd_pct": shrink(base["sd_mean"], r["sd_mean"])})
        return r
    det = {}
    add("主な置き方（Aに1割）", TABLE5, None, a, r=b)
    det["readers5"] = add("Aに5%", TABLE5, put(5, pk, 500), a)
    det["readers20"] = add("Aに2割", TABLE5, put(5, pk, 2000), a)
    top = int(np.argmax(TABLE5.mean(1)))
    det["readers10_topmean"] = add(f"平均のいちばん高い{TYPES5[top]}に1割", TABLE5, put(5, top, 1000), a)
    det["even10"] = add("5つの型に200人ずつ（1割）", TABLE5, [200] * 5, a)
    p3 = table_pick(TABLE3_ADJ)
    t3a = run(TABLE3_ADJ, [0] * 3)[0]
    det["type3_none"] = t3a
    det["type3_readers10"] = add(f"3つの型の表（{TYPES3[p3]}に1割）", TABLE3_ADJ, put(3, p3, 1000), t3a)
    for m in (0.01, 0.10):
        k = f"m{int(m * 100)}"
        det[k + "_none"] = run(TABLE5, [0] * 5, m=m)[0]
        det[k + "_readers10"] = add(f"選び直す人{int(m * 100)}%（Aに1割）", TABLE5, put(5, pk, 1000), det[k + "_none"], m=m)
    for s in range(1, 6):
        sd = SEED * 100 + s
        add(f"別の種 {sd}（Aに1割）", TABLE5, put(5, pk, 1000), run(TABLE5, [0] * 5, seed=sd, long=False)[0], seed=sd, long=False)
    out["robust"] = rob; out["robust_detail"] = det

    with open(RES / "a2761_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0]); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    bt = []
    for i, t in enumerate(TYPES5):
        for nm, r in (("いない", a), ("1割", b)):
            bt.append({"type": t, "readers": nm, "width_pt": r["width_by_type"][i], "iter_width_pt": r["iter_width_by_type"][i],
                       "formula_share_pct": r["formula_share"][i], "iter_share_pct": r["iter_share"][i],
                       "sim_share_pct": r["sim_share_101_200"][i]})
    wcsv(RES / "by_type.csv", bt)
    with open(DATA / "daily_run1.csv", "w", encoding="utf-8") as f:
        f.write("day," + ",".join(f"none_{t}" for t in TYPES5) + "," + ",".join(f"readers10_{t}" for t in TYPES5) + "\n")
        for k in range(200):
            f.write(f"{k + 1}," + ",".join(f"{v:.4f}" for v in np.r_[Xa[0, k], Xb[0, k]]) + "\n")

    # ---- 図1：型ごとの波の幅 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    va, vb = [a["width_mean"]] + a["width_by_type"], [b["width_mean"]] + b["width_by_type"]
    x = np.arange(6)
    ax.bar(x - 0.2, va, 0.38, color=GRAY, label="表を見る人がいない")
    ax.bar(x + 0.2, vb, 0.38, color=BLUE, label="表を見る人が1割（型Aを使い続ける）")
    for xi, p, q in zip(x, va, vb):
        ax.text(xi - 0.2, p + 0.06, f"{p:.2f}", ha="center", fontsize=8.5); ax.text(xi + 0.2, q + 0.06, f"{q:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["5つの型の平均"] + [f"型{t}" for t in TYPES5])
    ax.set_ylim(0, 5.8); ax.set_ylabel("波の幅（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("縮むのは型A・D・E、型Bは広がり、平均はほとんど変わらない")
    save(fig, "a2761_width_by_type.png", SRC + "。シミュレーション1,000回の平均。波の幅＝101〜200日の最大−最小")

    # ---- 図2：1回目の動き ----
    col = [ORANGE, GREEN, GRAY, BLUE, INK]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, X, tt in ((axes[0], Xa, "表を見る人がいない"), (axes[1], Xb, "表を見る人が1割（型Aを使い続ける）")):
        for i, t in enumerate(TYPES5):
            ax.plot(np.arange(1, 201), X[0, :, i] * 100, color=col[i], lw=1.4, label=f"型{t}")
        ax.axvspan(101, 200, color=LIGHT, alpha=0.25, lw=0)
        ax.set_xlim(1, 200); ax.set_ylim(0, 65); ax.set_xlabel("日"); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("使われる割合（%）")
    axes[1].legend(frameon=False, fontsize=9, ncol=5, loc="upper center", columnspacing=1.0, handlelength=1.4)
    save(fig, "a2761_daily_run1.png", SRC + "。シミュレーションの1回目。うすい青＝波の幅を数えた101〜200日", y=-0.03)

    # ---- 図3：置き方を変えた縮み ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(rob))[::-1]; v = [r["shrink_pct"] for r in rob]
    ax.barh(y, v, color=[BLUE] + [LIGHT] * (len(rob) - 1), height=0.62)
    for yi, vv in zip(y, v):
        ax.text(vv + 0.5, yi, f"{vv:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rob], fontsize=9)
    ax.set_xlim(0, max(v) * 1.15); ax.set_xlabel("波の幅の縮み（%、型の平均、同じ置き方で表を見る人がいないときと比べて）")
    ax.set_title("縮みは、選び直す人の割合と、どの型に集まるかで変わる")
    save(fig, "a2761_robust.png", SRC + "。シミュレーション各1,000回")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
