"""1554 印の表で、1つの鍵に印を付ける関数の数を1つずつ増やすと、誤って「ある」の割合は下がり続けるのか、どこから上がるのか？（架空のデータ）

企画63の共通の場：あるかないかを確かめる印の表。印の枠1万個、入れる鍵1,000個、
1つの鍵に印を付ける関数の数を1〜10に変える。鍵ごとの印の場所は、関数ごとに乱数で引いた場所と見なす。
誤って「ある」の割合は、入れていない別の鍵1万個で確かめる。1,000回（乱数の種を固定）。
同じ回の中では、関数の数 k の表は、同じ鍵の1〜k番目の関数の場所を使う（関数の数どうしの比べを揃えるため）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1554
SRC = "出典：架空のプログラムの中の印の表（作成者が置いた印の場所の乱数、seed 1554）"
N_KEYS, N_TEST, KMAX, REPS = 1000, 10000, 10, 1000
M_LIST = [5000, 10000, 20000]  # 基本は1万。5,000・2万は確かめ
M_BASE = 10000


@njit(cache=False)
def run_one(pos, test, m, kmax):
    """pos: 入れる鍵の印の場所 (n, kmax)、test: 入れていない鍵の場所 (t, kmax)。
    戻り値：k ごとの 誤って「ある」の数・印の付いた枠の数・ない鍵1つで見た印の数の合計"""
    n, t = pos.shape[0], test.shape[0]
    fp = np.zeros(kmax, np.int64); filled = np.zeros(kmax, np.int64); looked = np.zeros(kmax, np.int64)
    for k in range(1, kmax + 1):
        bits = np.zeros(m, np.uint8)
        for i in range(n):
            for j in range(k):
                bits[pos[i, j]] = 1
        filled[k - 1] = bits.sum()
        for i in range(t):
            allset = True
            for j in range(k):
                looked[k - 1] += 1
                if bits[test[i, j]] == 0:
                    allset = False
                    break
            if allset:
                fp[k - 1] += 1
    return fp, filled, looked


def formula(m, n, k):
    """式の値：印の枠1つがどの鍵にも印を付けられない確率から出す誤って「ある」の割合"""
    return (1 - (1 - 1 / m) ** (k * n)) ** k


def main():
    rng = np.random.default_rng(SEED)
    fp = {m: np.zeros((REPS, KMAX)) for m in M_LIST}
    fill = {m: np.zeros((REPS, KMAX)) for m in M_LIST}
    look = {m: np.zeros((REPS, KMAX)) for m in M_LIST}
    for r in range(REPS):
        u = rng.random((N_KEYS, KMAX)); ut = rng.random((N_TEST, KMAX))
        for m in M_LIST:
            pos = (u * m).astype(np.int64); test = (ut * m).astype(np.int64)
            f, fl, lk = run_one(pos, test, m, KMAX)
            fp[m][r] = f / N_TEST; fill[m][r] = fl / m; look[m][r] = lk / N_TEST
            if r == 0 and m == M_BASE:
                pos0 = pos.copy()
    # 例の鍵：1〜10億から引いた別々の数（印の場所は鍵ごとに乱数で引いたと見なすので、鍵の値は場所に使わない）
    rk = np.random.default_rng(SEED + 1)
    keys = np.unique(rk.integers(1, 1_000_000_001, size=N_KEYS * 2))[:N_KEYS]
    rk.shuffle(keys)
    d = pd.DataFrame({"key": keys})
    for j in range(KMAX):
        d[f"mark_place_{j + 1}"] = pos0[:, j]
    d.to_csv(DATA / "table_run1_keys.csv", index=False)

    rows = []
    for m in M_LIST:
        for k in range(1, KMAX + 1):
            v = fp[m][:, k - 1] * 100
            rows.append({"mark_slots": m, "keys": N_KEYS, "slots_per_key": m // N_KEYS, "funcs": k,
                         "false_yes_pct_mean": round(float(v.mean()), 4),
                         "false_yes_pct_p10": round(float(np.percentile(v, 10)), 4),
                         "false_yes_pct_p90": round(float(np.percentile(v, 90)), 4),
                         "formula_pct": round(formula(m, N_KEYS, k) * 100, 4),
                         "filled_share_pct": round(float(fill[m][:, k - 1].mean() * 100), 2),
                         "marks_looked_per_absent_key": round(float(look[m][:, k - 1].mean()), 3)})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_funcs.csv", index=False)

    # 回ごとに、誤りがいちばん少なかった関数の数
    best_rows, best_info = [], {}
    for m in M_LIST:
        b = np.argmin(fp[m], axis=1) + 1  # 同じ値なら小さい方
        cnt = np.bincount(b, minlength=KMAX + 1)[1:]
        for k in range(1, KMAX + 1):
            best_rows.append({"mark_slots": m, "funcs": k, "runs_best": int(cnt[k - 1]),
                              "runs_best_pct": round(cnt[k - 1] / REPS * 100, 1)})
        best_info[m] = cnt
    pd.DataFrame(best_rows).to_csv(RES / "best_funcs_by_run.csv", index=False)

    base = tab[tab.mark_slots == M_BASE].set_index("funcs")
    kmin = int(base.false_yes_pct_mean.idxmin())
    # 関数の数を1つ増やしたときの変化
    steps = []
    for k in range(1, KMAX):
        a, b2 = fp[M_BASE][:, k - 1], fp[M_BASE][:, k]
        steps.append({"from": k, "to": k + 1,
                      "change_pct_points": round(float((b2.mean() - a.mean()) * 100), 4),
                      "ratio": round(float(b2.mean() / a.mean()), 4),
                      "runs_lower_pct": round(float((b2 < a).mean() * 100), 1)})
    pd.DataFrame(steps).to_csv(RES / "step_change.csv", index=False)

    rob = {}
    for m in M_LIST:
        t = tab[tab.mark_slots == m].set_index("funcs")
        km = int(t.false_yes_pct_mean.idxmin())
        rob[str(m)] = {"best_funcs_mean": km, "best_false_yes_pct": float(t.false_yes_pct_mean[km]),
                       "funcs1_pct": float(t.false_yes_pct_mean[1]), "funcs10_pct": float(t.false_yes_pct_mean[10]),
                       "formula_best_real": round(m / N_KEYS * np.log(2), 3),
                       "filled_at_best_pct": float(t.filled_share_pct[km])}
    main = {"setting": {"mark_slots": M_BASE, "keys": N_KEYS, "test_keys": N_TEST, "runs": REPS, "funcs": [1, KMAX],
                        "check_slots": M_LIST, "seed": SEED},
            "base": {"best_funcs_mean": kmin,
                     "false_yes_pct": {int(k): float(base.false_yes_pct_mean[k]) for k in base.index},
                     "formula_pct": {int(k): float(base.formula_pct[k]) for k in base.index},
                     "max_abs_gap_to_formula_pct_points": round(float((base.false_yes_pct_mean - base.formula_pct).abs().max()), 4),
                     "formula_best_real": round(M_BASE / N_KEYS * np.log(2), 3),
                     "best_runs_pct": {int(k): round(best_info[M_BASE][k - 1] / REPS * 100, 1) for k in range(1, KMAX + 1)},
                     "ratio_funcs10_to_best": round(float(base.false_yes_pct_mean[10] / base.false_yes_pct_mean[kmin]), 4),
                     "ratio_funcs1_to_best": round(float(base.false_yes_pct_mean[1] / base.false_yes_pct_mean[kmin]), 4)},
            "by_slots": rob}
    (RES / "a1554_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1))

    # 図1：関数の数と誤って「ある」の割合（1万枠）
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ks = np.arange(1, KMAX + 1)
    for ax, lo in zip(axes, [1, 5]):
        sel = ks >= lo
        ax.plot(ks[sel], base.formula_pct.values[sel], color=GRAY, lw=1.5, label="式の値")
        ax.errorbar(ks[sel], base.false_yes_pct_mean.values[sel],
                    yerr=[base.false_yes_pct_mean.values[sel] - base.false_yes_pct_p10.values[sel],
                          base.false_yes_pct_p90.values[sel] - base.false_yes_pct_mean.values[sel]],
                    fmt="o", color=BLUE, capsize=3, label="数えた値（平均・10〜90%）")
        ax.set_xticks(ks[sel]); ax.set_xlabel("1つの鍵に印を付ける関数の数")
        ax.set_ylim(0, None); ax.grid(axis="y", color="#e6e6e6")
    axes[0].set_ylabel("誤って「ある」と出た割合（%）")
    axes[0].set_title("関数の数1〜10")
    axes[1].set_title("5〜10を拡大")
    axes[1].annotate(f"いちばん少ない：{kmin}つ（{base.false_yes_pct_mean[kmin]}%）",
                     xy=(kmin, base.false_yes_pct_mean[kmin]), xytext=(5.2, base.false_yes_pct_mean[kmin] * 0.45),
                     arrowprops=dict(arrowstyle="->", color=INK), fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("印の枠1万・鍵1,000個：誤りは7つまで下がり、8つから上がった（1,000回）", y=1.02)
    save(fig, "a1554_false_rate.png", SRC)

    # 図2：回ごとのいちばん少ない関数の数（1万枠）
    fig, ax = plt.subplots(figsize=(7.5, 4))
    c = best_info[M_BASE] / REPS * 100
    ax.bar(ks, c, color=[ORANGE if k == kmin else LIGHT for k in ks])
    for k, v in zip(ks, c):
        if v > 0:
            ax.text(k, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_ylim(0, max(c) * 1.2)
    ax.set_xlabel("その回でいちばん誤りが少なかった関数の数"); ax.set_ylabel("回の割合（%）")
    ax.set_title("1回ずつ見ると、いちばん少ない関数の数は5〜10に分かれた（1万枠、1,000回）")
    save(fig, "a1554_best_by_run.png", SRC)

    # 図3：印の枠の数を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for m, col in zip(M_LIST, [ORANGE, BLUE, GREEN]):
        t = tab[tab.mark_slots == m]
        ax.plot(t.funcs, t.false_yes_pct_mean, "o-", color=col, label=f"印の枠{m:,}（鍵1つに{m // N_KEYS}枠）")
        km = rob[str(m)]["best_funcs_mean"]
        ax.plot([km], [rob[str(m)]["best_false_yes_pct"]], "s", ms=11, mfc="none", mec=INK)
    ax.set_yscale("log"); ax.set_xticks(ks)
    ax.set_yticks([0.01, 0.1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlabel("1つの鍵に印を付ける関数の数"); ax.set_ylabel("誤って「ある」と出た割合（%、対数の目盛り）")
    ax.set_title("いちばん少ない所（□）は、鍵1つあたりの枠の数で動いた")
    ax.annotate(f"2万枠は10まで下がり続けた\n（調べた範囲の端。式の底は{rob[str(20000)]['formula_best_real']}）", (10, rob[str(20000)]["best_false_yes_pct"]), textcoords="offset points", xytext=(-175, 90), ha="left", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1554_by_slots.png", SRC)


if __name__ == "__main__":
    main()
