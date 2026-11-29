"""1349 最初に来た条件の値の見込みで決めた手順を、ほかの値の問い合わせにも使い回すと、件数の多い値では、その値に合った手順より読む行がどれだけ増えるのか？（架空のデータ）

作成者が置いた架空の注文の表（100万行）。列は「店」（500店。店の行の数は偏り1.0：順位の−1乗に比例）と「区分」（2%が返品）。
問い合わせ：店＝ある店 かつ 区分＝返品。手順は2つ（どちらも同じ答えを返す）：
  手順A：店の索引でその店の行を取り出し、区分を確かめる（読む行＝その店の行の数）
  手順B：区分の索引で返品の行を取り出し、店を確かめる（読む行＝返品の行の数）
その値に合った手順＝読む行が少ない方。見込みの件数は、どちらも正しく出せると置く（見込みの外れはない）。
決め方：
  ①最初に来た問い合わせの店の見込みで決め、そのあとの問い合わせすべてに使い回す
  ②値を見ずに平均の見込み（行数÷店の数）で決める
  ③問い合わせごとに、その店に合った手順を選ぶ（いちばん少ない）
問い合わせの来方：(a) どの店も同じ回数、(b) 行の多い店ほど多く（行の数に比例）。
確かめ：店の偏り 0・0.5・1.0・1.5 × 返品の割合 0.2%・2%・10% × 店の数 50・500・5,000 の36通り。
実機では測らず、すべてシミュレーション（読む行の数を数え、時間は測らない）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1349
SRC = "架空の注文の表（作成者が置いた店の偏り・返品の割合からの乱数、seed 1349）"
N = 1_000_000
BASE = dict(skew=1.0, ret=0.02, stores=500)
SKEWS = [0.0, 0.5, 1.0, 1.5]
RETS = [0.002, 0.02, 0.1]
STORES = [50, 500, 5000]


def r(x, d=4):
    return round(float(x), d)


def make_table(rng, skew, ret, stores):
    p = np.arange(1, stores + 1, dtype=float) ** (-skew)
    p /= p.sum()
    store = rng.choice(stores, N, p=p)
    is_ret = rng.random(N) < ret
    m = np.bincount(store, minlength=stores)
    m_ret = np.bincount(store[is_ret], minlength=stores)
    return m, m_ret, int(is_ret.sum())


def analyse(m, rb, stores):
    """手順ごとの読む行と、問い合わせの来方ごとの合計の比"""
    costA = m.astype(float)
    costB = np.full(stores, float(rb))
    best = np.minimum(costA, costB)
    out = {"top_store_rows": int(m.max()), "returns_rows": rb,
           "top_ratio_if_A": r(m.max() / min(m.max(), rb)),
           "stores_A_worse": int((costA > costB).sum()),
           "avg_estimate": r(N / stores, 1), "avg_picks": "A" if N / stores < rb else "B"}
    for key, w in [("uniform", np.ones(stores)), ("by_rows", m.astype(float))]:
        w = w / w.sum()
        tot_best = (w * best).sum()
        tot_A, tot_B = (w * costA).sum() / tot_best, (w * costB).sum() / tot_best
        pA = w[costA <= costB].sum()  # 最初の店で手順A が選ばれる確率
        out[f"{key}_pA_pct"] = r(pA * 100, 2)
        out[f"{key}_total_if_A"] = r(tot_A)
        out[f"{key}_total_if_B"] = r(tot_B)
        out[f"{key}_total_expected_first"] = r(pA * tot_A + (1 - pA) * tot_B)
        out[f"{key}_total_avg_rule"] = r(tot_A if out["avg_picks"] == "A" else tot_B)
    return out, costA, costB, best


def main():
    t0 = time.time()
    # (1) 基本
    m, m_ret, rb = make_table(np.random.default_rng([SEED, 1]), **BASE)
    base, cA, cB, best = analyse(m, rb, BASE["stores"])
    order = np.argsort(-m, kind="stable")
    tab = pd.DataFrame({"rank": np.arange(1, BASE["stores"] + 1), "store": order, "rows": m[order],
                        "returns_in_store": m_ret[order], "read_A": cA[order].astype(int),
                        "read_B": cB[order].astype(int), "read_best": best[order].astype(int)})
    tab["ratio_if_A"] = np.round(tab.read_A / tab.read_best, 4)
    tab["ratio_if_B"] = np.round(tab.read_B / tab.read_best, 4)
    tab.to_csv(DATA / "base_stores.csv", index=False)
    heavy = tab[tab.read_A > tab.read_B]
    light = tab[tab.read_A <= tab.read_B]
    base.update({
        "top_store_share_pct": r(m.max() / N * 100, 2),
        "top5_ratio_if_A": [r(v) for v in tab.ratio_if_A[:5]],
        "heavy_ratio_if_A_range": [r(heavy.ratio_if_A.min()), r(heavy.ratio_if_A.max())],
        "heavy_rows_share_pct": r(heavy.rows.sum() / N * 100, 2),
        "light_ratio_if_B_median": r(light.ratio_if_B.median(), 2), "light_ratio_if_B_max": r(light.ratio_if_B.max(), 1),
        "smallest_store_rows": int(tab.rows.min()),
        "extra_rows_top_if_A": int(tab.read_A[0] - tab.read_best[0]),
        "answer_rows_top": int(tab.returns_in_store[0]),
    })
    # 問い合わせの来方ごとの、1万件の例（最初の値）
    stream = {}
    for key, w in [("uniform", np.ones(BASE["stores"])), ("by_rows", m.astype(float))]:
        rng = np.random.default_rng([SEED, 2, 0 if key == "uniform" else 1])
        q = rng.choice(BASE["stores"], 10_000, p=w / w.sum())
        plan = "A" if cA[q[0]] <= cB[q[0]] else "B"
        used = cA[q] if plan == "A" else cB[q]
        stream[key] = {"first_store_rows": int(m[q[0]]), "plan": plan, "rows_read": int(used.sum()),
                       "rows_read_best": int(best[q].sum()), "ratio": r(used.sum() / best[q].sum())}
    base["stream_10000"] = stream
    meth = []
    for key, lab in [("uniform", "(a)どの店も同じ回数"), ("by_rows", "(b)行の多い店ほど多く")]:
        meth.append({"arrival": lab, "first_value_A": base[f"{key}_total_if_A"], "first_value_B": base[f"{key}_total_if_B"],
                     "first_value_expected": base[f"{key}_total_expected_first"],
                     "avg_rule": base[f"{key}_total_avg_rule"], "per_query": 1.0, "pA_pct": base[f"{key}_pA_pct"]})
    meth = pd.DataFrame(meth)
    meth.to_csv(RES / "base_methods.csv", index=False)

    # (2) 確かめ
    grid = []
    for si, s in enumerate(SKEWS):
        for ri, rt in enumerate(RETS):
            for ni, ns in enumerate(STORES):
                mm, _, rbb = make_table(np.random.default_rng([SEED, 3, si, ri, ni]), s, rt, ns)
                o, *_ = analyse(mm, rbb, ns)
                grid.append({"skew": s, "returns_share": rt, "stores": ns, **o})
    g = pd.DataFrame(grid).rename(columns={"skew": "store_skew"})
    g.to_csv(RES / "grid.csv", index=False)
    sk = g[g.store_skew > 0]
    gs = {
        "top_ratio_if_A_range": [r(g.top_ratio_if_A.min()), r(g.top_ratio_if_A.max())],
        "top_ratio_if_A_range_skew_pos": [r(sk.top_ratio_if_A.min()), r(sk.top_ratio_if_A.max())],
        "combos_with_heavy": int((g.stores_A_worse > 0).sum()),
        "uniform_expected_range": [r(g.uniform_total_expected_first.min()), r(g.uniform_total_expected_first.max())],
        "by_rows_expected_range": [r(g.by_rows_total_expected_first.min()), r(g.by_rows_total_expected_first.max())],
        "by_rows_if_A_range": [r(g.by_rows_total_if_A.min()), r(g.by_rows_total_if_A.max())],
        "uniform_if_B_range": [r(g.uniform_total_if_B.min()), r(g.uniform_total_if_B.max())],
    }
    for s in SKEWS:
        sub = g[g.store_skew == s]
        gs[f"skew{s}_top_ratio_range"] = [r(sub.top_ratio_if_A.min()), r(sub.top_ratio_if_A.max())]
    out = {"base": base, "grid_summary": gs}

    # 図1：上位20店の読む行（手順A を使い回したとき と その店に合った手順）
    fig, ax = plt.subplots(figsize=(8, 4))
    t20 = tab.head(20)
    x = np.arange(20)
    ax.bar(x - 0.2, t20.read_A / 1e4, 0.4, color=ORANGE, label="手順A（店の索引）を使い回す")
    ax.bar(x + 0.2, t20.read_best / 1e4, 0.4, color=BLUE, label="その店に合った手順")
    ax.axhline(rb / 1e4, color=GRAY, lw=1, ls="--")
    ax.text(19.6, rb / 1e4 + 0.4, f"手順B（区分の索引）で読む行 {rb:,}", ha="right", fontsize=8.5, color=INK)
    for i in range(5):
        ax.text(x[i] - 0.2, t20.read_A.iloc[i] / 1e4 + 0.3, f"{t20.ratio_if_A.iloc[i]:.2f}倍", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([str(v) for v in t20["rank"]], fontsize=8)
    ax.set_xlabel("行の多い順の店の順位（500店のうち上位20店）")
    ax.set_ylabel("1回の問い合わせで読む行（万行）")
    ax.set_ylim(0, t20.read_A.max() / 1e4 * 1.15)
    ax.set_title("小さい店で決めた手順Aを使い回すと、大きい店で読む行が増える")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1349_top_stores.png", SRC)

    # 図2：決め方ごとの合計の読む行（③を1とした比）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    labels = ["①最初が\n小さい店\n（手順A）", "①最初が\n大きい店\n（手順B）", "①を最初の\n店の確率\nで平均", "②平均の\n見込みで\n決める", "③問い\n合わせごと\nに選ぶ"]
    for ax, (_, row) in zip(axes, meth.iterrows()):
        vs = [row.first_value_A, row.first_value_B, row.first_value_expected, row.avg_rule, row.per_query]
        bars = ax.bar(range(5), vs, color=[ORANGE, LIGHT, GRAY, GREEN, BLUE], width=0.6)
        for bb, v in zip(bars, vs):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{row.arrival}（最初が小さい店の確率 {row.pA_pct:.2f}%）", fontsize=11)
    axes[0].set_ylabel("読む行の合計（③を1とした比）")
    axes[0].set_ylim(0, max(meth[["first_value_A", "first_value_B", "avg_rule"]].max()) * 1.2)
    fig.suptitle("問い合わせ全体で読む行は、来方と最初の店で決まる", y=1.02)
    save(fig, "a1349_methods.png", SRC, y=-0.04)

    # 図3：確かめ（いちばん大きい店の比）
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, ns in zip(axes, STORES):
        for rt, col in zip(RETS, [ORANGE, BLUE, GREEN]):
            sub = g[(g.stores == ns) & (g.returns_share == rt)].sort_values("store_skew")
            ax.plot(sub.store_skew, sub.top_ratio_if_A, "o-", color=col, label=f"返品{rt * 100:g}%")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
        ax.minorticks_off()
        ax.set_xticks(SKEWS)
        ax.set_title(f"店の数 {ns:,}")
        ax.set_xlabel("店の偏り")
    axes[0].set_ylabel("いちばん大きい店の比（対数）")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("36通り：いちばん大きい店で、手順Aの読む行÷その店に合った手順の読む行", y=1.02)
    save(fig, "a1349_grid.png", SRC, y=-0.04)

    (RES / "a1349_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    out["run_sec"] = r(time.time() - t0, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
