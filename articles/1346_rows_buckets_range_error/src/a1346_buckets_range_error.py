"""1346 値の分布を区切りごとの件数で持つとき、区切りの数を増やすと、範囲の条件の見込みのずれはどれだけ縮むのか？（架空のデータ）

架空の通販の商品の表（20万行）の「重さ（g、整数）」の列。重さは右に長い山（真ん中300g）に、
よく出る決まった重さ（100・250・500・1000・2000g）の山を2割まぜて置く。
値の分布を「同じ幅の区切り」と「同じ件数ずつの区切り」で持ち、区切りの中は値ごとに同じ件数と見て、
「重さが a〜b g」の件数を見込む。区切りの数を5〜1000に変え、実際の件数と比べる。実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1346
SRC = "架空の通販の商品の重さ（作成者が置いた分布からの乱数、seed 1346）"
N = 200_000
SPIKES = np.array([100, 250, 500, 1000, 2000])
SPIKE_W = np.array([0.25, 0.2, 0.25, 0.2, 0.1])
NBS = [5, 10, 20, 50, 100, 200, 500, 1000]
WIDTHS = {"狭い（行の0.1%）": 0.001, "中くらい（行の1%）": 0.01, "広い（行の10%）": 0.10}
KINDS = {"width": "同じ幅の区切り", "count": "同じ件数ずつの区切り"}


def make_values(rng, n=N, spike=0.2, sigma=0.8, median=300):
    body = np.round(np.exp(rng.normal(np.log(median), sigma, n))).astype(np.int64)
    body = np.clip(body, 1, 20000)
    is_sp = rng.random(n) < spike
    body[is_sp] = rng.choice(SPIKES, is_sp.sum(), p=SPIKE_W)
    return np.sort(body)


def buckets_width(v, nb):
    lo, hi = v[0], v[-1]
    edges = np.floor(np.linspace(lo, hi + 1, nb + 1)).astype(np.int64)
    edges = np.unique(edges)
    L, U = edges[:-1], edges[1:] - 1
    c = np.searchsorted(v, U, side="right") - np.searchsorted(v, L, side="left")
    return L, U, c.astype(float)


def buckets_count(v, nb):
    """同じ件数ずつの区切り。1つの値は2つの区切りにまたがらせない（区切りの境目は値の境目に置く）"""
    vals, cnt = np.unique(v, return_counts=True)
    cum = np.cumsum(cnt)
    targets = np.linspace(0, len(v), nb + 1)[1:]
    ends = np.unique(np.searchsorted(cum, targets - 1e-9))  # 目標の順位を含む値で区切る
    ends = ends[ends < len(vals)]
    if ends[-1] != len(vals) - 1:
        ends = np.r_[ends, len(vals) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    L, U = vals[starts], vals[ends]
    c = cum[ends] - np.r_[0, cum[ends[:-1]]]
    return L, U, c.astype(float)


def estimate(L, U, c, a, b):
    """a〜b（両端を含む、配列）に入る件数の見込み。区切りの中は値ごとに同じ件数と見る"""
    ov = np.clip(np.minimum(U[None, :], b[:, None]) - np.maximum(L[None, :], a[:, None]) + 1, 0, None)
    return (c[None, :] * ov / (U - L + 1)[None, :]).sum(1)


def queries(rng, v, w, nq=3000):
    n = len(v); m = max(int(n * w), 1)
    r = rng.integers(0, n - m, nq)
    return v[r], v[r + m]


def off(est, act):
    est = np.maximum(est, 1.0); act = np.maximum(act, 1.0)
    return np.maximum(est / act, act / est)


def evaluate(v, a, b, nb, kind):
    L, U, c = (buckets_width if kind == "width" else buckets_count)(v, nb)
    act = np.searchsorted(v, b, side="right") - np.searchsorted(v, a, side="left")
    est = np.concatenate([estimate(L, U, c, a[i:i + 500], b[i:i + 500]) for i in range(0, len(a), 500)])
    x = off(est, act)
    return {"median_off": round(float(np.median(x)), 4), "p90_off": round(float(np.quantile(x, .9)), 4),
            "max_off": round(float(x.max()), 4), "share_within_1_1x_pct": round(float((x <= 1.1).mean() * 100), 2),
            "share_within_2x_pct": round(float((x <= 2).mean() * 100), 2), "n_buckets_used": int(len(c))}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    v = make_values(rng)
    vc = pd.Series(v).value_counts().sort_index()
    pd.DataFrame({"weight_g": vc.index, "rows": vc.values}).to_csv(DATA / "weight_value_counts.csv", index=False)
    Q = {wn: queries(np.random.default_rng(SEED + i), v, w) for i, (wn, w) in enumerate(WIDTHS.items())}

    rows = []
    for wn in WIDTHS:
        a, b = Q[wn]
        for kind in KINDS:
            for nb in NBS:
                rows.append({"query_width": wn, "kind": KINDS[kind], "n_buckets": nb, **evaluate(v, a, b, nb, kind)})
    main_tab = pd.DataFrame(rows); main_tab.to_csv(RES / "by_buckets.csv", index=False)

    # 区切りを10→100にしたときの、外れの分（倍率−1）の縮み方
    shrink = []
    for wn in WIDTHS:
        for kind in KINDS.values():
            s = main_tab[(main_tab.query_width == wn) & (main_tab.kind == kind)].set_index("n_buckets")
            e10, e100, e1000 = s.loc[10, "median_off"] - 1, s.loc[100, "median_off"] - 1, s.loc[1000, "median_off"] - 1
            shrink.append({"query_width": wn, "kind": kind, "median_off_10": s.loc[10, "median_off"],
                           "median_off_100": s.loc[100, "median_off"], "median_off_1000": s.loc[1000, "median_off"],
                           "excess_ratio_10_to_100": round(e100 / e10, 4) if e10 > 0 else None,
                           "excess_ratio_100_to_1000": round(e1000 / e100, 4) if e100 > 0 else None,
                           "p90_off_10": s.loc[10, "p90_off"], "p90_off_100": s.loc[100, "p90_off"], "p90_off_1000": s.loc[1000, "p90_off"]})
    shrink = pd.DataFrame(shrink); shrink.to_csv(RES / "shrink_10_100_1000.csv", index=False)

    # 山（決まった重さ）をまたぐか：狭い範囲で、範囲に山の値を含むかどうかで分ける
    a, b = Q["狭い（行の0.1%）"]
    has_sp = np.array([((SPIKES >= x) & (SPIKES <= y)).any() for x, y in zip(a, b)])
    act = np.searchsorted(v, b, side="right") - np.searchsorted(v, a, side="left")
    sp = []
    for kind in KINDS:
        for nb in [10, 100, 1000]:
            L, U, c = (buckets_width if kind == "width" else buckets_count)(v, nb)
            est = np.concatenate([estimate(L, U, c, a[i:i + 500], b[i:i + 500]) for i in range(0, len(a), 500)])
            x = off(est, act)
            sp.append({"kind": KINDS[kind], "n_buckets": nb,
                       "median_off_with_spike": round(float(np.median(x[has_sp])), 4),
                       "median_off_without_spike": round(float(np.median(x[~has_sp])), 4),
                       "n_with_spike": int(has_sp.sum()), "n_without_spike": int((~has_sp).sum()),
                       "share_with_spike_pct": round(float(has_sp.mean() * 100), 2)})
    sp = pd.DataFrame(sp); sp.to_csv(RES / "narrow_with_without_spike.csv", index=False)

    # 27通り：山の割合 × 右への長さ（ばらつき）× 範囲の広さ
    grid = []
    k = 0
    for spike in [0.0, 0.2, 0.4]:
        for sigma in [0.5, 0.8, 1.2]:
            vv = make_values(np.random.default_rng(SEED * 100 + k), n=100_000, spike=spike, sigma=sigma)
            for wn, w in WIDTHS.items():
                k += 1
                aa, bb = queries(np.random.default_rng(SEED * 1000 + k), vv, w, nq=1500)
                rec = {"spike_share": spike, "sigma": sigma, "query_width": wn}
                for kind in KINDS:
                    for nb in [10, 100]:
                        rec[f"{kind}_{nb}_median_off"] = evaluate(vv, aa, bb, nb, kind)["median_off"]
                grid.append(rec)
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    g = grid
    gs = {"count_10_min": float(g.count_10_median_off.min()), "count_10_max": float(g.count_10_median_off.max()),
          "count_100_min": float(g.count_100_median_off.min()), "count_100_max": float(g.count_100_median_off.max()),
          "width_10_min": float(g.width_10_median_off.min()), "width_10_max": float(g.width_10_median_off.max()),
          "width_100_min": float(g.width_100_median_off.min()), "width_100_max": float(g.width_100_median_off.max()),
          "n_count100_better_than_width100": int((g.count_100_median_off < g.width_100_median_off).sum()),
          "n_width100_worse_than_count10": int((g.width_100_median_off > g.count_10_median_off).sum()),
          "n_count_shrinks": int((g.count_100_median_off <= g.count_10_median_off).sum())}

    out = {"setup": {"rows": N, "median_g": 300, "sigma": 0.8, "spike_share": 0.2, "spikes_g": SPIKES.tolist(),
                     "spike_weights": SPIKE_W.tolist(), "clip_g": [1, 20000], "queries_per_width": 3000},
           "data": {"min": int(v[0]), "max": int(v[-1]), "median": float(np.median(v)), "distinct": int(len(vc)),
                    "share_le_1000g_pct": round(float((v <= 1000).mean() * 100), 2),
                    "width_10_first_bucket_share_pct": round(float(buckets_width(v, 10)[2][0] / N * 100), 2),
                    "width_10_bucket_width_g": int(buckets_width(v, 10)[1][0] - buckets_width(v, 10)[0][0] + 1)},
           "by_buckets": main_tab.to_dict("records"), "shrink": shrink.to_dict("records"),
           "narrow_spike": sp.to_dict("records"), "grid_summary": gs}
    json.dump(out, open(RES / "a1346_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：区切りの数と外れ（中央値）
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, wn in zip(axes, WIDTHS):
        for kind, col in [("同じ幅の区切り", ORANGE), ("同じ件数ずつの区切り", BLUE)]:
            s = main_tab[(main_tab.query_width == wn) & (main_tab.kind == kind)]
            ax.plot(s.n_buckets, s.median_off, "o-", color=col, ms=4, label=f"{kind}（中央値）")
            ax.plot(s.n_buckets, s.p90_off, "--", color=col, lw=1, label=f"{kind}（上から1割の所）")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(NBS, [str(x) for x in NBS], fontsize=8)
        ax.minorticks_off(); ax.set_title(f"範囲：{wn}", fontsize=10.5); ax.set_xlabel("区切りの数（対数の目盛り）")
        ax.axhline(1, color=GRAY, lw=.6)
    axes[0].set_ylabel("何倍外れたか（対数の目盛り）")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle("区切りを増やすと外れは縮むが、縮み方は区切り方と範囲の広さで大きく違う", fontsize=12, y=1.03)
    save(fig, "a1346_by_buckets.png", SRC)

    # 図2：分布と、区切り10個の見え方（1〜3000g）
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    m = vc.index <= 3000
    ax.bar(vc.index[m], vc.values[m], width=1, color=GRAY, label="実際の値ごとの件数")
    ax.plot(SPIKES[SPIKES <= 3000], vc.loc[SPIKES[SPIKES <= 3000]].values, "v", color=INK, ms=6, label="決まった重さの山（100・250・500・1000・2000g）")
    for kind, col in [("width", ORANGE), ("count", BLUE)]:
        L, U, c = (buckets_width if kind == "width" else buckets_count)(v, 10)
        for i in range(len(c)):
            if L[i] > 3000:
                continue
            ax.hlines(c[i] / (U[i] - L[i] + 1), L[i], min(U[i], 3000), color=col, lw=2,
                      label=f"{KINDS[kind]}（10個）で見た値ごとの件数" if i == 0 else None)
    ax.set_yscale("log"); ax.set_ylim(0.2, 3e6); ax.set_xlabel("重さ（g）。3,000gまでを表示"); ax.set_ylabel("値ごとの件数（対数の目盛り）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=1)
    ax.set_title("区切りが10個だと、決まった重さの山は区切りの中にならされる")
    save(fig, "a1346_distribution.png", SRC)

    # 図3：狭い範囲、山を含むか含まないか
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    lab = [f"{r.kind.replace('の区切り', '')}\n{r.n_buckets}個" for r in sp.itertuples()]
    x = np.arange(len(sp)); w = .38
    ax.bar(x - w / 2, sp.median_off_with_spike, w, color=ORANGE, label="範囲に決まった重さの山を含む")
    ax.bar(x + w / 2, sp.median_off_without_spike, w, color=BLUE, label="含まない")
    for i in range(len(sp)):
        ax.text(x[i] - w / 2, sp.median_off_with_spike.iloc[i] * 1.03, f"{sp.median_off_with_spike.iloc[i]:g}", ha="center", fontsize=7.5)
        ax.text(x[i] + w / 2, sp.median_off_without_spike.iloc[i] * 1.03, f"{sp.median_off_without_spike.iloc[i]:g}", ha="center", fontsize=7.5)
    ax.set_xticks(x, lab, fontsize=8); ax.set_ylim(0, None); ax.set_ylabel("何倍外れたか（中央値）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("狭い範囲（行の0.1%）：区切りを増やしたときの外れ")
    save(fig, "a1346_narrow_spike.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_buckets",)}, ensure_ascii=False, indent=1)[:7000])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
