"""1556 空きを隣へ順に探す方式とつないでおく方式を、探す回数の平均がそろう詰め具合で比べると、いちばん多く探す回数（遅い1回）はどれだけ違うのか？（架空のデータ）

企画63の共通の場：架空のプログラムの中の表。枠の数1,000（確かめで1万・10万）。
鍵の場所は、鍵ごとに乱数で引いた場所と見なす。
①空きを隣へ順に探す方式：詰め具合5割・7割・9割まで鍵を入れる。
②重なった鍵を同じ場所につないでおく方式：つないだ列の後ろに足す。①の入っている鍵を探す回数の平均とそろうように、鍵の数（詰め具合）を決める。
探す回数：入っている鍵を見つけるまでに、枠の中の鍵と比べた回数。①は「家の枠から何個目で見つかったか」、②は「つないだ列の何番目か」。
各1,000回（乱数の種を固定）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1556
SRC = "出典：架空のプログラムの中の表（作成者が置いた鍵の場所の乱数、seed 1556）"
LOADS = [0.5, 0.7, 0.9]
SIZES = [(1000, 1000), (10000, 1000), (100000, 1000)]  # (枠の数, 回数)
HMAX = 100000


@njit(cache=False)
def probe_insert(homes, m):
    """空きを隣へ順に探す方式に、homes の順に入れる。戻り値：鍵ごとの探す回数（見つけるまでに比べた枠の数）"""
    used = np.zeros(m, np.uint8)
    out = np.empty(homes.shape[0], np.int64)
    for i in range(homes.shape[0]):
        p = homes[i]; d = 0
        while used[p]:
            p += 1
            if p == m:
                p = 0
            d += 1
        used[p] = 1
        out[i] = d + 1
    return out


@njit(cache=False)
def chain_insert(homes, m):
    """つないでおく方式に、homes の順に列の後ろへ足す。戻り値：鍵ごとの探す回数（列の何番目か）"""
    ln = np.zeros(m, np.int64)
    out = np.empty(homes.shape[0], np.int64)
    for i in range(homes.shape[0]):
        ln[homes[i]] += 1
        out[i] = ln[homes[i]]
    return out


def summarize(maxes, means, hist):
    cum = np.cumsum(hist) / hist.sum()
    p = lambda q: int(np.searchsorted(cum, q))
    return {"mean_probes": round(float(np.mean(means)), 4),
            "worst_mean": round(float(np.mean(maxes)), 2),
            "worst_p10": round(float(np.percentile(maxes, 10)), 2), "worst_p90": round(float(np.percentile(maxes, 90)), 2),
            "worst_min": int(np.min(maxes)), "worst_max": int(np.max(maxes)),
            "p99_single": p(0.99), "p999_single": p(0.999),
            "share_over10_pct": round(float(hist[11:].sum() / hist.sum() * 100), 4)}


def run_case(rng, m, reps, n, kind, keep=None):
    maxes, means = np.zeros(reps), np.zeros(reps)
    hist = np.zeros(HMAX + 1, np.int64)
    for r in range(reps):
        homes = rng.integers(0, m, size=n)
        pr = probe_insert(homes, m) if kind == "probe" else chain_insert(homes, m)
        maxes[r] = pr.max(); means[r] = pr.mean()
        hist += np.bincount(np.minimum(pr, HMAX), minlength=HMAX + 1)
        if r == 0 and keep is not None:
            keep.append((homes.copy(), pr.copy()))
    return maxes, means, hist


def main():
    rng = np.random.default_rng(SEED)
    rows, dists, ex = [], {}, {}
    for m, reps in SIZES:
        for a in LOADS:
            n_p = int(round(a * m))
            keep_p, keep_c = [], []
            mx_p, mn_p, h_p = run_case(rng, m, reps, n_p, "probe", keep_p)
            target = float(np.mean(mn_p))
            # つないでおく方式で、探す回数の平均の見込み 1＋（鍵の数−1）÷（2×枠の数）が target になる鍵の数
            n_c = int(round(2 * m * (target - 1))) + 1
            mx_c, mn_c, h_c = run_case(rng, m, reps, n_c, "chain", keep_c)
            # 鍵の数をそろえる確かめ：鍵は n_p 個のまま、つないでおく方式の枠の数を減らして同じ詰め具合にする
            m_c2 = int(round(n_p / (n_c / m)))
            mx_c2, mn_c2, h_c2 = run_case(rng, m_c2, reps, n_p, "chain")
            sp, sc, sc2 = summarize(mx_p, mn_p, h_p), summarize(mx_c, mn_c, h_c), summarize(mx_c2, mn_c2, h_c2)
            rows.append({"slots": m, "runs": reps, "probe_load": a, "probe_keys": n_p,
                         "chain_keys": n_c, "chain_load": round(n_c / m, 3),
                         **{f"probe_{k}": v for k, v in sp.items()}, **{f"chain_{k}": v for k, v in sc.items()},
                         "worst_ratio": round(sp["worst_mean"] / sc["worst_mean"], 3),
                         "samekeys_chain_slots": m_c2, "samekeys_chain_load": round(n_p / m_c2, 3),
                         "samekeys_chain_mean_probes": sc2["mean_probes"], "samekeys_chain_worst_mean": sc2["worst_mean"],
                         "samekeys_worst_ratio": round(sp["worst_mean"] / sc2["worst_mean"], 3)})
            if m == 1000:
                dists[a] = (h_p, h_c)
                ex[a] = (keep_p[0], keep_c[0])
                if a == 0.9:
                    pd.DataFrame({"slots": m, "probe_load": a, "probe_worst": mx_p, "chain_worst": mx_c}).to_csv(
                        RES / "worst_by_run_1000_09.csv", index_label="run")
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_load_size.csv", index=False)

    # 例の鍵（1回目、1,000枠・9割）：鍵の値は1〜10億から引いた別々の数。場所は鍵ごとに乱数で引いたと見なすので、鍵の値は場所に使わない
    rk = np.random.default_rng(SEED + 1)
    (hp, pp), (hc, pc) = ex[0.9]
    kp = np.unique(rk.integers(1, 1_000_000_001, size=len(hp) * 2))[:len(hp)]; rk.shuffle(kp)
    kc = np.unique(rk.integers(1, 1_000_000_001, size=len(hc) * 2))[:len(hc)]; rk.shuffle(kc)
    pd.DataFrame({"insert_order": np.arange(1, len(hp) + 1), "key": kp, "home_slot": hp, "probes": pp}).to_csv(
        DATA / "run1_probe_load09.csv", index=False)
    pd.DataFrame({"insert_order": np.arange(1, len(hc) + 1), "key": kc, "home_slot": hc, "probes": pc}).to_csv(
        DATA / "run1_chain_matched09.csv", index=False)

    # 1回ずつの探す回数の分かれ方（1,000枠）
    drows = []
    for a in LOADS:
        h_p, h_c = dists[a]
        top = max(np.nonzero(h_p)[0].max(), np.nonzero(h_c)[0].max())
        for v in range(1, top + 1):
            if h_p[v] or h_c[v]:
                drows.append({"probe_load": a, "probes": v, "probe_share_pct": round(h_p[v] / h_p.sum() * 100, 5),
                              "chain_share_pct": round(h_c[v] / h_c.sum() * 100, 5)})
    pd.DataFrame(drows).to_csv(RES / "probe_count_share_1000.csv", index=False)

    base = tab[tab.slots == 1000].set_index("probe_load")
    main = {"setting": {"slots": [s for s, _ in SIZES], "runs": [r for _, r in SIZES], "probe_loads": LOADS, "seed": SEED},
            "base_1000": {str(a): {k: (v.item() if hasattr(v, "item") else v) for k, v in base.loc[a].items()} for a in LOADS},
            "worst_ratio_range_all": [float(tab.worst_ratio.min()), float(tab.worst_ratio.max())],
            "samekeys_worst_ratio_range_all": [float(tab.samekeys_worst_ratio.min()), float(tab.samekeys_worst_ratio.max())],
            "by_size": {str(s): {str(a): {"probe_worst_mean": float(r.probe_worst_mean), "chain_worst_mean": float(r.chain_worst_mean),
                                          "worst_ratio": float(r.worst_ratio), "probe_mean": float(r.probe_mean_probes),
                                          "chain_mean": float(r.chain_mean_probes)}
                                 for a, r in tab[tab.slots == s].set_index("probe_load").iterrows()} for s, _ in SIZES}}
    (RES / "a1556_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1))

    # 図1：平均がそろったときの遅い1回（1,000枠）
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    x = np.arange(len(LOADS)); w = 0.36
    for off, pre, col, lab in [(-w / 2, "probe", ORANGE, "①空きを隣へ順に探す"), (w / 2, "chain", BLUE, "②つないでおく")]:
        v = base[f"{pre}_worst_mean"].values
        lo = v - base[f"{pre}_worst_p10"].values; hi = base[f"{pre}_worst_p90"].values - v
        ax.bar(x + off, v, w, color=col, label=lab, yerr=[lo, hi], capsize=3, ecolor=INK)
        for xi, vi, top in zip(x + off, v, base[f"{pre}_worst_p90"].values):
            ax.text(xi, top + 3, f"{vi}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"平均 ①{base.loc[a, 'probe_mean_probes']}回・②{base.loc[a, 'chain_mean_probes']}回\n"
                        f"詰め具合 ①{a}・②{base.loc[a, 'chain_load']}" for a in LOADS], fontsize=9)
    ax.set_xlabel("入っている鍵を探す回数の平均と詰め具合")
    ax.set_ylim(0, None); ax.set_ylabel("表ごとのいちばん多い探す回数（回、平均）")
    ax.set_title("平均をそろえても、遅い1回は①のほうがずっと多かった（1,000枠、1,000回、線は10〜90%）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a1556_worst.png", SRC)

    # 図2：探す回数の分かれ方（9割と、そろえた②）
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    h_p, h_c = dists[0.9]
    for h, col, lab in [(h_p, ORANGE, "①空きを隣へ順に探す（9割）"), (h_c, BLUE, f"②つないでおく（詰め具合{base.loc[0.9, 'chain_load']}）")]:
        c = 1 - np.cumsum(h) / h.sum()
        v = np.arange(len(h))
        sel = (c > 0) & (v >= 1)
        ax.step(v[sel], c[sel] * 100, where="post", color=col, label=lab)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_yticks([0.0001, 0.001, 0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("探す回数（回、対数の目盛り）"); ax.set_ylabel("この回数を超えた鍵の割合（%、対数の目盛り）")
    ax.set_title(f"平均はほぼ同じ（{base.loc[0.9, 'probe_mean_probes']}回）でも、①は長い裾を引いた（1,000枠の1,000回の鍵すべて）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a1556_tail.png", SRC)

    # 図3：枠の数を変えた確かめ（遅い1回の倍）
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for a, col in zip(LOADS, [GREEN, BLUE, ORANGE]):
        t = tab[tab.probe_load == a]
        ax.plot(range(len(SIZES)), t.worst_ratio, "o-", color=col, label=f"①{int(a * 10)}割とそろえた②")
        for i, v in enumerate(t.worst_ratio):
            ax.text(i + 0.06, v + 0.5, f"{v}", fontsize=9, va="bottom")
    ax.set_xticks(range(len(SIZES))); ax.set_xticklabels([f"{s:,}枠（{r:,}回）" for s, r in SIZES])
    ax.set_ylim(0, None); ax.set_ylabel("遅い1回の比（①÷②、倍）")
    ax.set_title("枠を増やすと、遅い1回の差は広がった", fontsize=11)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a1556_by_size.png", SRC)


if __name__ == "__main__":
    main()
