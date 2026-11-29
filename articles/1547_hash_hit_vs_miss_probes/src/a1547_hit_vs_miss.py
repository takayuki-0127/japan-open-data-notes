"""1547 入っている鍵を探す回数と、入っていない鍵を探して「ない」と分かるまでの回数は、詰め具合が上がるとどれだけ開くのか
架空のプログラムの中の表（枠1,000）。鍵の場所は鍵ごとに乱数で引いた場所と見なす（作成者の模型）。seed 1547
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1547
M = 1000
R = 1000
LOADS = [round(0.05 * i, 2) for i in range(2, 20)]   # 0.10〜0.95
MAIN = [0.5, 0.7, 0.9]
MISS_SHARES = [0.0, 0.1, 0.3, 0.5]
SIZES = [10000, 100000]
SRC = "出典：架空のプログラムの中の表（作成者が置いた鍵の場所の乱数、seed 1547）"


def insert_fcfs(H, m):
    """空きを隣へ順に探す方式で、鍵を来た順に入れる（R回を並べて同時に）。鍵ごとのずれを返す"""
    Rn, n = H.shape
    occ = np.zeros((Rn, m), bool)
    disp = np.zeros((Rn, n), np.int32)
    ar = np.arange(Rn)
    for k in range(n):
        pos = H[:, k].copy()
        d = np.zeros(Rn, np.int32)
        idx = np.nonzero(occ[ar, pos])[0]
        while idx.size:
            pos[idx] = (pos[idx] + 1) % m
            d[idx] += 1
            idx = idx[occ[idx, pos[idx]]]
        occ[ar, pos] = True
        disp[:, k] = d
    return disp


def carry_stats(c):
    """場所ごとの鍵の数 c から：ずれの合計と、埋まった枠（どちらも入れる順番によらない）"""
    m = len(c)
    d = np.concatenate([c, c]).astype(np.int64) - 1
    S = np.cumsum(d)
    carry = S - np.minimum(np.minimum.accumulate(S), 0)
    prev = carry[m - 1:2 * m - 1]
    return int(carry[m:].sum()), (prev + c) >= 1


def miss_probes(occ):
    """枠ごとに、そこから探し始めた「ない鍵」の探す回数（空きの枠までの埋まった枠の数＋1）"""
    m = len(occ)
    e = np.nonzero(~occ)[0]
    ee = np.concatenate([e, e + m])
    j = np.arange(m)
    nxt = ee[np.searchsorted(ee, j)]
    return nxt - j + 1


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    nmax = int(round(max(LOADS) * M))
    H = rng.integers(0, M, size=(R, nmax))
    disp = insert_fcfs(H, M)

    rows = []
    chk = 0
    miss_dist = {}
    for a in LOADS:
        n = int(round(a * M))
        hit = disp[:, :n] + 1
        mp_all = np.empty((R, M), np.int32)
        ch_hit, ch_miss = [], []
        for r in range(R):
            c = np.bincount(H[r, :n], minlength=M)
            tot, occ = carry_stats(c)
            chk = max(chk, abs(tot - int(disp[r, :n].sum())))
            mp_all[r] = miss_probes(occ)
            ch_hit.append((c * (c + 1) / 2).sum() / n)      # ②つないでおく方式：入っている鍵
            ch_miss.append(np.maximum(c, 1).mean())          # ②：ない鍵（つないだ鍵と比べた回数、空きの枠なら1回）
        hm, mm = float(hit.mean()), float(mp_all.mean())
        mf = mp_all.ravel()
        if a in (0.5, 0.9):
            miss_dist[str(a)] = [round(float((mf == i).mean() * 100), 2) for i in range(1, 30)] + [round(float((mf >= 30).mean() * 100), 2)]
        rows.append({
            "load": a, "keys": n,
            "hit_mean": round(hm, 3), "miss_mean": round(mm, 3),
            "miss_over_hit": round(mm / hm, 3),
            "hit_p90": float(np.percentile(hit, 90)), "miss_p90": float(np.percentile(mf, 90)),
            "hit_p99": float(np.percentile(hit, 99)), "miss_p99": float(np.percentile(mf, 99)),
            "miss_10plus_pct": round(float((mf >= 10).mean() * 100), 2),
            "hit_10plus_pct": round(float((hit >= 10).mean() * 100), 2),
            "hit_formula": round((1 + 1 / (1 - a)) / 2, 3),
            "miss_formula": round((1 + 1 / (1 - a) ** 2) / 2, 3),
            "samespot_hit_mean": round(float(np.mean(ch_hit)), 3),
            "samespot_miss_mean": round(float(np.mean(ch_miss)), 3),
            "samespot_miss_over_hit": round(float(np.mean(ch_miss) / np.mean(ch_hit)), 3),
        })
    assert chk == 0

    def row(a):
        return next(x for x in rows if abs(x["load"] - a) < 1e-9)

    mix = []
    for a in MAIN:
        x = row(a)
        for p in MISS_SHARES:
            v = (1 - p) * x["hit_mean"] + p * x["miss_mean"]
            mix.append({"load": a, "miss_share": p, "mean_per_query": round(v, 3),
                        "vs_hit_only": round(v / x["hit_mean"], 3)})

    # 確かめ：枠の数を1万・10万に（平均だけ。入れる順番によらない）
    size_rows = []
    for a in MAIN:
        x = row(a)
        size_rows.append({"slots": M, "load": a, "hit_mean": x["hit_mean"], "miss_mean": x["miss_mean"], "miss_over_hit": x["miss_over_hit"]})
    for m in SIZES:
        rr = np.random.default_rng(SEED + m)
        for a in MAIN:
            n = int(round(a * m))
            hs, ms = [], []
            for _ in range(R):
                c = np.bincount(rr.integers(0, m, n), minlength=m)
                tot, occ = carry_stats(c)
                hs.append(1 + tot / n)
                ms.append(miss_probes(occ).mean())
            size_rows.append({"slots": m, "load": a, "hit_mean": round(float(np.mean(hs)), 3),
                              "miss_mean": round(float(np.mean(ms)), 3),
                              "miss_over_hit": round(float(np.mean(ms) / np.mean(hs)), 3)})

    # 書き出し
    keys = list(rows[0].keys())
    with open(RES / "by_load.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in keys) + "\n")
    with open(RES / "miss_share_mix.csv", "w", encoding="utf-8") as f:
        f.write("load,miss_share,mean_per_query,vs_hit_only\n")
        for x in mix:
            f.write(f"{x['load']},{x['miss_share']},{x['mean_per_query']},{x['vs_hit_only']}\n")
    with open(RES / "by_size.csv", "w", encoding="utf-8") as f:
        f.write("slots,load,hit_mean,miss_mean,miss_over_hit\n")
        for x in size_rows:
            f.write(f"{x['slots']},{x['load']},{x['hit_mean']},{x['miss_mean']},{x['miss_over_hit']}\n")
    # data：1回目の表の9割のときの枠ごと
    n9 = int(round(0.9 * M))
    c = np.bincount(H[0, :n9], minlength=M)
    _, occ = carry_stats(c)
    mp = miss_probes(occ)
    with open(DATA / "one_table_90pct_slots.csv", "w", encoding="utf-8") as f:
        f.write("slot,keys_hashed_here,occupied,probes_if_absent_key_starts_here\n")
        for j in range(M):
            f.write(f"{j},{int(c[j])},{int(occ[j])},{int(mp[j])}\n")

    main_json = {
        "slots": M, "reps": R, "seed": SEED,
        "main_loads": [row(a) for a in MAIN],
        "miss_share_mix": mix,
        "size_check": size_rows,
        "miss_probe_share_pct_1_to_29_and_30plus": miss_dist,
        "order_invariant_check_max_diff": chk,
    }
    with open(RES / "a1547_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：入っている鍵とない鍵
    la = [x["load"] for x in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(la, [x["miss_mean"] for x in rows], "o-", color=ORANGE, label="入っていない鍵（「ない」と分かるまで）")
    ax.plot(la, [x["hit_mean"] for x in rows], "o-", color=BLUE, label="入っている鍵")
    for a in MAIN:
        x = row(a)
        ax.annotate(f"{x['miss_mean']:.3f}回", (a, x["miss_mean"]), textcoords="offset points", xytext=(-58, 4), fontsize=9, color=ORANGE)
        ax.annotate(f"{x['hit_mean']:.3f}回", (a, x["hit_mean"]), textcoords="offset points", xytext=(2, -15), fontsize=9, color=BLUE)
    ax.set_xlabel("詰め具合（入れた鍵の数÷枠の数）")
    ax.set_ylabel("探す回数の平均（回、対数の目盛り）")
    ax.set_yscale("log"); ax.set_ylim(0.8, 200); ax.set_xlim(0.05, 1.0)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_title("空きを隣へ順に探す方式の、探す回数の平均（枠1,000、1,000回）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a1547_hit_vs_miss.png", SRC)

    # 図2：ない鍵÷入っている鍵（①と②）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(len(MAIN))
    v1 = [row(a)["miss_over_hit"] for a in MAIN]
    v2 = [row(a)["samespot_miss_over_hit"] for a in MAIN]
    ax.bar(xs - 0.2, v1, width=0.4, color=BLUE, label="①空きを隣へ順に探す方式")
    ax.bar(xs + 0.2, v2, width=0.4, color=GRAY, label="②同じ場所につないでおく方式")
    for i in range(len(MAIN)):
        ax.text(xs[i] - 0.2, v1[i] + 0.12, f"{v1[i]:.3f}倍", ha="center", fontsize=9)
        ax.text(xs[i] + 0.2, v2[i] + 0.3, f"{v2[i]:.3f}倍", ha="center", fontsize=9)
    ax.axhline(1, color=INK, lw=0.8, ls=":", label="1倍（同じ回数）")
    ax.set_xticks(xs); ax.set_xticklabels([f"詰め具合{int(a * 10)}割" for a in MAIN])
    ax.set_ylim(0, max(v1) * 1.15)
    ax.set_ylabel("ない鍵の平均÷入っている鍵の平均（倍）")
    ax.set_title("「ない」と分かるまでの回数は、入っている鍵の何倍か")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1547_gap_ratio.png", SRC)

    # 図3：ない鍵の問い合わせがまざったときの1回あたり
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = [LIGHT, BLUE, ORANGE, INK]
    w = 0.2
    for k, p in enumerate(MISS_SHARES):
        v = [next(x for x in mix if x["load"] == a and x["miss_share"] == p)["mean_per_query"] for a in MAIN]
        ax.bar(xs + (k - 1.5) * w, v, width=w, color=cols[k], label=f"ない鍵が{int(p * 100)}%")
        for i in range(len(MAIN)):
            ax.text(xs[i] + (k - 1.5) * w, v[i] + 0.3, f"{v[i]:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(xs); ax.set_xticklabels([f"詰め具合{int(a * 10)}割" for a in MAIN])
    ax.set_ylim(0, None)
    ax.set_ylabel("1回の問い合わせあたりの探す回数（回）")
    ax.set_title("問い合わせのうち「ない鍵」の割合ごとの、探す回数の平均")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a1547_mix.png", SRC)

    print(json.dumps(main_json["main_loads"], ensure_ascii=False))
    print(mix); print(size_rows)
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
