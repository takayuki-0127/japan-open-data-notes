"""1546 空きを隣へ順に探す方式で、詰め具合を5割から9割に上げると、入っている鍵を探す回数は詰め具合の比の1.8倍で済むのか
架空のプログラムの中の表（枠1,000）。鍵の場所は鍵ごとに乱数で引いた場所と見なす（作成者の模型）。seed 1546
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1546
M = 1000                         # 枠の数（基本）
R = 1000                         # くり返し
LOADS = [round(0.05 * i, 2) for i in range(2, 20)]   # 0.10〜0.95
MAIN = [0.5, 0.6, 0.7, 0.8, 0.9]
SIZES = [1000, 10000, 100000]
SRC = "出典：架空のプログラムの中の表（作成者が置いた鍵の場所の乱数、seed 1546）"
# 874「利用が8割を超えると、待ち時間はなぜ急に伸びるのか？」の results/steady_state.csv の値（窓口1つ・処理2分）
REF874 = {"wait_50_sim_min": 2.014, "wait_90_sim_min": 18.27, "wait_50_formula_min": 2.0, "wait_90_formula_min": 18.0}


def insert_fcfs(H, m):
    """空きを隣へ順に探す方式で、鍵を来た順に入れる（R回を並べて同時に）。鍵ごとのずれ（隣へ進んだ枠の数）を返す"""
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
    """場所ごとの鍵の数 c から、入れる順番によらない量を出す：ずれの合計、埋まった枠、鍵の入った固まりの長さ"""
    m = len(c)
    d = np.concatenate([c, c]).astype(np.int64) - 1
    S = np.cumsum(d)
    carry = S - np.minimum(np.minimum.accumulate(S), 0)
    car = carry[m:]
    prev = carry[m - 1:2 * m - 1]
    occ = (prev + c) >= 1
    return int(car.sum()), occ


def runs_of(occ):
    """円く並んだ枠の、埋まった固まりの長さの一覧"""
    m = len(occ)
    e = np.nonzero(~occ)[0]
    if e.size == 0:
        return np.array([m])
    gaps = np.diff(np.concatenate([e, [e[0] + m]])) - 1
    return gaps[gaps > 0]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    nmax = int(round(max(LOADS) * M))
    H = rng.integers(0, M, size=(R, nmax))
    disp = insert_fcfs(H, M)

    rows = []
    check_max_diff = 0
    for a in LOADS:
        n = int(round(a * M))
        pr = disp[:, :n] + 1
        rep_mean = pr.mean(axis=1)
        clus = []
        for r in range(R):
            c = np.bincount(H[r, :n], minlength=M)
            tot, occ = carry_stats(c)
            check_max_diff = max(check_max_diff, abs(tot - int(disp[r, :n].sum())))
            L = runs_of(occ)
            clus.append((L * L).sum() / L.sum())        # 鍵（埋まった枠）から見た固まりの長さの平均
        flat = pr.ravel()
        rows.append({
            "load": a, "keys": n,
            "mean_probes": round(float(pr.mean()), 3),
            "rep_mean_p10": round(float(np.percentile(rep_mean, 10)), 3),
            "rep_mean_p90": round(float(np.percentile(rep_mean, 90)), 3),
            "extra_probes": round(float(pr.mean() - 1), 3),
            "key_p90": float(np.percentile(flat, 90)),
            "key_p99": float(np.percentile(flat, 99)),
            "share_10plus_pct": round(float((flat >= 10).mean() * 100), 2),
            "first_try_pct": round(float((flat == 1).mean() * 100), 2),
            "cluster_len_from_key": round(float(np.mean(clus)), 2),
            "formula_large_table": round((1 + 1 / (1 - a)) / 2, 3),
            "proportional_from_50": round(1.5 * a / 0.5, 3),
        })
    assert check_max_diff == 0, "ずれの合計が、入れる順番によらない計算と一致しない"

    def row(a):
        return next(x for x in rows if abs(x["load"] - a) < 1e-9)

    r5, r9 = row(0.5), row(0.9)
    u5, u9 = float((disp[:, :500] + 1).mean()), float((disp[:, :900] + 1).mean())   # 丸める前の平均
    ratios = {
        "load_ratio": 1.8,
        "mean_probes_ratio": round(u9 / u5, 3),
        "extra_probes_ratio": round((u9 - 1) / (u5 - 1), 3),
        "mean_probes_ratio_90_vs_70": round(u9 / float((disp[:, :700] + 1).mean()), 3),
        "formula_max_abs_diff_upto_80": round(max(abs(x["mean_probes"] - x["formula_large_table"]) for x in rows if x["load"] <= 0.8), 3),
        "key_p90_ratio": round(r9["key_p90"] / r5["key_p90"], 3),
        "key_p99_ratio": round(r9["key_p99"] / r5["key_p99"], 3),
        "cluster_ratio": round(r9["cluster_len_from_key"] / r5["cluster_len_from_key"], 3),
        "formula_mean_ratio": round(r9["formula_large_table"] / r5["formula_large_table"], 3),
        "ref874_wait_ratio_sim": round(REF874["wait_90_sim_min"] / REF874["wait_50_sim_min"], 3),
        "ref874_wait_ratio_formula": round(REF874["wait_90_formula_min"] / REF874["wait_50_formula_min"], 3),
    }

    # 確かめ：枠の数を1万・10万に（平均は入れる順番によらないので、場所ごとの鍵の数から出す）
    size_rows = []
    for m in SIZES:
        rr = np.random.default_rng(SEED + m)
        means = {}
        if m == M:      # 枠1,000は本体の1,000回をそのまま使う
            for a in MAIN:
                pm = (disp[:, :int(round(a * M))] + 1).mean(axis=1)
                means[a] = float(pm.mean())
                size_rows.append({"slots": m, "load": a, "mean_probes": round(means[a], 3),
                                  "rep_p10": round(float(np.percentile(pm, 10)), 3),
                                  "rep_p90": round(float(np.percentile(pm, 90)), 3)})
        for a in (MAIN if m != M else []):
            n = int(round(a * m))
            v = []
            for _ in range(R):
                c = np.bincount(rr.integers(0, m, n), minlength=m)
                tot, _ = carry_stats(c)
                v.append(1 + tot / n)
            means[a] = float(np.mean(v))
            size_rows.append({"slots": m, "load": a, "mean_probes": round(means[a], 3),
                              "rep_p10": round(float(np.percentile(v, 10)), 3),
                              "rep_p90": round(float(np.percentile(v, 90)), 3)})
        for x in size_rows:
            if x["slots"] == m:
                x["ratio_to_50"] = round(means[x["load"]] / means[0.5], 3)
                x["extra_ratio_to_50"] = round((means[x["load"]] - 1) / (means[0.5] - 1), 3)

    # 書き出し
    keys = ["load", "keys", "mean_probes", "rep_mean_p10", "rep_mean_p90", "extra_probes", "key_p90", "key_p99",
            "share_10plus_pct", "first_try_pct", "cluster_len_from_key", "formula_large_table", "proportional_from_50"]
    with open(RES / "by_load.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in keys) + "\n")
    sk = ["slots", "load", "mean_probes", "rep_p10", "rep_p90", "ratio_to_50", "extra_ratio_to_50"]
    with open(RES / "by_size.csv", "w", encoding="utf-8") as f:
        f.write(",".join(sk) + "\n")
        for x in size_rows:
            f.write(",".join(str(x[k]) for k in sk) + "\n")
    # 1回目の表の9割のときの鍵（data）
    keys_r = np.random.default_rng(SEED + 1).choice(10 ** 9, size=900, replace=False) + 1
    with open(DATA / "one_table_90pct.csv", "w", encoding="utf-8") as f:
        f.write("key,home_slot,placed_slot,probes\n")
        for k in range(900):
            hs = int(H[0, k]); d = int(disp[0, k])
            f.write(f"{int(keys_r[k])},{hs},{(hs + d) % M},{d + 1}\n")
    # 鍵ごとの回数の分け方（5割・9割）
    dist = {}
    for a in (0.5, 0.9):
        n = int(round(a * M))
        flat = (disp[:, :n] + 1).ravel()
        b = [round(float((flat == i).mean() * 100), 2) for i in range(1, 20)] + [round(float((flat >= 20).mean() * 100), 2)]
        dist[str(a)] = b
    main_json = {
        "slots": M, "reps": R, "seed": SEED,
        "main_loads": [row(a) for a in MAIN],
        "ratio_90_vs_50": ratios,
        "ref_874": REF874,
        "size_check": size_rows,
        "key_probe_share_pct_1_to_19_and_20plus": dist,
        "order_invariant_check_max_diff": check_max_diff,
        "run_sec": None,
    }

    # 図1：探す回数の平均と詰め具合
    la = [x["load"] for x in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(la, [x["mean_probes"] for x in rows], "o-", color=BLUE, label="入っている鍵を探す回数の平均（乱数で数えた値）")
    ax.plot(la, [x["formula_large_table"] for x in rows], "--", color=GRAY, label="大きい表で成り立つ近似の式")
    ax.plot(la, [x["proportional_from_50"] for x in rows], ":", color=ORANGE, lw=2, label="5割の値から詰め具合に比例して伸びた場合")
    for a in (0.5, 0.9):
        x = row(a)
        ax.annotate(f"{x['mean_probes']:.3f}回", (a, x["mean_probes"]), textcoords="offset points", xytext=(-20, 12) if a == 0.5 else (-62, 2), fontsize=9, color=INK, arrowprops=None if a == 0.5 else dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xlabel("詰め具合（入れた鍵の数÷枠の数）")
    ax.set_ylabel("探す回数（回）")
    ax.set_ylim(0, None); ax.set_xlim(0.05, 1.0)
    ax.set_title("詰め具合を上げたときの、入っている鍵を探す回数の平均（枠1,000）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1546_probe_curve.png", SRC)

    # 図2：9割÷5割の倍率
    lab = ["詰め具合の比", "探す回数の平均", "1回目より多く\n探した分の平均", "鍵ごとの回数の\n90%点", "（参考）874の\n窓口の平均の待ち"]
    val = [ratios["load_ratio"], ratios["mean_probes_ratio"], ratios["extra_probes_ratio"], ratios["key_p90_ratio"], ratios["ref874_wait_ratio_sim"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = [GRAY, BLUE, BLUE, LIGHT, GREEN]
    ax.bar(range(5), val, color=cols)
    for i, v in enumerate(val):
        ax.text(i, v + 0.15, f"{v:.3f}倍" if i else "1.8倍", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, max(val) * 1.15)
    ax.set_ylabel("9割のとき÷5割のとき（倍）")
    ax.set_title("詰め具合を5割から9割にしたときの倍率（枠1,000、1,000回）")
    save(fig, "a1546_ratio_bars.png", SRC)

    # 図3：鍵ごとの回数の分け方
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(20)
    ax.bar(xs - 0.2, dist["0.5"], width=0.4, color=LIGHT, label="詰め具合5割")
    ax.bar(xs + 0.2, dist["0.9"], width=0.4, color=BLUE, label="詰め具合9割")
    ax.set_xticks(xs); ax.set_xticklabels([str(i) for i in range(1, 20)] + ["20以上"], fontsize=8)
    ax.set_xlabel("その鍵を見つけるまでに探す回数（回）")
    ax.set_ylabel("鍵の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("入っている鍵ごとの探す回数の分け方（枠1,000、1,000回）")
    ax.legend(frameon=False)
    save(fig, "a1546_key_dist.png", SRC)

    main_json["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1546_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in main_json.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps({"ratios": ratios, "main": [row(a) for a in MAIN]}, ensure_ascii=False, indent=1))
    print("sizes", size_rows)
    print("run_sec", main_json["run_sec"])


if __name__ == "__main__":
    main()
