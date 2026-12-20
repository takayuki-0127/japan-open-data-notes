"""2430 最初に見つけた見張りだけを数えると、入口から遠い見張りが見つけられる数を何%少なく見るのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、既定の見張り3人（G1〜G3、90度・距離5、5秒ごとに90度）を当てる。
「見つけられる数」＝その見張りだけを置いたときに見つかる人数（detect の by の合計）。
「最初に見つけた見張り」＝見える所に最初に入った点の番号がいちばん小さい見張り（同じ点なら番号の小さい見張り）。
少なく見る割合＝1−最初に見つけた数÷見つけられる数。
この場面は場面の乱数を使わない（通る人を作り直す確かめだけ make_walkers(seed=243001〜243005)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, detect, seen_points, first_index_by_walker, field_check,
                    FIELD_EXPECTED, GUARDS, DEFAULT_GUARDS, CONT_N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2430
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画136の共通の場（乱数 seed 2421）"
BIG = np.iinfo(np.int64).max


def run_lengths(flag, pts):
    """点ごとの、その点で終わる続けて見える所にいた点の数（common.longest_run_by_walker と同じ数え方）"""
    f = flag.astype(np.int64)
    cs = np.cumsum(f)
    reset = np.where(f == 0, cs, 0)
    reset[pts["start"]] = np.maximum(reset[pts["start"]], cs[pts["start"]] - f[pts["start"]])
    return cs - np.maximum.accumulate(reset)


def count(pts, names, rule="instant", **kw):
    """見張りごとの、見つけられる数（その見張りだけ）と、最初に見つけた数"""
    gs = [guard(n, **kw) for n in names]
    if rule == "instant":
        d = detect(pts, gs)
        by, first = d["by"], d["first"]
    else:   # 続けて1秒：同じ見張りの見える所に続けて10点そろった点を「見つけた点」とする
        by, first = [], []
        for g in gs:
            run = run_lengths(seen_points(pts, g), pts)
            hit = run >= CONT_N
            first.append(first_index_by_walker(hit, pts))
            by.append(first[-1] >= 0)
        by, first = np.array(by), np.array(first)
    found = by.any(axis=0)
    fi = np.where(first < 0, BIG, first)
    cred = np.where(found, fi.argmin(axis=0), -1)       # 同じ点なら argmin で番号の小さい見張り
    would = by.sum(axis=1)
    credited = np.array([(cred == i).sum() for i in range(len(names))])
    ties = int(((fi == fi.min(axis=0)).sum(axis=0) >= 2)[found].sum())
    return {"guards": list(names), "x": [GUARDS[n][0] for n in names],
            "would": would.tolist(), "credited": credited.tolist(),
            "under_pct": (1 - credited / would).tolist(),
            "found": int(found.sum()), "sum_would": int(would.sum()), "sum_would_minus_found": int(would.sum() - found.sum()),
            "under_pct_total": float(1 - found.sum() / would.sum()),
            "n_by_count": np.bincount(by.sum(axis=0), minlength=len(names) + 1).tolist(),
            "ties_same_point": ties}, by, fi, cred


def main():
    T0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got,
                           "all_equal": all(got[k] == FIELD_EXPECTED[k] for k in FIELD_EXPECTED) and set(got) == set(FIELD_EXPECTED)}}
    print("field", round(time.time() - T0, 1))

    wk = make_walkers()
    pts = walker_points(wk)
    m, by, fi, cred = count(pts, DEFAULT_GUARDS)
    # 見つけられる人が、最初に見つけた数ではどの見張りに付いたか（行＝見つけられる見張り、列＝最初に見つけた見張り）
    cross = [[int((by[i] & (cred == j)).sum()) for j in range(3)] for i in range(3)]
    m["cross_would_by_credited"] = cross
    # 最初に見つけた点の、入口からの x（道の上の位置）
    first_pt = pts["start"] + np.where(cred >= 0, fi.min(axis=0), 0)
    fx = pts["x"][first_pt]
    bins = np.arange(0, 42, 2.0)
    hist = {n: np.histogram(fx[cred == i], bins=bins)[0].tolist() for i, n in enumerate(DEFAULT_GUARDS)}
    m["first_x_mean_by_credited"] = [float(fx[cred == i].mean()) for i in range(3)]
    # 見つけられる人のうち、自分より先に別の見張りに見つかった人が、どこで見つかったか（G3 について）
    fe = pts["el"][first_pt]
    m["first_el_mean_by_credited"] = [float(fe[cred == i].mean()) for i in range(3)]
    out["main"] = m
    print("main", round(time.time() - T0, 1))

    rob = []
    def add(name, names, pts_=pts, **kw):
        mm = count(pts_, names, **kw)[0]
        for i, n in enumerate(names):
            rob.append({"variant": name, "guard": n, "x": GUARDS[n][0], "would": mm["would"][i], "credited": mm["credited"][i],
                        "under_pct": mm["under_pct"][i]})
        print(name, round(time.time() - T0, 1))
        return mm
    add("既定の3人（主な数え方）", DEFAULT_GUARDS)
    six = sorted(GUARDS, key=lambda n: int(n[1:]))
    out["six"] = add("6人", six)
    out["cont"] = add("続けて1秒の決まり", DEFAULT_GUARDS, rule="cont")
    out["range10"] = add("距離10", DEFAULT_GUARDS, rng_=10.0)
    del pts
    reb = []
    for k in range(1, 6):
        wk2 = make_walkers(seed=NO * 100 + k)
        p2 = walker_points(wk2)
        reb.append(add(f"通る人を作り直す（seed {NO * 100 + k}）", DEFAULT_GUARDS, pts_=p2))
        del p2, wk2
    out["rebuild_under_pct_range"] = [[min(x["under_pct"][i] for x in reb), max(x["under_pct"][i] for x in reb)] for i in range(3)]
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "first_x_hist.csv", "w", encoding="utf-8") as f:
        f.write("x_from,x_to," + ",".join(f"credited_{n}" for n in DEFAULT_GUARDS) + "\n")
        for b in range(len(bins) - 1):
            f.write(f"{bins[b]:.0f},{bins[b + 1]:.0f}," + ",".join(str(hist[n][b]) for n in DEFAULT_GUARDS) + "\n")

    # ---- 図1：見つけられる数と最初に見つけた数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    xs = np.arange(3); w = 0.36
    ax.bar(xs - w / 2, m["would"], w, color=LIGHT, label="見つけられる数（その見張りだけを置く）")
    ax.bar(xs + w / 2, m["credited"], w, color=BLUE, label="最初に見つけた数（3人を置く）")
    for i in range(3):
        ax.text(i - w / 2, m["would"][i] + 60, f"{m['would'][i]:,}", ha="center", fontsize=9)
        ax.text(i + w / 2, m["credited"][i] + 60, f"{m['credited'][i]:,}", ha="center", fontsize=9)
        ax.text(i + w / 2, m["credited"][i] / 2, (f"−{100 * m['under_pct'][i]:.2f}%" if m["under_pct"][i] > 0 else "0%"), ha="center", fontsize=9, color="white")
    ax.set_xticks(xs); ax.set_xticklabels([f"{n}（x＝{GUARDS[n][0]:.0f}）" for n in DEFAULT_GUARDS])
    ax.set_ylim(0, 4600); ax.set_ylabel("人数（10,000人のうち）")
    ax.set_xlabel("見張り（入口は x＝0、左ほど入口に近い）")
    ax.set_title("最初に見つけた見張りだけを数えると、入口から遠いほど少なく見る")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, f"a{NO}_would_vs_credited.png", SRC + "。既定の3人（90度・距離5、5秒ごとに90度）")

    # ---- 図2：置き方を変えたときの少なく見る割合 ----
    vs = ["既定の3人（主な数え方）", "続けて1秒の決まり", "距離10"]
    labs = ["既定の3人", "続けて1秒の決まり", "距離10"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [3, 3.4]})
    ax = axes[0]
    for i, n in enumerate(DEFAULT_GUARDS):
        v = [100 * next(x["under_pct"] for x in rob if x["variant"] == s and x["guard"] == n) for s in vs]
        ax.bar(np.arange(3) + (i - 1) * 0.26, v, 0.26, color=[GRAY, BLUE, ORANGE][i], label=n)
        for xx, vv in zip(np.arange(3) + (i - 1) * 0.26, v):
            ax.text(xx, vv + 0.8, f"{vv:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("少なく見る割合（%）")
    ax.set_title("3人の置き方を変える", fontsize=11); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax = axes[1]
    order = sorted(six, key=lambda n: GUARDS[n][0])
    v = [100 * out["six"]["under_pct"][six.index(n)] for n in order]
    ax.bar(range(6), v, 0.6, color=BLUE)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.8, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{n}\nx＝{GUARDS[n][0]:.0f}" for n in order], fontsize=8.5)
    ax.set_ylim(0, 100); ax.set_title("6人（入口に近い順に並べる）", fontsize=11)
    fig.suptitle("最初に見つけた数だけでは、見つけられる数を何%少なく見るか", y=1.02)
    save(fig, f"a{NO}_under_variants.png", SRC)

    # ---- 図3：最初に見つけた所 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ctr = (bins[:-1] + bins[1:]) / 2
    for i, n in enumerate(DEFAULT_GUARDS):
        ax.step(ctr, hist[n], where="mid", color=[GRAY, BLUE, ORANGE][i], lw=1.8, label=f"{n}が最初に見つけた人（x＝{GUARDS[n][0]:.0f}）")
    ax.set_xlim(0, 40); ax.set_ylim(0, None)
    ax.set_xlabel("最初に見つかった所の x（2マスごと。入口 x＝0 → 出口 x＝40）")
    ax.set_ylabel("人数")
    ax.set_title("通る人は左から来るので、入口に近い見張りが先に見つける")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_first_x.png", SRC + "。既定の3人")
    print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
