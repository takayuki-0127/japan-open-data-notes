"""1545 表が詰まったら2倍に広げると決めるとき、広げる線を詰め具合7割にするか9割にするかで、使う枠の量と探す回数の平均はどう引きかわるのか
架空のプログラムの中の表（はじめの枠1,000、空きを隣へ順に探す方式）。鍵の場所は鍵ごとに乱数で引いた場所と見なす（作成者の模型）。seed 1545
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1545
M0 = 1000                     # はじめの枠の数
LINES = [0.5, 0.6, 0.7, 0.8, 0.9]   # 広げる線（基本7割、問いは7割と9割）
NPTS = 1000                   # 鍵の数の点（等比に1,000点、各点で表を1回作る）
NLO, NHI = 1001, 64000
EDGE_M = 16000                # 広げる直前・直後を数える表の大きさ
EDGE_R = 1000
FIXED_N = [10000, 20000, 50000]
FIXED_R = 100
SRC = "出典：架空のプログラムの中の表（作成者が置いた鍵の場所の乱数、seed 1545）"


def slots_for(n, line):
    m = M0
    while n / m > line:
        m *= 2
    return m


def carry_stats(c):
    """場所ごとの鍵の数 c から：ずれの合計と埋まった枠（空きを隣へ順に探す方式。入れる順番によらない）"""
    m = len(c)
    d = np.concatenate([c, c]).astype(np.int64) - 1
    S = np.cumsum(d)
    carry = S - np.minimum(np.minimum.accumulate(S), 0)
    prev = carry[m - 1:2 * m - 1]
    return int(carry[m:].sum()), (prev + c) >= 1


def miss_mean(occ):
    m = len(occ)
    e = np.nonzero(~occ)[0]
    gaps = np.diff(np.concatenate([e, [e[0] + m]])) - 1     # 空きの枠の手前の埋まった固まり
    return float(((gaps + 1) * (gaps + 2) / 2).sum() / m)


def table_stats(rng, n, m):
    c = np.bincount(rng.integers(0, m, n), minlength=m)
    tot, occ = carry_stats(c)
    return 1 + tot / n, miss_mean(occ), (c * (c + 1) / 2).sum() / n, float(np.maximum(c, 1).mean())


def direct_check(rng, line, nmax, checkpoints):
    """確かめ：鍵を1つずつ入れ、線を超えたら2倍の表を作って全部の鍵を入れ直す。点ごとのずれの合計が、
    場所ごとの鍵の数から出した値と一致するか"""
    P = {}
    m = M0

    def pos(mm):
        if mm not in P:
            P[mm] = rng.integers(0, mm, nmax)
        return P[mm]

    occ = np.zeros(m, bool); tot = 0; moved = 0; diffs = 0
    cps = set(checkpoints)
    for k in range(nmax):
        p = int(pos(m)[k])
        while occ[p]:
            p = (p + 1) % m; tot += 1
        occ[p] = True
        n = k + 1
        if n / m > line:
            m *= 2
            occ = np.zeros(m, bool); tot = 0
            pp = pos(m)
            for j in range(n):
                q = int(pp[j])
                while occ[q]:
                    q = (q + 1) % m; tot += 1
                occ[q] = True
            moved += n
        if n in cps:
            c = np.bincount(pos(m)[:n], minlength=m)
            t2, _ = carry_stats(c)
            diffs = max(diffs, abs(t2 - tot))
    return diffs, moved


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    npts = np.unique(np.round(np.geomspace(NLO, NHI, NPTS)).astype(int))
    per_line = []
    curve = {}
    for line in LINES:
        rec = []
        for n in npts:
            m = slots_for(int(n), line)
            h, ms, ch, cm = table_stats(rng, int(n), m)
            rec.append((int(n), m, h, ms, ch, cm))
        a = np.array(rec, float)
        curve[line] = a
        per_line.append({
            "line": line,
            "points": len(rec),
            "slots_per_key_mean": round(float((a[:, 1] / a[:, 0]).mean()), 3),
            "empty_slot_share_pct": round(float((1 - a[:, 0] / a[:, 1]).mean() * 100), 2),
            "load_mean": round(float((a[:, 0] / a[:, 1]).mean()), 3),
            "load_min": round(float((a[:, 0] / a[:, 1]).min()), 3),
            "load_max": round(float((a[:, 0] / a[:, 1]).max()), 3),
            "hit_mean": round(float(a[:, 2].mean()), 3),
            "miss_mean": round(float(a[:, 3].mean()), 3),
            "hit_max_point": round(float(a[:, 2].max()), 3),
            "miss_max_point": round(float(a[:, 3].max()), 3),
            "samespot_hit_mean": round(float(a[:, 4].mean()), 3),
            "samespot_miss_mean": round(float(a[:, 5].mean()), 3),
            "slots_per_key_formula": round(1 / (line * np.log(2)), 3),
        })

    # 広げる直前（詰め具合＝線）と直後（線の半分）を、枠16,000の表で1,000回
    edge = []
    for line in LINES:
        for when, load in (("before", line), ("after", line / 2)):
            n = int(round(load * EDGE_M))
            hs, ms = [], []
            for _ in range(EDGE_R):
                h, mm, _, _ = table_stats(rng, n, EDGE_M)
                hs.append(h); ms.append(mm)
            edge.append({"line": line, "when": when, "load": round(n / EDGE_M, 4),
                         "hit_mean": round(float(np.mean(hs)), 3), "miss_mean": round(float(np.mean(ms)), 3),
                         "slots_per_key": round(EDGE_M / n, 3)})

    # 確かめ：入れ終わった鍵の数を1つに決めたとき（各100回）
    fixed = []
    for N in FIXED_N:
        for line in LINES:
            m = slots_for(N, line)
            hs, ms = [], []
            for _ in range(FIXED_R):
                h, mm, _, _ = table_stats(rng, N, m)
                hs.append(h); ms.append(mm)
            fixed.append({"keys": N, "line": line, "slots": m, "load": round(N / m, 4),
                          "slots_per_key": round(m / N, 3),
                          "hit_mean": round(float(np.mean(hs)), 3), "miss_mean": round(float(np.mean(ms)), 3)})

    # 確かめ：1つずつ入れて広げる手順をそのまま流した値との一致（線7割・9割、16,000個まで）
    chk = {}
    for line in (0.7, 0.9):
        cps = [int(x) for x in npts if x <= 16000]
        d, moved = direct_check(np.random.default_rng(SEED + int(line * 10)), line, 16000, cps)
        chk[str(line)] = {"checkpoints": len(cps), "max_abs_diff_total_shift": d}
    assert all(v["max_abs_diff_total_shift"] == 0 for v in chk.values())

    def L(line):
        return next(x for x in per_line if x["line"] == line)

    l7, l9 = L(0.7), L(0.9)
    e = {(x["line"], x["when"]): x for x in edge}
    comp = {
        "slots_per_key_9_over_7": round(l9["slots_per_key_mean"] / l7["slots_per_key_mean"], 3),
        "slots_saved_pct": round((1 - l9["slots_per_key_mean"] / l7["slots_per_key_mean"]) * 100, 2),
        "hit_9_over_7": round(l9["hit_mean"] / l7["hit_mean"], 3),
        "miss_9_over_7": round(l9["miss_mean"] / l7["miss_mean"], 3),
        "hit_before_9_over_7": round(e[(0.9, "before")]["hit_mean"] / e[(0.7, "before")]["hit_mean"], 3),
        "miss_before_9_over_7": round(e[(0.9, "before")]["miss_mean"] / e[(0.7, "before")]["miss_mean"], 3),
        "slots_formula_max_abs_diff": round(max(abs(x["slots_per_key_mean"] - x["slots_per_key_formula"]) for x in per_line), 3),
        "same_table_share_pct": round(float((curve[0.7][:, 1] == curve[0.9][:, 1]).mean() * 100), 2),
        "samespot_hit_9_over_7": round(l9["samespot_hit_mean"] / l7["samespot_hit_mean"], 3),
        "samespot_miss_9_over_7": round(l9["samespot_miss_mean"] / l7["samespot_miss_mean"], 3),
    }

    # 書き出し
    ks = list(per_line[0].keys())
    with open(RES / "by_line.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in per_line:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    with open(RES / "edge_before_after.csv", "w", encoding="utf-8") as f:
        f.write("line,when,load,hit_mean,miss_mean,slots_per_key\n")
        for x in edge:
            f.write(f"{x['line']},{x['when']},{x['load']},{x['hit_mean']},{x['miss_mean']},{x['slots_per_key']}\n")
    with open(RES / "fixed_keys.csv", "w", encoding="utf-8") as f:
        f.write("keys,line,slots,load,slots_per_key,hit_mean,miss_mean\n")
        for x in fixed:
            f.write(f"{x['keys']},{x['line']},{x['slots']},{x['load']},{x['slots_per_key']},{x['hit_mean']},{x['miss_mean']}\n")
    with open(DATA / "points_line7_line9.csv", "w", encoding="utf-8") as f:
        f.write("line,keys,slots,load,hit_mean,miss_mean\n")
        for line in (0.7, 0.9):
            for r in curve[line]:
                f.write(f"{line},{int(r[0])},{int(r[1])},{r[0] / r[1]:.4f},{r[2]:.4f},{r[3]:.4f}\n")
    main_json = {"start_slots": M0, "points": int(len(npts)), "keys_range": [NLO, NHI], "seed": SEED,
                 "by_line": per_line, "line9_vs_line7": comp, "edge_before_after": edge,
                 "fixed_keys_check": fixed, "direct_insert_check": chk}
    with open(RES / "a1545_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：引きかえ（使う枠と探す回数）
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xs = [x["slots_per_key_mean"] for x in per_line]
    ax.plot(xs, [x["hit_mean"] for x in per_line], "o-", color=BLUE, label="入っている鍵を探す回数")
    ax.plot(xs, [x["miss_mean"] for x in per_line], "s-", color=ORANGE, label="入っていない鍵（「ない」と分かるまで）")
    for x in per_line:
        ax.annotate(f"線{int(x['line'] * 10)}割", (x["slots_per_key_mean"], x["miss_mean"]), textcoords="offset points",
                    xytext=(4, 6), fontsize=9, color=INK)
    for x in (l7, l9):
        ax.annotate(f"{x['hit_mean']:.3f}回", (x["slots_per_key_mean"], x["hit_mean"]), textcoords="offset points", xytext=(-14, -15), fontsize=8.5, color=BLUE)
        ax.annotate(f"{x['miss_mean']:.3f}回", (x["slots_per_key_mean"], x["miss_mean"]), textcoords="offset points", xytext=(-52, -4), fontsize=8.5, color=ORANGE)
    ax.set_xlabel("鍵1個あたりに用意した枠の数（平均）")
    ax.set_ylabel("探す回数の平均（回）")
    ax.set_xlim(0, 3.3); ax.set_ylim(0, None)
    ax.set_title("広げる線ごとの、使う枠と探す回数（鍵1,001〜64,000個の1,000点の平均）", fontsize=11.5)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, "a1545_tradeoff.png", SRC)

    # 図2：鍵の数ごとの詰め具合と探す回数（のこぎりの形）
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    for line, col in ((0.7, BLUE), (0.9, ORANGE)):
        a = curve[line]
        axs[0].plot(a[:, 0], a[:, 0] / a[:, 1], color=col, lw=1.2, label=f"線{int(line * 10)}割")
        axs[1].plot(a[:, 0], a[:, 2], color=col, lw=0.8, label=f"線{int(line * 10)}割")
    axs[0].set_ylabel("詰め具合"); axs[0].set_ylim(0, 1)
    axs[1].set_ylabel("入っている鍵を\n探す回数の平均（回）"); axs[1].set_ylim(0, None)
    axs[1].set_xscale("log"); axs[1].set_xlabel("入れた鍵の数（個、対数の目盛り）")
    axs[1].set_xticks([1000, 2000, 5000, 10000, 20000, 50000]); axs[1].set_xticklabels(["1,000", "2,000", "5,000", "1万", "2万", "5万"])
    axs[0].legend(frameon=False, ncol=2, loc="lower right", fontsize=9)
    axs[0].set_title("鍵を入れていく途中の詰め具合と探す回数（各点で表を1回作った値）")
    save(fig, "a1545_sawtooth.png", SRC)

    # 図3：線9割÷線7割
    lab = ["鍵1個あたりの\n枠の数", "入っている鍵を\n探す回数", "入っていない鍵を\n探す回数", "広げる直前の\n入っている鍵", "広げる直前の\n入っていない鍵"]
    val = [comp["slots_per_key_9_over_7"], comp["hit_9_over_7"], comp["miss_9_over_7"], comp["hit_before_9_over_7"], comp["miss_before_9_over_7"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(range(5), val, color=[GREEN, BLUE, ORANGE, LIGHT, ORANGE])
    for i, v in enumerate(val):
        ax.text(i, max(v, 1) + 0.08, f"{v:.3f}倍", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.text(4.45, 1.05, "1倍", fontsize=8.5, color=INK, ha="right", va="bottom")
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=8.8)
    ax.set_ylim(0, max(val) * 1.15)
    ax.set_ylabel("線9割の値÷線7割の値（倍）")
    ax.set_title("広げる線を7割から9割にしたときの倍率（平均は1,000点の平均）")
    save(fig, "a1545_ratio_bars.png", SRC)

    print(json.dumps(per_line, ensure_ascii=False)); print(comp); print(edge); print(fixed); print(chk)
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
