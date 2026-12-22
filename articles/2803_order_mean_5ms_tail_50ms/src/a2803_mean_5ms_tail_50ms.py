"""2803 1件の時間を平均5msと置いて列の数を決めると、右に長い分で、待ちが50msを超える件は見込みの何倍出るのか？（順番を守る処理）

企画167の共通の場（場の種2793）を16列で流した待ち（右に長い時間）と、同じ件・同じ列で1件の時間を全部5ms に
そろえて流した待ち（見込み）で、待ちが50msを超える件を数えて比べる。場面の乱数は使わない。
確かめの場の作り直しは種 280301〜280305。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2803）"
THS = (20.0, 50.0, 100.0)


def ratio(a, b, n=4):
    return R(a / b, n) if b else None


def wait_of(F, S, L=c.LANES):
    return c.fifo_lanes(F["t"], S, c.lane_of(F["key"], L))["wait"]


def episodes(w, lane, j):
    """列 j で、待ち0の件から次の待ち0の件までを1つのかたまりとし、50msを超える待ちが出たかたまりの数"""
    x = w[lane == j]
    return int(len(np.unique(np.cumsum(x == 0)[x > 50])))


def hot_share(F, L=c.LANES):
    """いちばん多い相手の列に入る件の割合（%）"""
    return R(100 * np.mean(c.lane_of(F["key"], L) == c.lane_of(F["ids"][0], L)))


def row(name, w, wc):
    r = {"variant": name}
    for th in THS:
        a, b = int((w > th).sum()), int((wc > th).sum())
        r.update({f"long_gt{int(th)}": a, f"even_gt{int(th)}": b, f"ratio_gt{int(th)}": ratio(a, b)})
    r.update({"long_mean_ms": R(w.mean()), "even_mean_ms": R(wc.mean()), "ratio_mean": R(w.mean() / wc.mean())})
    return r


def main():
    t0 = time.time()
    out = start()
    F = c.make_field(); S = F["S"]; n = len(S)
    ln = c.lane_of(F["key"]); hot = int(c.lane_of(F["ids"][0]))
    even = np.full(n, c.S_MEAN)
    w = wait_of(F, S); wc = wait_of(F, even)
    m = row("16列（主な値）", w, wc); rob = [dict(m, hot_lane_count_pct=hot_share(F))]
    del m["variant"]
    for th in THS:
        m[f"long_gt{int(th)}_pct"] = R(100 * np.mean(w > th)); m[f"even_gt{int(th)}_pct"] = R(100 * np.mean(wc > th))
    g, gc = w > 50, wc > 50
    m.update({"n": n, "hot_lane": hot, "long_gt50_hot_lane_pct": R(100 * np.mean(ln[g] == hot)),
              "even_gt50_hot_lane_pct": R(100 * np.mean(ln[gc] == hot)),
              "long_p99_ms": R(c.q_inv(w, 0.99)), "even_p99_ms": R(c.q_inv(wc, 0.99)),
              "long_max_ms": R(w.max()), "even_max_ms": R(wc.max()),
              "long_waited_pct": R(100 * np.mean(w > 0)), "even_waited_pct": R(100 * np.mean(wc > 0)),
              "S_gt50_n": int((S > 50).sum()), "S_gt50_pct": R(100 * np.mean(S > 50)), "S_mean_ms": R(S.mean()),
              "util_hot_long": R(S[ln == hot].sum() / (c.T_SEC * 1000)), "util_hot_even": R(even[ln == hot].sum() / (c.T_SEC * 1000))})
    m.update({"long_gt50_episodes_hot": episodes(w, ln, hot), "even_gt50_episodes_hot": episodes(wc, ln, hot)})
    out["main"] = m
    lanes = []
    for j in range(c.LANES):
        a = ln == j
        lanes.append({"lane": j, "n_msgs": int(a.sum()), "long_gt50": int((g & a).sum()), "even_gt50": int((gc & a).sum()),
                      "long_mean_ms": R(w[a].mean()), "even_mean_ms": R(wc[a].mean())})
    out["by_lane"] = lanes
    ths = np.arange(0, 205, 5)
    tail = [{"threshold_ms": int(x), "long_n": int((w > x).sum()), "even_n": int((wc > x).sum())} for x in ths]
    wcsv(c.DATA / "tail_counts.csv", tail)

    z = np.log(S / np.exp(c.S_MU)) / c.S_SIG
    for sig in (0.5, 1.5):
        rob.append(row(f"山の幅{sig}（平均は5msのまま）", wait_of(F, c.S_draw(z, sig=sig)), wc)); rob[-1]["hot_lane_count_pct"] = hot_share(F)
    del z
    for L in (8, 32):
        rob.append(row(f"{L}列", wait_of(F, S, L), wait_of(F, even, L))); rob[-1]["hot_lane_count_pct"] = hot_share(F, L)
    del F, S, even
    for k in range(1, 6):
        G = c.make_field(seed=280300 + k)
        rob.append(row(f"場を作り直す（種{280300 + k}）", wait_of(G, G["S"]), wait_of(G, np.full(len(G["S"]), c.S_MEAN))))
        rob[-1]["hot_lane_count_pct"] = hot_share(G)
        del G
    out["robust"] = rob
    dump(out, "a2803_main.json"); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_lane.csv", lanes)

    # 図1：境ごとの件数（たて軸は対数）
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, col, lab in (("long_n", c.ORANGE, "右に長い時間（共通の場）"), ("even_n", c.BLUE, "全部5msにそろえた（見込み）")):
        p = [(d["threshold_ms"], d[k]) for d in tail if d[k] > 0]
        ax.plot(*zip(*p), marker="o", ms=3.5, color=col, label=lab)
    ax.set_yscale("log"); ax.axvline(50, color=c.GRAY, lw=1, ls="--"); ax.set_xlim(0, 200); ax.set_ylim(0.7, 2e6)
    ax.annotate(f"{m['long_gt50']:,}件", (50, m["long_gt50"]), xytext=(55, m["long_gt50"] * 1.6), fontsize=10)
    ax.annotate(f"{m['even_gt50']:,}件", (50, m["even_gt50"]), xytext=(55, m["even_gt50"] * 1.2), fontsize=10)
    ax.set_xlabel("待ちの境（ms）"); ax.set_ylabel("待ちが境を超えた件（1時間、目盛りは10倍ごと）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("平均が同じ5msでも、境が長いほど件数の差が開く")
    c.save(fig, "a2803_tail.png", SRC)

    # 図2：平均の比と、境を超えた件の比
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    v = [m["ratio_mean"], m["ratio_gt20"], m["ratio_gt50"]]
    ax.bar(range(3), v, color=[c.LIGHT, c.LIGHT, c.ORANGE], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 2, f"{x:.4f}倍", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["平均の待ち", "20msを超える件", "50msを超える件"])
    ax.set_ylabel("5msにそろえた見込みの何倍か"); ax.set_ylim(0, max(v) * 1.15)
    ax.set_title("平均の待ちの倍率からは、長い待ちの倍率が見えない")
    c.save(fig, "a2803_ratios.png", SRC + "。100msを超える件は見込みが0件なので倍率を出していない")

    # 図3：列ごとの件数
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); x = np.arange(c.LANES)
    ax.bar(x, [d["long_gt50"] for d in lanes], color=[c.ORANGE if j == hot else c.LIGHT for j in x], width=0.65)
    for d in lanes:
        ax.text(d["lane"], d["long_gt50"] + 400, f"{d['long_gt50']:,}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xlabel("流す列"); ax.set_ylabel("待ちが50msを超えた件（右に長い時間）")
    ax.set_title(f"50msを超える待ちの9割近くは、いちばん混む列{hot}で起きる")
    c.save(fig, "a2803_by_lane.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "robust", "by_lane")}, ensure_ascii=False, indent=0)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
