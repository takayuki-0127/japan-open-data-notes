"""2801 待ちを全件の平均で見るのと、相手ごとの平均をさらに平均するのとで、待ちは何倍違って見えるのか？（順番を守る処理）

企画167の共通の場（場の種2793）を16列で流し、全件の待ちの平均と、相手ごとの待ちの平均を相手1つを1つとして
平均した値を比べる。場面の乱数は使わない。確かめの場の作り直しは種 280101〜280105。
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

SRC = "出典：作成者が置いた架空のデータ（記事2801）"


def by_key(w, rank, n):
    """相手（多い順）ごとの件数と待ちの平均（件のない相手は nan）"""
    cnt = np.bincount(rank, minlength=n)
    s = np.bincount(rank, weights=w, minlength=n)
    return cnt, np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def two_means(F, lane):
    w = c.fifo_lanes(F["t"], F["S"], lane)["wait"]
    cnt, km = by_key(w, F["rank"], F["n_keys"])
    k = km[cnt > 0]
    return {"all_mean": R(w.mean()), "key_mean_mean": R(k.mean()), "ratio": R(w.mean() / k.mean()),
            "key_mean_median": R(np.median(k)), "n_keys_seen": int(len(k)),
            "top_key_lane_count_pct": R(100 * np.mean(lane == lane[np.argmax(F["rank"] == 0)]))}, w, cnt, km


def main():
    t0 = time.time()
    out = start()
    F = c.make_field()
    ln = c.lane_of(F["key"]); lk = c.lane_of(F["ids"]); hot = int(lk[0])
    m, w, cnt, km = two_means(F, ln)
    n = len(w); hk = lk == hot; hm = ln == hot
    m.update({
        "hot_lane": hot, "n_keys_hot_lane": int(hk.sum()),
        "count_share_hot_lane_pct": R(100 * hm.mean()), "key_share_hot_lane_pct": R(100 * hk.mean()),
        "msg_mean_hot_lane": R(w[hm].mean()), "msg_mean_other_lanes": R(w[~hm].mean()),
        "key_mean_hot_lane": R(km[hk].mean()), "key_mean_other_lanes": R(km[~hk].mean()),
        "msg_mean_top_key": R(km[0]), "all_mean_without_top_key": R(w[F["rank"] != 0].mean()),
        "key_mean_without_top_key": R(km[1:].mean()),
        "ratio_without_top_key": R(w[F["rank"] != 0].mean() / km[1:].mean()),
        "keys_mean_above_all_mean": int((km > w.mean()).sum()),
        "keys_above_all_mean_in_hot_lane": int(((km > w.mean()) & hk).sum()),
        "key_mean_min": R(km.min()), "key_mean_max": R(km.max()), "min_count_of_key": int(cnt.min())})
    out["main"] = m

    lanes = []
    for j in range(c.LANES):
        a = ln == j; b = lk == j
        lanes.append({"lane": j, "n_msgs": int(a.sum()), "msg_share_pct": R(100 * a.mean()), "n_keys": int(b.sum()),
                      "key_share_pct": R(100 * b.mean()), "msg_wait_mean_ms": R(w[a].mean()), "key_wait_mean_mean_ms": R(km[b].mean())})
    out["by_lane"] = lanes
    with open(c.DATA / "key_wait_mean.csv", "w", encoding="utf-8") as f:
        f.write("rank,lane,n_msgs,wait_mean_ms\n")
        for r in range(F["n_keys"]):
            f.write(f"{r + 1},{lk[r]},{cnt[r]},{R(km[r])}\n")

    rob = [{"variant": "16列（主な値）", **{k: m[k] for k in ("all_mean", "key_mean_mean", "ratio", "key_mean_median", "n_keys_seen", "top_key_lane_count_pct")}}]
    rob.append({"variant": "相手ごとに1列", **two_means(F, F["key"])[0]})
    for L in (8, 32):
        rob.append({"variant": f"{L}列", **two_means(F, c.lane_of(F["key"], L))[0]})
    del F
    G = c.make_field(n_keys=100_000)
    rob.append({"variant": "相手100,000", **two_means(G, c.lane_of(G["key"]))[0]})
    G = c.make_field(top=None, s=0.0)
    rob.append({"variant": "件数の偏りなし（どの相手も同じ割合）", **two_means(G, c.lane_of(G["key"]))[0]})
    for k in range(1, 6):
        G = c.make_field(seed=280100 + k)
        rob.append({"variant": f"場を作り直す（種{280100 + k}）", **two_means(G, c.lane_of(G["key"]))[0]})
    out["robust"] = rob
    dump(out, "a2801_main.json"); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_lane.csv", lanes)

    # 図1：2つの平均
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    v = [m["all_mean"], m["key_mean_mean"], m["key_mean_median"]]
    ax.bar(range(3), v, color=[c.ORANGE, c.BLUE, c.LIGHT], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.07, f"{x:.4f}ms", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["全件の平均\n（件1つを1つ）", "相手ごとの平均の平均\n（相手1つを1つ）", "相手ごとの平均の\n真ん中の相手"])
    ax.set_ylabel("待ち（ms）"); ax.set_ylim(0, max(v) * 1.18)
    ax.set_title("同じ待ちでも、件で平均するか相手で平均するかで2倍あまり違う")
    c.save(fig, "a2801_two_means.png", SRC, y=-0.03)

    # 図2：相手ごとの平均の分布
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.arange(0, np.ceil(km.max()) + 0.5, 0.5)
    ax.hist([km[~hk], km[hk]], bins=bins, stacked=True, color=[c.BLUE, c.ORANGE],
            label=[f"ほかの15列の相手（{int((~hk).sum())}）", f"いちばん混む列{hot}の相手（{int(hk.sum())}）"])
    ax.axvline(m["key_mean_mean"], color=c.INK, lw=1.2, ls="--", label=f"相手ごとの平均の平均 {m['key_mean_mean']}ms")
    ax.axvline(m["all_mean"], color=c.INK, lw=1.2, label=f"全件の平均 {m['all_mean']}ms")
    ax.set_xlabel("その相手の待ちの平均（ms）"); ax.set_ylabel("相手の数（1,000のうち）")
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("ほとんどの相手の待ちは、全件の平均より短い")
    c.save(fig, "a2801_key_mean_hist.png", SRC)

    # 図3：混む列の重み
    fig, ax = plt.subplots(figsize=(8, 3.4))
    a = [m["key_share_hot_lane_pct"], m["count_share_hot_lane_pct"]]
    ax.barh([0, 1], a, color=c.ORANGE, height=0.5, label=f"いちばん混む列{hot}（待ちの平均 約15ms）")
    ax.barh([0, 1], [100 - x for x in a], left=a, color=c.LIGHT, height=0.5, label="ほかの15列（待ちの平均 約1ms）")
    for i, x in enumerate(a):
        ax.text(x + 1, i, f"{x:.4f}%", va="center", fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["相手で数えた重み", "件で数えた重み"]); ax.set_xlim(0, 100)
    ax.set_xlabel("割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("混む列の重みが、件では相手で数えるときより大きい")
    c.save(fig, "a2801_weight.png", SRC, y=-0.16)
    print(json.dumps({k: out[k] for k in ("main", "robust", "by_lane")}, ensure_ascii=False, indent=0)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
