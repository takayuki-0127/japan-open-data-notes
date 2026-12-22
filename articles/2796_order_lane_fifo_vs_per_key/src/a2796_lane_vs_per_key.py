"""2796 列の中で相手を区別せず来た順に流すと、別の相手の件まで前の件を待つ分で、待ちは相手ごとに分けたときの何倍になるのか？（順番を守る処理）

共通の場の同じ件を、16列（印を16で割った余り、列の中は来た順）と、相手ごとに1列（同じ相手の前の件だけを待つ）で流し、
全件・いちばん多い相手・ほかの相手に分けて平均の待ちを比べる。16列で待った件の前で処理中だったのが別の相手の件かも数える。
この場面は場面の乱数を使わない（279601〜279605 は場を作り直す種）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, LANES, save, make_field, fifo_lanes, lane_of, q_inv, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2796。場の乱数の種 2793）"
NO = 2796
ES2 = c.S_MEAN ** 2 * float(np.exp(c.S_SIG ** 2))        # 1件の時間の2乗の平均（式）67.957


def rr(d, nd=4):
    return {k: (c.round_half_up(v, nd) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def wait_formula(lam, es2=ES2):
    """来方がでたらめなときの待ちの式：λ×(2乗の平均)÷(2×(1−使われている割合))。lam は1msあたりの件数"""
    lam = np.asarray(lam, float)
    return lam * es2 / (2 * (1 - lam * c.S_MEAN))


def f2(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁"""
    return f"{c.round_half_up(v, nd):.{nd}f}"


def in_service(t, lane, start, end):
    """来たとき、同じ列で処理中の件の番号（始めが来た時刻以前の最後の件で、まだ済んでいないもの）。なければ −1"""
    n = len(t); o = np.lexsort((np.arange(n), lane)); ks = lane[o]
    cut = np.flatnonzero(ks[1:] != ks[:-1]) + 1
    who = np.full(n, -1, dtype=np.int64)
    for g in np.split(o, cut):
        j = np.searchsorted(start[g], t[g], side="right") - 1
        ok = j >= 0; j2 = np.where(ok, j, 0)
        busy = ok & (end[g[j2]] > t[g]) & (g[j2] != g)
        who[g[busy]] = g[j2[busy]]
    return who


def compare(F, L, pk):
    ln = lane_of(F["key"], L); w = fifo_lanes(F["t"], F["S"], ln)["wait"]; h = F["rank"] == 0
    share = np.bincount(lane_of(F["ids"], L), weights=F["p"], minlength=L); lam = F["rate"] / 1000
    fl = float((share * wait_formula(lam * share)).sum()); fk = float((F["p"] * wait_formula(lam * F["p"])).sum())
    return {"lanes": L, "wait_lane": w.mean(), "wait_perkey": pk.mean(), "ratio": w.mean() / pk.mean(), "ratio_formula": fl / fk,
            "hot_lane": w[h].mean(), "hot_perkey": pk[h].mean(), "hot_ratio": w[h].mean() / pk[h].mean(),
            "light_lane": w[~h].mean(), "light_perkey": pk[~h].mean(), "light_ratio": w[~h].mean() / pk[~h].mean()}, w


def main():
    t0 = time.time()
    out = {"field_check": check()}
    F = make_field(); t, S, key, rank = F["t"], F["S"], F["key"], F["rank"]
    pk = fifo_lanes(t, S, key)["wait"]
    ln = lane_of(key); P = fifo_lanes(t, S, ln)
    d, w = compare(F, LANES, pk)
    share = np.bincount(lane_of(F["ids"]), weights=F["p"], minlength=LANES)
    d.update({"formula_lane": float((share * wait_formula(0.6 * share)).sum()), "formula_perkey": float((F["p"] * wait_formula(0.6 * F["p"])).sum())})
    out["main"] = rr({"messages": len(t), **d})
    who = in_service(t, ln, P["start"], P["end"]); b = who >= 0
    assert np.array_equal(b, w > 0)
    other = np.zeros(len(t), bool); other[b] = rank[who[b]] != rank[b]
    hot = rank == 0; lane_hot = ln == int(lane_of(F["ids"][0]))
    ex = w - pk
    groups = (("全件", np.ones(len(t), bool)), ("いちばん多い相手", hot), ("ほかの999の相手", ~hot), ("うち列14の56の相手", ~hot & lane_hot), ("うちほかの15列の943の相手", ~lane_hot))
    rows = [rr({"group": g, "messages": int(m.sum()), "messages_pct": 100 * m.mean(), "wait_lane": w[m].mean(), "wait_perkey": pk[m].mean(), "ratio": w[m].mean() / pk[m].mean(), "diff_ms": ex[m].mean(),
                "waited_lane_pct": 100 * np.mean(w[m] > 0), "waited_perkey_pct": 100 * np.mean(pk[m] > 0), "blocked_by_other_key_pct": 100 * other[m].sum() / b[m].sum(),
                "extra_total_pct": 100 * ex[m].sum() / ex.sum()}) for g, m in groups]
    out["by_group"] = rows; wcsv(RES / "by_group.csv", rows)
    out["shorter_in_lane_n"] = int((ex < -1e-6).sum())
    # 相手ごと
    n = F["n_keys"]; kc = np.bincount(rank, minlength=n); a = np.bincount(rank, weights=w, minlength=n) / kc; e = np.bincount(rank, weights=pk, minlength=n) / kc
    kl = lane_of(F["ids"])
    wcsv(DATA / "by_key.csv", [rr({"rank": i, "lane": int(kl[i]), "messages": int(kc[i]), "wait_lane": a[i], "wait_perkey": e[i]}) for i in range(n)])
    # 相手ごとの順番を守る16本の流し手
    G = c.sim_pool(t, S, LANES, key)
    out["pool16"] = rr({"wait_mean": G["wait"].mean(), "busy_max": G["busy_max"], "max_abs_diff_ms": float(np.abs(G["wait"] - pk).max())}, 6)
    del G, P
    rob = [rr(compare(F, L, pk)[0]) for L in (8, 16, 32, 64)]
    out["by_lanes"] = rob; wcsv(RES / "by_lanes.csv", rob)
    re = []
    for k in range(1, 6):
        H = make_field(seed=NO * 100 + k); re.append({"variant": f"作り直し{k}", **rr(compare(H, LANES, fifo_lanes(H["t"], H["S"], H["key"])["wait"])[0])})
    out["refield"] = re; wcsv(RES / "refield.csv", re)
    with open(RES / "a2796_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    fig, ax = plt.subplots(figsize=(9.2, 4.5)); x = np.arange(5)
    for k, (q, lab, col) in enumerate((("wait_lane", "16列（列の中は来た順）", ORANGE), ("wait_perkey", "相手ごとに1列", BLUE))):
        v = [r[q] for r in rows]; ax.bar(x + (k - 0.5) * 0.36, v, 0.36, color=col, label=lab)
        for i in x:
            ax.text(i + (k - 0.5) * 0.36, v[i] + 0.2, f2(v[i]), ha="center", fontsize=8.5)
    for i in x:
        ax.text(i, max(rows[i]["wait_lane"], rows[i]["wait_perkey"]) + 1.2, f"{f2(rows[i]['ratio'], 1)}倍", ha="center", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels(["全件", "いちばん\n多い相手", "ほかの\n999の相手", "うち列14の\n56の相手", "うちほかの15列の\n943の相手"], fontsize=9.5)
    ax.set_ylabel("平均の待ち（ms）"); ax.set_ylim(0, 21); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("倍率は、件の多い相手と軽い相手で大きく違う")
    save(fig, "a2796_by_group.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); m14 = kl == kl[0]
    ax.plot(kc, e, "o", ms=3.5, color=BLUE, alpha=0.6, label="相手ごとに1列"); ax.plot(kc[~m14], a[~m14], "o", ms=3.5, color=ORANGE, alpha=0.45, label="16列（列14のほか）"); ax.plot(kc[m14], a[m14], "D", ms=4, color=INK, alpha=0.75, label="16列（列14）")
    ax.set_xscale("log"); ax.set_ylim(0, None); ax.set_xlabel("その相手の1時間の件数（目盛りは10倍ごと）"); ax.set_ylabel("その相手の平均の待ち（ms）"); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("相手ごとに1列なら、軽い相手はほとんど待たない")
    save(fig, "a2796_by_key.png", SRC)
    # 図3
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(4)
    for q, lab, col in (("light_ratio", "いちばん多い相手を除いた件", ORANGE), ("ratio", "全件", INK), ("hot_ratio", "いちばん多い相手の件", BLUE)):
        v = [r[q] for r in rob]; ax.plot(x, v, "o-", color=col, label=lab)
        if q != "hot_ratio":
            for i in x:
                ax.text(i + 0.06, v[i] * 1.12, f2(v[i], 1), fontsize=8.5, color=col)
    ax.axhline(1, color=GRAY, lw=1, ls="--"); ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1倍", "2倍", "5倍", "10倍", "20倍", "50倍"]); ax.minorticks_off(); ax.set_ylim(0.8, 70)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['lanes']}列" for r in rob]); ax.set_ylabel("相手ごとに1列の何倍か\n（目盛りは等しい倍率ごと）", linespacing=1.5); ax.legend(frameon=False, fontsize=9); ax.set_title("列を増やすと倍率は下がるが、軽い相手では残る")
    save(fig, "a2796_by_lanes.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
