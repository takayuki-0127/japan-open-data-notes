"""2799 順番を守る単位を「客ごと」から「注文ごと」に細かくすると、いちばん混む列の件数は何割減り、待ちは何分の1になるのか？（順番を守る処理）

企画167の共通の場（場の種2793、16列）。客ごと＝相手の印÷16の余り、注文ごと＝注文の印（同じ相手の続いた5件で1つ）÷16の余り。
注文ごとの待ちが偏りのない式の値より長い理由は、1注文の件数を変える・単位を一部だけ1件ずつにする、の2通りで数えて確かめる。
確かめの場の作り直しは 279901〜279905。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lane_of, fifo_lanes, order_ids, inversions, field_check, FIELD_EXPECTED, round_half_up,
                    S_MEAN, S_SIG, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2799
SRC = "出典：作成者が置いた架空のデータ（記事2799）。場の乱数の種 2793"
ES2 = S_MEAN ** 2 * np.exp(S_SIG ** 2)


def R(x, nd=4):
    return round_half_up(x, nd)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def even_formula(rate, L):
    """件がどの列にもでたらめに同じ割合で入るときの待ち（来方がでたらめなときの待ちの式）"""
    lam = rate / 1000.0 / L
    return lam * ES2 / (2 * (1 - lam * S_MEAN))


def inversions_fast(end, key):
    """common.inversions と同じ数（同じ相手で、先に来た件より後に来た件が先に済んだ組）。相手ごとに、入れかわりうる
    いちばん遠い間（何件はなれているか）を先に求め、1件はなれ・2件はなれ…の組をまとめて数える"""
    o = np.argsort(key, kind="stable"); ks, es = key[o], end[o]
    tot = 0
    for e in np.split(es, np.flatnonzero(ks[1:] != ks[:-1]) + 1):
        pm = np.maximum.accumulate(e); cand = np.flatnonzero(pm > e)
        if len(cand):
            far = int((cand - np.searchsorted(pm, e[cand], side="right")).max())
            tot += sum(int(np.count_nonzero(e[:-k] > e[k:])) for k in range(1, far + 1))
    return tot


def prev_same(unit):
    """同じ単位の1つ前の件の番号（なければ−1）"""
    o = np.argsort(unit, kind="stable"); us = unit[o]
    p = np.full(len(unit), -1, dtype=np.int64)
    same = us[1:] == us[:-1]
    p[o[1:][same]] = o[:-1][same]
    return p


def measure(F, unit, L=16):
    ln = lane_of(unit, L)
    return ln, fifo_lanes(F["t"], F["S"], ln)["wait"]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); t, S, key, rank = F["t"], F["S"], F["key"], F["rank"]; n = len(t); top = rank == 0
    l0, w0 = measure(F, key); c0 = np.bincount(l0, minlength=16)
    oid = order_ids(key); l1, w1 = measure(F, oid); c1 = np.bincount(l1, minlength=16)
    end1 = t + w1 + S
    inv = inversions(t, end1, key); assert inv == inversions_fast(end1, key)
    fe = even_formula(600, 16)
    out["main"] = {
        "max_lane_customer": int(c0.max()), "max_lane_order": int(c1.max()), "mean_lane": R(n / 16),
        "max_lane_cut_pct": R(100 * (1 - c1.max() / c0.max())), "min_lane_order": int(c1.min()),
        "max_lane_share_customer_pct": R(100 * c0.max() / n), "max_lane_share_order_pct": R(100 * c1.max() / n),
        "wait_customer_ms": R(w0.mean()), "wait_order_ms": R(w1.mean()), "wait_ratio": R(w0.mean() / w1.mean()),
        "wait_cut_pct": R(100 * (1 - w1.mean() / w0.mean())), "wait_even_formula_ms": R(fe),
        "orders": int(len(np.unique(oid))),
        "top_customer_wait_customer_ms": R(w0[top].mean()), "top_customer_wait_order_ms": R(w1[top].mean()),
        "others_wait_customer_ms": R(w0[~top].mean()), "others_wait_order_ms": R(w1[~top].mean()),
        "out_lane14_wait_customer_ms": R(w0[l0 != 14].mean()), "out_lane14_items_pct": R(100 * np.mean(l0 != 14)),
        "inversions_same_customer": inv, "inversions_same_order": inversions_fast(end1, oid),
        "inversions_customer_unit": inversions_fast(t + w0 + S, key),
        "inversions_top_customer": inversions_fast(end1[top], key[top])}
    lanes = [{"lane": i, "items_customer": int(c0[i]), "items_order": int(c1[i]), "wait_customer_ms": R(w0[l0 == i].mean()),
              "wait_order_ms": R(w1[l1 == i].mean())} for i in range(16)]

    # ---- 理由を数える ①：同じ注文の1つ前の件がまだ済んでいない間に来た件 ----
    pv = prev_same(oid); hasp = pv >= 0
    late = np.zeros(n, bool); late[hasp] = end1[pv[hasp]] > t[hasp]
    out["why_prev"] = {"items_prev_same_order_unfinished": int(late.sum()), "pct": R(100 * late.mean()), "wait_ms": R(w1[late].mean()),
                       "wait_others_ms": R(w1[~late].mean()), "share_of_total_wait_pct": R(100 * w1[late].sum() / w1.sum()),
                       "of_top_customer_pct": R(100 * np.mean(rank[late] == 0))}
    # ---- 理由を数える ②：1注文の件数、いちばん多い相手だけ・ほかの相手だけを1件ずつ ----
    one = order_ids(key, size=1)
    sizes = []
    for nm, u in [("1件ずつ", one), ("2件ずつ", order_ids(key, size=2)), ("5件ずつ（主な置き方）", oid), ("10件ずつ", order_ids(key, size=10)),
                  ("客ごと", key), ("いちばん多い相手だけ1件ずつ・ほかは5件ずつ", np.where(top, one, oid)),
                  ("いちばん多い相手だけ5件ずつ・ほかは1件ずつ", np.where(top, oid, one))]:
        l, w = measure(F, u)
        sizes.append({"unit": nm, "max_lane": int(np.bincount(l).max()), "wait_ms": R(w.mean()), "wait_top_ms": R(w[top].mean()),
                      "wait_others_ms": R(w[~top].mean()), "minus_formula_ms": R(w.mean() - fe), "inversions": inversions_fast(t + w + S, key)})
        print(sizes[-1])
    out["units"] = sizes

    # ---- 確かめ：列の数・場を作り直す ----
    rob = []

    def row(nm, G, L):
        a, wa = measure(G, G["key"], L); b, wb = measure(G, order_ids(G["key"]), L)
        x, y = np.bincount(a).max(), np.bincount(b).max()
        rob.append({"variant": nm, "lanes": L, "max_lane_customer": int(x), "max_lane_order": int(y), "max_lane_cut_pct": R(100 * (1 - y / x)),
                    "wait_customer_ms": R(wa.mean()), "wait_order_ms": R(wb.mean()), "wait_ratio": R(wa.mean() / wb.mean()),
                    "wait_even_formula_ms": R(even_formula(600, L))})
    row("主な置き方", F, 16); row("8列", F, 8); row("32列", F, 32)
    del F, pv, late, one, end1
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k); row(f"場を作り直す {k}", G, 16); del G
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "units.csv", sizes); wcsv(RES / "robust.csv", rob); wcsv(DATA / "lanes.csv", lanes)

    # ---- 図1：列ごとの件数 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(16)
    ax.bar(x - 0.2, c0 / 1e4, 0.4, color=BLUE, label="客ごと"); ax.bar(x + 0.2, c1 / 1e4, 0.4, color=ORANGE, label="注文ごと")
    ax.axhline(n / 16 / 1e4, color=GRAY, lw=1, ls="--", label="16列の平均")
    i = int(c0.argmax()); ax.text(i - 0.2, c0[i] / 1e4 + 0.8, f"{c0[i] / 1e4:.1f}万件", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xlabel("列の番号（余り）"); ax.set_ylabel("1時間の件数（万件）"); ax.set_ylim(0, c0.max() / 1e4 * 1.12)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("注文ごとに分けると、列14 の件数の山が消える")
    save(fig, f"a{NO}_lanes.png", SRC)

    # ---- 図2：単位の細かさと待ち・入れかわり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); q = sizes[:5]
    lab = ["1件\nずつ", "2件\nずつ", "5件\nずつ", "10件\nずつ", "客\nごと"]; col = [LIGHT, LIGHT, ORANGE, LIGHT, BLUE]
    top_inv = max(s["inversions"] for s in q) / 1e4
    axes[0].bar(range(5), [s["wait_ms"] for s in q], color=col, width=0.62)
    axes[0].axhline(fe, color=INK, lw=1, ls="--", label=f"偏りがないときの式 {R(fe, 2):.2f}ms")
    axes[1].bar(range(5), [s["inversions"] / 1e4 for s in q], color=col, width=0.62)
    for i, s in enumerate(q):
        axes[0].text(i, s["wait_ms"] + 0.08, f"{R(s['wait_ms'], 2):.2f}", ha="center", fontsize=9)
        axes[1].text(i, s["inversions"] / 1e4 + top_inv * 0.015, f"{R(s['inversions'] / 1e4, 1):.1f}", ha="center", fontsize=9)
    axes[0].set_ylabel("全件の平均の待ち（ms）"); axes[0].set_ylim(0, 5.4); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[0].set_title("待ち")
    axes[1].set_ylabel("済む順の入れかわり（万組）"); axes[1].set_title("同じ客の中の入れかわり")
    for ax in axes:
        ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_xlabel("同じ列に流す単位")
    fig.tight_layout(); save(fig, f"a{NO}_units.png", SRC)

    # ---- 図3：どの相手の続いた件が待ちを延ばすか ----
    fig, ax = plt.subplots(figsize=(8.4, 3.9)); o = [sizes[2], sizes[6], sizes[5], sizes[0]]
    nm = ["どの相手も5件ずつ", "いちばん多い相手は5件ずつ\nほかの相手は1件ずつ", "いちばん多い相手は1件ずつ\nほかの相手は5件ずつ", "どの相手も1件ずつ"]
    y = np.arange(4)[::-1]; ax.barh(y, [s["wait_ms"] for s in o], color=[ORANGE, ORANGE, LIGHT, LIGHT], height=0.6)
    for yy, s in zip(y, o):
        ax.text(s["wait_ms"] + 0.03, yy, f"{R(s['wait_ms'], 2):.2f}ms", va="center", fontsize=9.5)
    ax.set_ylim(-0.5, 3.8); ax.plot([fe, fe], [-0.5, 3.42], color=INK, lw=1, ls="--"); ax.text(fe, 3.46, f"偏りがないときの式 {R(fe, 2):.2f}ms", ha="center", va="bottom", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(nm, fontsize=9.5); ax.set_xlim(0, 3); ax.set_xlabel("全件の平均の待ち（ms）")
    ax.set_title("式より長い分は、いちばん多い相手の続いた件から出る")
    save(fig, f"a{NO}_why.png", SRC)
    print("sec", round(time.time() - t0, 1)); print(json.dumps(out["main"], ensure_ascii=False)); print(out["why_prev"]); print(*rob, sep="\n"); print(*lanes, sep="\n")


if __name__ == "__main__":
    main()
