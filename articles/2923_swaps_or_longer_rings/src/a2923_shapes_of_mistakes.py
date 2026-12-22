"""2923 出る回数の順に当てはめて間違えた文字は、2文字どうしの入れかわりが何%で、3文字以上が輪になって入れかわるのは何%なのか？

間違えた文字（文に出た種類で数える）を、本当の文字→当てた文字→その文字に当てた文字…とたどって3つに分ける。
2文字どうし＝2つで元に戻る。輪＝3つ以上で元に戻る。列＝文に1回も出ていない文字へ行き着く。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

t0 = time.time()


def R(x, nd=4):
    return round_half_up(x, nd)


def P(t, nd=4):
    """［値・下の端・上の端］を％にして丸める"""
    return [R(100 * z, nd) for z in t]


def S(x, nd=1):
    """図に書く値（四捨五入、桁をそろえる）"""
    return f"{R(x, nd):.{nd}f}"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def finish(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    print("秒", round(time.time() - t0, 1))


def start():
    f = make_field(); got = rounded(field_check(f)); ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return f, {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}


NO = 2923
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
SOFT = "#f6bfa3"          # 解き方①の色を薄くしたもの（輪）
NAMES = ("2文字どうしの入れかわり", "3文字以上の輪", "文に出ない文字へ行き着く列")


def shapes(a):
    """［問題×文字］の形：0＝文に出ない、1＝正しい、2＝2文字どうし、3以上＝輪の文字の数、−1＝文に出ない文字へ行き着く"""
    g, seen = a["guess"], a["count"] > 0; n, k = g.shape; out = np.zeros((n, k), int)
    cur = np.tile(np.arange(k), (n, 1)); alive = seen.copy()
    for step in range(1, k + 1):
        cur = np.take_along_axis(g, cur, 1); back = alive & (cur == np.arange(k)); out[back] = step; alive &= ~back
        gone = alive & ~np.take_along_axis(seen, cur, 1); out[gone] = -1; alive &= ~gone
    assert not alive.any(); return out


def split(c, w=None):
    """3つの形の割合（％、問題を束にした引き直しの幅）。w＝重み（文の中の文字の数）"""
    w = np.ones(c.shape, int) if w is None else w; bad = (w * ((c == -1) | (c >= 2))).sum(1)
    return {nm: P(ratio_band((w * m).sum(1), bad)) for nm, m in (("two_%", c == 2), ("ring_%", c >= 3), ("to_unseen_%", c == -1))}


def naive(g, seen):
    """1文字ずつたどる素朴な作り（照らし合わせ用）"""
    out = []
    for s in range(len(g)):
        if not seen[s]:
            out.append(0); continue
        t, k = g[s], 1
        while t != s and seen[t]:
            t, k = g[t], k + 1
        out.append(k if t == s else -1)
    return out


def main():
    f, out = start(); r = f["rate"]; X = FOLD[make_texts(f["Q"], 5000, 2000, NO)]; rank = np.argsort(np.argsort(-r, kind="stable")); rows, dist = [], []
    for n in (300, 1000, 2000):
        a = run_rank(X[:, :n], r, NO); c = shapes(a); bad = (c == -1) | (c >= 2); s, t = split(c), split(c, a["count"]); gap = np.abs(rank[a["guess"]] - rank[None])[bad]
        row = {"length": n, "wrong_kinds_mean": R(bad.sum(1).mean()), "right_kinds_mean": R((c == 1).sum(1).mean()), "unseen_kinds_mean": R((c == 0).sum(1).mean())}
        for k, v in s.items():
            row |= {k: v[0], k[:-1] + "low": v[1], k[:-1] + "high": v[2]}
        z = P(ratio_band((c == 2).sum(1), (c >= 2).sum(1))); L = c.max(1)
        row |= {"two_of_closed_%": z[0], "two_of_closed_low": z[1], "two_of_closed_high": z[2]}
        row |= {k.replace("_%", "_by_letters_%"): v[0] for k, v in t.items()}
        row |= {"next_rank_%": R(100 * (gap == 1).mean()), "within_3_ranks_%": R(100 * (gap <= 3).mean()), "rank_gap_median": int(q_inv(gap, .5)), "longest_ring_median": int(q_inv(L, .5)), "longest_ring_q90": int(q_inv(L, .9)),
                "problems_with_two_%": R(100 * (c == 2).any(1).mean()), "problems_only_two_%": R(100 * (bad.any(1) & ~((c == -1) | (c >= 3)).any(1)).mean())}
        rows.append(row)
        for lo, hi in ((2, 2), (3, 5), (6, 10), (11, 20), (21, 46)):
            dist.append({"length": n, "ring_from": lo, "ring_to": hi, "share_of_wrong_%": R(100 * ((c >= lo) & (c <= hi)).sum() / bad.sum())})
        dist.append({"length": n, "ring_from": -1, "ring_to": -1, "share_of_wrong_%": R(100 * (c == -1).sum() / bad.sum())})
        if n == 300:
            for q in range(200):
                assert naive(a["guess"][q].tolist(), (a["count"][q] > 0).tolist()) == c[q].tolist()
            out["naive_check_problems"] = 200
            # 図に使う問題：3つの形が全部あり、3〜4文字の輪と、3〜4文字の列がある2つ目の問題
            hit = 0
            for q in range(len(c)):
                g, seen = a["guess"][q], a["count"][q] > 0; ring = [i for i in range(46) if 3 <= c[q, i] <= 4]; two = [i for i in range(46) if c[q, i] == 2]
                heads = [i for i in range(46) if c[q, i] == -1 and not seen[np.flatnonzero(g == i)[0]]]; line = []
                for i in heads:
                    w = [i]
                    while seen[w[-1]]:
                        w.append(int(g[w[-1]]))
                    if len(w) in (3, 4):
                        line = w; break
                hit += bool(ring and two and line)
                if hit == 2:
                    w = [ring[0]]
                    while g[w[-1]] != w[0]:
                        w.append(int(g[w[-1]]))
                    ex = {"problem": q + 1, "two": KANA46[two[0]] + KANA46[g[two[0]]], "ring": "".join(KANA46[i] for i in w), "to_unseen": "".join(KANA46[i] for i in line)}; break
            out["example"] = ex
    write_csv(RES / "by_length.csv", rows); write_csv(DATA / "ring_sizes.csv", dist); out["by_length"] = rows; out["ring_sizes"] = dist
    print("①", round(time.time() - t0, 1), flush=True)
    # でたらめな当てはめ（全種類が文に出ているとして）
    G = np.argsort(np.random.default_rng([NO, 20]).random((5000, 46)), 1); c = shapes({"guess": G, "count": np.ones((5000, 46), int)})
    out["random_match"] = {"two_of_closed_%": P(ratio_band((c == 2).sum(1), (c >= 2).sum(1))), "formula_%": R(100 / 45)}
    # 解き方②（揺さぶり30回）、同じ500問の①
    a = run_pair(X[:500], r, f["L"], NO); c = shapes(a); bad = (c == -1) | (c >= 2); e = bad.any(1) & (a["token"] >= .9); b = shapes(run_rank(X[:500], r, NO)); m = bad[e].sum()
    out["pair_check"] = {"problems": 500, "length": 2000, "kicks": KICKS, "restored_%": P(mean_band(a["token"])), "wrong_kinds_mean": R(bad.sum(1).mean()), "all": split(c), "rank_same_problems": split(b),
                         "near_solved": {"problems": int(e.sum()), "wrong_kinds": int(m), "two_%": R(100 * (c[e] == 2).sum() / m), "ring_%": R(100 * (c[e] >= 3).sum() / m), "to_unseen_%": R(100 * (c[e] == -1).sum() / m), "two_band_%": P(ratio_band((c[e] == 2).sum(1), bad[e].sum(1)))[1:]}}
    finish(out)

    # 図1：3つの形の割合
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    for i, z in enumerate(rows):
        x = 0
        for k, col, nm in zip(("two_%", "ring_%", "to_unseen_%"), (ORANGE, SOFT, "#d5d4ce"), NAMES):
            ax.barh(i, z[k], .56, left=x, color=col, label=nm if i == 0 else None, edgecolor="white")
            if z[k] > 4:
                ax.text(x + z[k] / 2, i, S(z[k]) + "%", ha="center", va="center", fontsize=10.5)
            else:
                ax.text(100.8, i, S(z[k]) + "%", ha="left", va="center", fontsize=10.5)
            x += z[k]
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{z['length']:,}文字" for z in rows]); ax.set_ylim(2.5, -.5); ax.set_xlim(0, 106); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("間違えた文字の種類に占める割合（％）"); ax.set_ylabel("文の長さ")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.48, -.18), fontsize=10); ax.set_title("300文字では、間違いの約半分が「文に出ない文字」へ行き着く")
    save(fig, f"a{NO}_three_shapes.png", SRC + "。解き方①（出る回数の順）、5,000問", y=-.14)

    # 図2：1つの問題で見た3つの形
    fig, ax = plt.subplots(figsize=(10.4, 3.7)); ax.set_axis_off(); ax.set_xlim(0, 13.6); ax.set_ylim(-.35, 4.3); ax.set_aspect("equal")
    def node(x, y, ch, seen=True, col=ORANGE):
        ax.add_patch(plt.Circle((x, y), .38, fc="white" if not seen else col, ec=GRAY if not seen else col, ls="--" if not seen else "-", lw=1.6)); ax.text(x, y - .02, ch, ha="center", va="center", fontsize=15, color=INK)
    def arrow(p, q, rad=0.):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=20, shrinkB=20, connectionstyle=f"arc3,rad={rad}"))
    p = [(.9, 2.1), (2.9, 2.1)]
    arrow(p[0], p[1], -.35); arrow(p[1], p[0], -.35)
    for q, ch in zip(p, ex["two"]):
        node(*q, ch)
    k = len(ex["ring"]); th = np.pi / 2 - 2 * np.pi * np.arange(k) / k; p = [(5.7 + 1.15 * np.cos(z), 1.95 + 1.15 * np.sin(z)) for z in th]
    for j, ch in enumerate(ex["ring"]):
        arrow(p[j], p[(j + 1) % k]); node(*p[j], ch, col=SOFT)
    k = len(ex["to_unseen"]); xs = 8.4 + 1.5 * np.arange(k)
    for j, ch in enumerate(ex["to_unseen"]):
        if j + 1 < k:
            arrow((xs[j], 2.1), (xs[j + 1], 2.1))
        node(xs[j], 2.1, ch, seen=j + 1 < k, col="#d5d4ce")
    ax.text(xs[-1], 1.45, "文に1回も\n出ていない", ha="center", va="top", fontsize=10)
    for x, nm in ((1.9, NAMES[0]), (5.7, NAMES[1]), (8.4 + .75 * (k - 1), NAMES[2])):
        ax.text(x, 3.75, nm, ha="center", fontsize=11)
    ax.text(5.7, -.25, "矢印：本当の文字 → 解き方①が当てた文字", ha="center", fontsize=10.5)
    ax.set_title("1つの問題の間違いを、当てた文字の先までたどった例")
    save(fig, f"a{NO}_example_chains.png", SRC + f"。300文字の{ex['problem']}問目の間違いの一部。解き方①は出る回数の順に当てはめる")

    # 図3：輪の大きさ
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); lab = ["2文字\nどうし", "3〜5文字\nの輪", "6〜10文字\nの輪", "11〜20文字\nの輪", "21文字以上\nの輪", "文に出ない\n文字へ"]
    for off, n, col in ((-.2, 300, ORANGE), (.2, 2000, GRAY)):
        v = [z["share_of_wrong_%"] for z in dist if z["length"] == n]; ax.bar(np.arange(6) + off, v, .38, color=col, label=f"{n:,}文字の文")
        for i, q in enumerate(v):
            ax.text(i + off, q + .8, S(q), ha="center", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(lab, fontsize=10); ax.set_ylim(0, 58); ax.set_ylabel("間違えた文字の種類に占める割合（％）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("長い文では「文に出ない文字へ行き着く」が減り、輪が増える")
    save(fig, f"a{NO}_ring_sizes.png", SRC + "。解き方①（出る回数の順）、5,000問")


if __name__ == "__main__":
    main()
