"""2834 答えが1通りしかない組は作れる組のうち何%で、その組のうち割り算が要る組は何%なのか？（数を作るパズル）

1〜9 の495組のうち10を作れる447組で、まとめる数え方の答えの式が1つだけの組と、割り算を使わないと作れない組を数える。
全部数え上げで、乱数は共通の場の確かめ（field_check）のほかには使わない。
"""
import json
import re
import time
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import (groups, makes, answers, text, has_div, field_check, FIELD_EXPECTED, _forms,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2834）。1〜9の4つの数の495組を全部数え上げた"
TS = (6, 10, 12, 20, 24)
WAYS = [("order", "まとめる（主）"), ("one", "1の掛け割りも同じとみる"), ("swap", "左右の入れかえだけまとめる")]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def name(g):
    return "・".join(map(str, g))


def no_leading_minus(s):
    """−4−7×(4−6) のように引く印で始まる文字を、7×(6−4)−4 の形に書き直す（まとめる数え方では同じ式）"""
    return re.sub(r"^−(\d)−(\d)×\((\d)−(\d)\)$", r"\2×(\4−\3)−\1", s)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = groups()
    ALL = range(1, 31)

    # 組ごとに、どの値が何通りの式でできるか（数え方ごと）。割り算なしで作れるか
    cnt = {k: [Counter(_forms(g, k).values()) for g in G] for k, _ in WAYS}

    def tally(t, way):
        """目標 t：作れる組・答えが1通りの組・そのうち割り算が要る組・2通り以上で割り算が要る組"""
        good = [(c[(t, 1)], not makes(g, t, ops="+-*")) for g, c in zip(G, cnt[way]) if c[(t, 1)]]
        one = [d for n, d in good if n == 1]; two = [d for n, d in good if n > 1]
        return {"target": t, "way": way, "groups_makes": len(good), "one": len(one), "one_pct": 100 * len(one) / len(good),
                "one_need_div": sum(one), "one_need_div_pct": 100 * sum(one) / len(one),
                "more": len(two), "more_need_div": sum(two), "more_need_div_pct": 100 * sum(two) / len(two),
                "need_div": sum(one) + sum(two), "need_div_pct": 100 * (sum(one) + sum(two)) / len(good)}

    out["main"] = tally(10, "order")
    out["by_way"] = [tally(10, k) for k, _ in WAYS]
    out["by_target"] = [tally(t, "order") for t in TS]
    all30 = [tally(t, "order") for t in ALL]
    key = lambda k: {"min": (lambda r: [r["target"], r[k]])(min(all30, key=lambda r: r[k])), "max": (lambda r: [r["target"], r[k]])(max(all30, key=lambda r: r[k])),
                     "rank_of_10": 1 + sum(r[k] > all30[9][k] for r in all30)}
    out["targets_1_30"] = {k: key(k) for k in ("one_pct", "one_need_div_pct", "more_need_div_pct")}
    out["targets_1_30"]["one_need_div_over_half"] = [r["target"] for r in all30 if r["one_need_div_pct"] > 50]
    out["targets_1_30"]["one_higher_than_more"] = sum(r["one_need_div_pct"] > r["more_need_div_pct"] for r in all30)
    out["targets_1_30"]["one_not_higher_than_more"] = [r["target"] for r in all30 if r["one_need_div_pct"] <= r["more_need_div_pct"]]

    # ---- 答えの数ごと ----
    n10 = {k: np.array([c[(10, 1)] for c in cnt[k]]) for k, _ in WAYS}
    nd = np.array([makes(g) and not makes(g, ops="+-*") for g in G])
    nf = np.array([makes(g) and not makes(g, frac=False) for g in G])
    a = n10["order"]
    out["hist"] = {str(k): int((a == k).sum()) for k in range(1, int(a.max()) + 1)}
    bands = []
    for lo, hi, l in ((1, 1, "1通り"), (2, 2, "2通り"), (3, 3, "3通り"), (4, 5, "4〜5通り"), (6, 10, "6〜10通り"), (11, 99, "11通り以上")):
        m = (a >= lo) & (a <= hi)
        bands.append({"band": l, "groups": int(m.sum()), "need_div": int((m & nd).sum()), "need_div_pct": 100 * int((m & nd).sum()) / int(m.sum())})
    out["bands"] = bands

    # ---- 1通りの組の中身 ----
    u = [g for g, n in zip(G, a) if n == 1]
    ftext = {g: answers(g)[0] for g in u}
    need = {g for g, d in zip(G, nd) if d}
    out["one_groups"] = {"n": len(u), "need_frac": [{"group": name(g), "text": text(ftext[g])} for g, f in zip(G, nf) if f and g in ftext],
                         "need_frac_all_groups": int(nf.sum()),
                         "div_in_text_equals_need_div": all(has_div(ftext[g]) == (g in need) for g in u),
                         "same_groups_in_one_way": u == [g for g, n in zip(G, n10["one"]) if n == 1],
                         "with_1": sum(1 in g for g in u), "distinct_numbers": sum(len(set(g)) == 4 for g in u),
                         "groups_with_1_in_447": sum(1 in g for g, n in zip(G, a) if n), "swap_one_is_subset": set(g for g, n in zip(G, n10["swap"]) if n == 1) <= set(u),
                         "sample_need_div": [f"{name(g)}＝{text(ftext[g])}" for g in u if g in need][:8],
                         "sample_no_div": [f"{name(g)}＝{text(ftext[g])}" for g in u if g not in need][:8]}
    print("main", round(time.time() - t0, 1))

    # ---- 書き出し ----
    (RES / "a2834_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "by_target_1_30.csv", [{k: v for k, v in r.items() if k != "way"} for r in all30])
    wcsv(RES / "by_answer_count.csv", bands)
    wcsv(DATA / "one_answer_groups.csv", [{"group": "-".join(map(str, g)), "answer": no_leading_minus(text(ftext[g])), "need_division": int(g in need)} for g in u])

    # ---- 図1：答えの数ごとの、割り算が要る組の割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(len(bands)); y = [b["need_div_pct"] for b in bands]
    ax.bar(x, y, color=[ORANGE] + [BLUE] * (len(bands) - 1), width=0.62)
    for xi, b in zip(x, bands):
        ax.text(xi, b["need_div_pct"] + 1.2, f"{b['need_div_pct']:.4f}%\n（{b['groups']}組中{b['need_div']}組）", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([b["band"] for b in bands]); ax.set_ylim(0, 75)
    ax.set_xlabel("答えの式の数（まとめる数え方）"); ax.set_ylabel("割り算が要る組の割合（%）")
    ax.set_title("目標10では、答えが1通りの組で割り算が要る割合がいちばん高い")
    save(fig, "a2834_need_div_by_count.png", SRC + "。目標10を作れる447組")

    # ---- 図2：目標5つの2つの割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(len(TS)); R = out["by_target"]
    for dx, k, c, l in ((-0.2, "one_pct", LIGHT, "答えが1通りの組（作れる組のうち）"), (0.2, "one_need_div_pct", ORANGE, "割り算が要る組（1通りの組のうち）")):
        ax.bar(x + dx, [r[k] for r in R], width=0.38, color=c, label=l)
        for xi, r in zip(x + dx, R):
            ax.text(xi, r[k] + 1, f"{r[k]:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"目標{r['target']}\n（{r['groups_makes']}組・{r['one']}組）" for r in R])
    ax.set_ylim(0, 78); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("目標の数を変えると、2つの割合は大きく変わる")
    save(fig, "a2834_by_target5.png", SRC + "。かっこの中は作れる組の数・答えが1通りの組の数")

    # ---- 図3：目標1〜30 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    t = list(ALL)
    ax.plot(t, [r["one_need_div_pct"] for r in all30], "o-", color=ORANGE, ms=4.5, label="1通りの組のうち、割り算が要る組")
    ax.plot(t, [r["more_need_div_pct"] for r in all30], "s-", color=BLUE, ms=4, label="2通り以上の組のうち、割り算が要る組")
    ax.axvline(10, color=GRAY, lw=1, ls=":")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlim(0, 31); ax.set_ylim(0, 106)
    ax.set_xlabel("目標の数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("目標1〜30で見た、割り算が要る組の割合")
    save(fig, "a2834_by_target_1_30.png", SRC + "。点線は目標10")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
