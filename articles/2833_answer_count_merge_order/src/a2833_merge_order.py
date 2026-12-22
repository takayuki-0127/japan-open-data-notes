"""2833 答えの式を、順番だけ違う式をまとめずに数えるのとまとめて数えるのとで、1組あたりの答えの数の平均は何倍違うのか？（数を作るパズル）

1〜9 の495組のうち10を作れる447組で、答えの式を4つの数え方（まとめない・左右の入れかえだけ・まとめる・1の掛け割りも同じ）で数える。
全部数え上げで、乱数は共通の場の確かめ（field_check）のほかには使わない。
"""
import json
import time
from collections import Counter
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from common import (groups, makes, count_written, answers, text, values, field_check, q_inv, FIELD_EXPECTED, _forms, _count, n_orders,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2833）。1〜9の4つの数の495組を全部数え上げた"
WAYS = [("written", "まとめない"), ("swap", "左右の入れかえだけまとめる"), ("order", "まとめる（主）"), ("one", "1の掛け割りも同じとみる")]
TS = (6, 10, 12, 20, 24)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def name(g):
    return "・".join(map(str, g))


def check_text(g, form, target):
    """式を文字にし、計算し直して目標の数になり、4つの数を1回ずつ使っているか"""
    s = text(form)
    e = s.replace("＋", "+").replace("−", "-").replace("×", "*").replace("÷", "/")
    used = tuple(sorted(int(c) for c in e if c.isdigit()))
    v = eval("".join(f"Fraction({c})" if c.isdigit() else c for c in e), {"Fraction": Fraction})
    return used == g and v == target


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = groups()

    # ---- 組ごと・目標ごとの答えの式の数（4つの数え方） ----
    num = {k: np.zeros((len(G), len(TS)), dtype=int) for k, _ in WAYS}
    for i, g in enumerate(G):
        for j, t in enumerate(TS):
            num["written"][i, j] = count_written(g, t)
        for k in ("swap", "order", "one"):
            c = Counter(_forms(g, k).values())
            for j, t in enumerate(TS):
                num[k][i, j] = c[(t, 1)]
    j10 = TS.index(10)
    # 目標10 は共通の場の answers() でも数え、同じ数になることを確かめる
    same = all(len(answers(g, mode=k)) == num[k][i, j10] for i, g in enumerate(G) for k in ("swap", "order", "one"))
    texts_ok = [check_text(g, f, 10) for g in G for k in ("order", "one") for f in answers(g, mode=k)]
    out["checks"] = {"answers_same_as_count": same, "texts_checked": len(texts_ok), "texts_all_ok": all(texts_ok)}
    print("count", round(time.time() - t0, 1))

    tab = []
    for j, t in enumerate(TS):
        ok = np.array([makes(g, t) for g in G])
        assert all((num[k][:, j] > 0).tolist() == ok.tolist() for k, _ in WAYS)
        r = {"target": t, "groups_makes": int(ok.sum())}
        for k, _ in WAYS:
            x = num[k][ok, j]
            r[f"total_{k}"] = int(x.sum()); r[f"mean_{k}"] = float(x.mean()); r[f"median_{k}"] = int(q_inv(x, .5))
            r[f"mean495_{k}"] = float(num[k][:, j].mean())
        for k in ("swap", "order", "one"):
            r[f"ratio_written_{k}"] = r["mean_written"] / r[f"mean_{k}"]
        r["ratio_swap_order"] = r["mean_swap"] / r["mean_order"]
        tab.append(r)
    out["by_target"] = tab
    out["main"] = tab[j10]

    ok = num["written"][:, j10] > 0
    good = [g for g, o in zip(G, ok) if o]
    A, C, B, D = (num[k][ok, j10] for k in ("written", "swap", "order", "one"))

    def spread(x):
        return {"min": float(x.min()), "q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9)), "max": float(x.max()),
                "mean": float(x.mean()), "min_groups": [name(g) for g, v in zip(good, x) if v == x.min()][:12],
                "n_min": int((x == x.min()).sum()), "max_groups": [name(g) for g, v in zip(good, x) if v == x.max()][:12]}
    out["ratio_each"] = {"written_order": spread(A / B), "written_swap": spread(A / C)}

    # ---- 多い順の上位10組 ----
    def top(x, tie=1):
        o = sorted(range(len(x)), key=lambda i: (-x[i], tie * i))
        return o[:10]
    tops = {k: top(x) for k, x in (("written", A), ("swap", C), ("order", B))}
    out["top10"] = {k: [{"group": name(good[i]), "written": int(A[i]), "swap": int(C[i]), "order": int(B[i])} for i in v] for k, v in tops.items()}
    out["top10_common"] = {"written_order": len(set(tops["written"]) & set(tops["order"])), "written_swap": len(set(tops["written"]) & set(tops["swap"])),
                           "written_order_groups": [name(good[i]) for i in tops["written"] if i in tops["order"]],
                           "written_order_tie_reversed": len(set(top(A, -1)) & set(top(B, -1)))}

    bv = int(B[tops["order"][-1]]); tied = [i for i in range(len(B)) if B[i] == bv]; up = [i for i in range(len(B)) if B[i] > bv]
    ta = set(tops["written"]); slot = 10 - len(up); hit = sum(i in ta for i in tied); base = sum(i in ta for i in up)
    out["top10_common"]["order_border"] = {"value": bv, "groups_above": len(up), "groups_tied": len(tied),
        "common_min": base + max(0, slot - (len(tied) - hit)), "common_max": base + min(slot, hit)}

    # ---- 式の中身：1つの式にまとまるものの例、4つの数の違う組での式の総数 ----
    out["example_1234"] = {"written": count_written((1, 2, 3, 4)), "swap": len(answers((1, 2, 3, 4), mode="swap")),
                           "order": [text(f) for f in answers((1, 2, 3, 4))], "one": [text(f) for f in answers((1, 2, 3, 4), mode="one")]}
    one = [(g, int(a), int(c)) for g, a, c, b in zip(good, A, C, B) if b == 1]
    top1 = max(one, key=lambda z: z[1])
    out["one_answer_most_written"] = {"group": name(top1[0]), "written": top1[1], "swap": top1[2], "text": text(answers(top1[0])[0])}
    out["one_answer_least_written"] = (lambda z: {"group": name(z[0]), "written": z[1], "swap": z[2], "text": text(answers(z[0])[0])})(min(one, key=lambda z: z[1]))
    big = (101, 1009, 10007, 100003)
    fo = _forms(big, "order")
    out["big_numbers"] = {"numbers": list(big), "written": int(sum(_count(big, "+-*/", True, True).values()) // (24 // n_orders(big))), "swap": len(_forms(big, "swap")),
                          "order": len(fo), "order_distinct_values": len(set(fo.values())), "values": len(values(big))}
    b = out["big_numbers"]; b["ratio_written_swap"] = b["written"] / b["swap"]; b["ratio_written_order"] = b["written"] / b["order"]
    print("main", round(time.time() - t0, 1))

    # ---- 書き出し ----
    (RES / "a2833_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "by_target.csv", tab)
    wcsv(DATA / "answers_per_group.csv", [{"group": "-".join(map(str, g)), "written": int(a), "swap": int(c), "order": int(b_), "one": int(d),
         "ratio_written_order": float(a / b_), "ratio_written_swap": float(a / c)} for g, a, c, b_, d in zip(good, A, C, B, D)])

    # ---- 図1：4つの数え方の平均 ----
    m = out["main"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    lab = ["まとめない", "左右の入れかえ\nだけまとめる", "まとめる（主）", "まとめる＋\n1の掛け割りも同じ"]
    v = [m[f"mean_{k}"] for k, _ in WAYS]
    ax.bar(range(4), v, color=[GRAY, LIGHT, BLUE, GREEN], width=0.6)
    for i, (x, r) in enumerate(zip(v, [None, m["ratio_written_swap"], m["ratio_written_order"], m["ratio_written_one"]])):
        ax.text(i, x + 0.8, f"{x:.4f}通り" + (f"\nまとめないは\nこの{r:.4f}倍" if r else ""), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("1組あたりの答えの式の数の平均")
    ax.set_title("同じ447組でも、答えの数の平均は数え方で変わる")
    save(fig, "a2833_mean_by_way.png", SRC + "。目標10を作れる447組の平均")

    # ---- 図2：組ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    bins = np.arange(0, 95, 2.5)
    ax.hist(A / B, bins=bins, color=BLUE, alpha=0.9, label="まとめない÷まとめる")
    ax.hist(A / C, bins=bins, histtype="step", color=ORANGE, lw=2, label="まとめない÷左右の入れかえだけまとめる")
    ax.set_xlim(0, 92.5); ax.set_xlabel("組ごとの倍率（倍）"); ax.set_ylabel("組の数（447組のうち）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("倍率は組ごとに散らばる")
    save(fig, "a2833_ratio_per_group.png", SRC + "。目標10を作れる447組、棒の幅は2.5倍")

    # ---- 図3：目標ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(TS))
    for dx, k, c, l in ((-0.2, "order", BLUE, "まとめない÷まとめる"), (0.2, "swap", ORANGE, "まとめない÷左右の入れかえだけまとめる")):
        y = [r[f"ratio_written_{k}"] for r in tab]
        ax.bar(x + dx, y, width=0.38, color=c, label=l)
        for xi, yi in zip(x + dx, y):
            ax.text(xi, yi + 0.2, f"{yi:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"目標{t}\n（{r['groups_makes']}組）" for t, r in zip(TS, tab)])
    ax.set_ylim(0, 15.5); ax.set_ylabel("平均どうしの比（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("どの目標でも、倍率を大きく動かすのはまとめ方")
    save(fig, "a2833_ratio_by_target.png", SRC + "。かっこの中はその目標を作れる組の数")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
