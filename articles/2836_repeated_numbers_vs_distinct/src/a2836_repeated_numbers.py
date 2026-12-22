"""2836 4つの数のうち同じ数が2つ以上ある組は、全部違う数の組と比べて、10を作れる割合が何ポイント違うのか？（数を作るパズル）

1〜9 の495組を、全部違う126組と同じ数が2つ以上ある369組に分け、作れる割合を比べる。
全部数え上げで、乱数は共通の場の確かめ（field_check）のほかには使わない。
"""
import json
import time
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import (groups, makes, answers, count_written, text, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2836）。1〜9の4つの数の495組を全部数え上げた"
TS = (6, 10, 12, 20, 24)
KINDS = [("1111", "全部違う"), ("211", "同じ2つが1組"), ("22", "2つずつ2組"), ("31", "同じ3つ"), ("4", "4つ同じ")]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def name(g):
    return "・".join(map(str, g))


def kind(g):
    return "".join(map(str, sorted(Counter(g).values(), reverse=True)))


def rate(gs, t=10):
    n = sum(makes(g, t) for g in gs)
    return {"groups": len(gs), "makes": n, "pct": 100 * n / len(gs)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = groups()
    D = [g for g in G if kind(g) == "1111"]; R = [g for g in G if kind(g) != "1111"]
    ans = {g: len(answers(g)) for g in G}; wr = {g: count_written(g) for g in G}
    d, r = rate(D), rate(R)
    out["main"] = {"distinct": d, "repeated": r, "diff_points": d["pct"] - r["pct"], "all_groups": rate(G),
                   "distinct_share_pct": 100 * len(D) / len(G), "cannot_repeated": r["groups"] - r["makes"]}

    # ---- 同じ数の入り方ごと ----
    pat = []
    for k, l in KINDS:
        gs = [g for g in G if kind(g) == k]; ok = [g for g in gs if makes(g)]
        pat.append({"kind": l, **rate(gs), "diff_from_distinct": d["pct"] - rate(gs)["pct"], "answers_mean": float(np.mean([ans[g] for g in gs])),
                    "answers_mean_makes_only": float(np.mean([ans[g] for g in ok])), "answers_max": max(ans[g] for g in gs), "answers_min": min(ans[g] for g in gs)})
    out["by_kind"] = pat
    mean = lambda x, gs: float(np.mean([x[g] for g in gs]))
    out["answers"] = {"distinct_mean": mean(ans, D), "repeated_mean": mean(ans, R), "repeated_mean_makes_only": mean(ans, [g for g in R if makes(g)]),
                      "distinct_min": min(ans[g] for g in D), "distinct_one_answer": sum(ans[g] == 1 for g in D), "repeated_one_answer": sum(ans[g] == 1 for g in R),
                      "written_distinct_mean": mean(wr, D), "written_repeated_mean": mean(wr, R)}
    out["four_same"] = [{"group": name(g), "makes": int(makes(g)), "answers": [text(f) for f in answers(g)]} for g in G if kind(g) == "4"]
    out["cannot"] = {l: [name(g) for g in G if kind(g) == k and not makes(g)] for k, l in KINDS}

    # ---- 目標1〜30 ----
    tab = []
    for t in range(1, 31):
        row = {"target": t, "distinct_makes": rate(D, t)["makes"], "distinct_pct": rate(D, t)["pct"], "repeated_makes": rate(R, t)["makes"], "repeated_pct": rate(R, t)["pct"]}
        row["diff_points"] = row["distinct_pct"] - row["repeated_pct"]
        for k, l in KINDS[1:]:
            row[f"pct_{k}"] = rate([g for g in G if kind(g) == k], t)["pct"]
        tab.append(row)
    df = [x["diff_points"] for x in tab]
    out["targets_1_30"] = {"distinct_mean_pct": float(np.mean([x["distinct_pct"] for x in tab])), "repeated_mean_pct": float(np.mean([x["repeated_pct"] for x in tab])),
                           "diff_mean": float(np.mean(df)), "diff_min": [tab[int(np.argmin(df))]["target"], min(df)], "diff_max": [tab[int(np.argmax(df))]["target"], max(df)],
                           "targets_distinct_lower": [x["target"] for x in tab if x["diff_points"] < 0], "targets_distinct_100": [x["target"] for x in tab if x["distinct_makes"] == len(D)],
                           "rank_of_10_from_small": 1 + sum(v < df[9] for v in df)}
    out["by_target5"] = [x for x in tab if x["target"] in TS]
    print("main", round(time.time() - t0, 1))

    # ---- 書き出し ----
    (RES / "a2836_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "by_kind.csv", pat); wcsv(RES / "by_target_1_30.csv", tab)
    wcsv(DATA / "groups_kind.csv", [{"group": "-".join(map(str, g)), "kind": dict(KINDS)[kind(g)], "makes10": int(makes(g)), "answers": ans[g]} for g in G])

    # ---- 図1：入り方ごとの割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    rows = [("全部違う", d, BLUE), ("同じ数が\n2つ以上", r, ORANGE)] + [(p["kind"], p, "#f3b08f") for p in pat[1:]]
    xs = [0, 1, 2.4, 3.4, 4.4, 5.4]
    for x, (l, v, c) in zip(xs, rows):
        ax.bar(x, v["pct"], color=c, width=0.68)
        ax.text(x, v["pct"] + 1.5, f"{v['pct']:.4f}%\n（{v['groups']}組中{v['makes']}組）", ha="center", fontsize=8.5)
    ax.axvline(1.7, color=GRAY, lw=1, ls=":"); ax.text(3.9, 118, "同じ数が2つ以上ある369組の内訳", ha="center", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels([x[0] for x in rows]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("10を作れる組の割合（%）")
    ax.set_title("同じ数がある組は、10を作れる割合が低い")
    save(fig, "a2836_by_kind.png", SRC)

    # ---- 図2：目標1〜30 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    t = [x["target"] for x in tab]
    ax.plot(t, [x["distinct_pct"] for x in tab], "o-", color=BLUE, ms=4.5, label="全部違う126組")
    ax.plot(t, [x["repeated_pct"] for x in tab], "s-", color=ORANGE, ms=4, label="同じ数が2つ以上ある369組")
    ax.axvline(10, color=GRAY, lw=1, ls=":"); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlim(0, 31); ax.set_ylim(0, 106)
    ax.set_xlabel("目標の数"); ax.set_ylabel("作れる組の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("目標1〜30のどれでも、全部違う組のほうが高い")
    save(fig, "a2836_by_target_1_30.png", SRC + "。点線は目標10")

    # ---- 図3：答えの数の分布 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    lab = ["0\n（作れない）", "1", "2", "3", "4〜5", "6〜10", "11以上"]; rng = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 99)]
    dist = []
    for gs, dx, c, l in ((D, -0.2, BLUE, "全部違う126組"), (R, 0.2, ORANGE, "同じ数が2つ以上ある369組")):
        y = [100 * sum(lo <= ans[g] <= hi for g in gs) / len(gs) for lo, hi in rng]
        dist.append(y); ax.bar(np.arange(7) + dx, y, width=0.38, color=c, label=l)
        for x, v in zip(np.arange(7) + dx, y):
            ax.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(7)); ax.set_xticklabels(lab); ax.set_xlabel("答えの式の数（通り、まとめる数え方）"); ax.set_ylabel("それぞれの組の中の割合（%）")
    ax.set_ylim(0, max(map(max, dist)) * 1.18); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("同じ数がある組は、答えの式の数も少ない側に寄る")
    save(fig, "a2836_answer_count.png", SRC + "。目標10", y=-0.08)
    wcsv(RES / "answer_count_share.csv", [{"answers": l.replace("\n", ""), "distinct_pct": a, "repeated_pct": b} for l, a, b in zip(lab, *dist)])
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
