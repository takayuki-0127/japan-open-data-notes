"""3070 500語の文で、候補の書き手を3人・10人・50人に増やすと、当たる割合は何%ずつに下がるのか（書き手の見分け）

50人の場を作り、最初の3人・5人・10人・20人・50人を候補にする。この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw, write_text, distance, pick, hit, mean_band, rounded, round_half_up, field_check, save, FIELD_EXPECTED, RUNS,
                    BLOCK, DATA, RES, BLUE, GRAY, INK)

NO = 3070
SRC = "出典：作成者が置いた架空のデータ（記事3070）。"
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def sign(v, nd=2):
    return ("＋" if v > 0 else "−" if v < 0 else "") + num(abs(v), nd)


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def grow(F, lengths, rate=None):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 語の割合）を返す"""
    x = 0; rate = F["rate"] if rate is None else rate
    for k in range(max(lengths) // BLOCK):
        x = x + draw(rate, BLOCK, [F["seed"], 4, k])
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def low_high(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key] for r in rows]
    return [min(v), max(v)]


def bars(ax, x, m, color, **kw):
    """棒と、95%の幅の細い線"""
    ax.bar(x, m[0], color=color, **kw); ax.plot([x, x], m[1:], color=INK, lw=1.1)


COUNTS = (3, 5, 10, 20, 50)
LENS = (200, 500, 1000)


def share(m):
    """組ごとの割合（%）"""
    return 100.0 * m.mean(1)


def by_count(x, q, counts=COUNTS):
    """候補が c 人のときの、組ごとの当たる割合。候補の全員が1本ずつ書く"""
    return {c: hit(distance(x[:, :c], q[:, :c])) for c in counts}


def main():
    out = {"field_check": check_field()}
    F = make_field(writers=50); q = F["sample"]; out["by_length"] = []; per = {}
    for n, x in grow(F, LENS):
        h = by_count(x, q); per[n] = h
        same = {c: share(pick(distance(x[:, :3], q[:, :c])) == np.arange(3)) for c in COUNTS}
        d = distance(x, q); rk = (d < np.diagonal(d, axis1=1, axis2=2)[:, :, None]).sum(2)
        r = {"length": n, "hit": {str(c): band(v) for c, v in h.items()}, "times_chance": {str(c): float(v.mean() * c / 100) for c, v in h.items()},
             "diff_3_to_10": band(h[10] - h[3]), "diff_10_to_50": band(h[50] - h[10]), "diff_3_to_50": band(h[50] - h[3]), "same_three": {str(c): band(v) for c, v in same.items()},
             "same_three_diff_3_to_10": band(same[10] - same[3]), "same_three_diff_10_to_50": band(same[50] - same[10]),
             "within_50": {str(k): band(share(rk < k)) for k in (1, 3, 5, 10)}}
        out["by_length"].append(r)
        del d, rk
    out["main"] = out["by_length"][1]
    del F, x
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd, writers=50); x = write_text(G["rate"], 500, sd) / 500; h = by_count(x, G["sample"], (3, 10, 50))
        out["remake"].append({"seed": sd, **{f"hit_{c}": float(v.mean()) for c, v in h.items()}, "diff_3_to_10": float((h[10] - h[3]).mean()), "diff_10_to_50": float((h[50] - h[10]).mean())})
        del G, x
    out["remake_range"] = {k: low_high(out["remake"], k) for k in ("hit_3", "hit_10", "hit_50", "diff_3_to_10", "diff_10_to_50")}
    (RES / "a3070_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_count.csv", [{"length": r["length"], "candidates": c, **flat("hit", r["hit"][str(c)]), "chance": 100 / c, "times_chance": r["times_chance"][str(c)], **flat("same_three", r["same_three"][str(c)])} for r in out["by_length"] for c in COUNTS])
    write_csv(DATA / "hit_by_group_500.csv", [{"group": i + 1, **{f"hit_pct_{c}": float(per[500][c][i]) for c in COUNTS}} for i in range(RUNS)])

    # ---- 図1：候補の人数と当たる割合 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); m = out["main"]["hit"]
    for i, c in enumerate(COUNTS):
        bars(ax, i - .2, m[str(c)], BLUE, width=.4, label="当たる割合" if i == 0 else None); ax.bar(i + .2, 100 / c, color=GRAY, width=.4, label="でたらめに1人を選ぶ" if i == 0 else None)
        ax.text(i - .2, m[str(c)][2] + 1.2, num(m[str(c)][0]), ha="center", fontsize=9.5); ax.text(i + .2, 100 / c + 1.2, num(100 / c, 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(len(COUNTS))); ax.set_xticklabels([f"{c}人" for c in COUNTS]); ax.set_ylim(0, 114); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("候補の書き手の人数"); ax.set_ylabel("割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2); ax.set_title("500語の文：候補が増えると当たる割合は下がる")
    save(fig, "a3070_hit_by_candidates.png", SRC + "候補の全員が1本ずつ書く。2,000組。細い縦線は95%の幅")

    # ---- 図2：文の長さごと ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for r, ls, mk in zip(out["by_length"], (":", "-", "--"), ("^", "o", "s")):
        y = [r["hit"][str(c)][0] for c in COUNTS]; ax.plot(range(len(COUNTS)), y, color=BLUE, ls=ls, marker=mk, label=f"{r['length']:,}語の文")
        for i, c in enumerate(COUNTS):
            ax.plot([i, i], r["hit"][str(c)][1:], color=INK, lw=1)
        ax.text(4.1, y[-1] - 1, num(y[-1], 1), fontsize=9.5)
    ax.plot(range(len(COUNTS)), [100 / c for c in COUNTS], color=GRAY, marker="o", ms=4, label="でたらめに1人を選ぶ")
    ax.set_xticks(range(len(COUNTS))); ax.set_xticklabels([f"{c}人" for c in COUNTS]); ax.set_xlim(-.2, 4.6); ax.set_ylim(0, 105); ax.set_xlabel("候補の書き手の人数"); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(.38, .14), ncol=2); ax.set_title("短い文ほど、候補を増やしたときの下がり方が大きい")
    save(fig, "a3070_by_length.png", SRC + "2,000組。細い縦線は95%の幅")

    # ---- 図3：50人のうち上位何人に入るか ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); ks = (1, 3, 5, 10); w = .25
    for j, (r, ht) in enumerate(zip(out["by_length"], ("//", "", "xx"))):
        for i, k in enumerate(ks):
            v = r["within_50"][str(k)]; bars(ax, i + (j - 1) * w, v, BLUE if not ht else "white", width=w * .92, edgecolor=BLUE, hatch=ht, label=f"{r['length']:,}語の文" if i == 0 else None)
            ax.text(i + (j - 1) * w, v[2] + 1.2, num(v[0], 1), ha="center", fontsize=8.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(["1位（選ばれる）", "3位まで", "5位まで", "10位まで"]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("本当の書き手が入る割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper left"); ax.set_title("候補50人：本当の書き手が、近い方から何位までに入るか")
    save(fig, "a3070_within_top.png", SRC + "候補50人、2,000組。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
