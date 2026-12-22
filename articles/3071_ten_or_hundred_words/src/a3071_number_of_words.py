"""3071 数える語を30個から10個に減らすのと100個に増やすのとで、500語の文の当たる割合は何ポイントずつ動くのか（書き手の見分け）

同じ文と手本を、ふつうの割合の大きい順に上から5〜100個の語で照らす。この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw, write_sample, write_text, distance, hit, mean_band, rounded, round_half_up, field_check, save, FIELD_EXPECTED,
                    RUNS, BASE, BLOCK, SAMPLE, DATA, RES, BLUE, INK)

NO = 3071
SRC = "出典：作成者が置いた架空のデータ（記事3071）。"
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


COUNTS = (5, 10, 20, 30, 50, 100)
LENS = (200, 500, 1000)


def by_words(x, q, counts=COUNTS):
    """使う語を上から w 個にしたときの、組ごとの当たる割合"""
    return {w: hit(distance(x, q, slice(0, w))) for w in counts}


def summary(h):
    """語の数ごとの当たる割合と、30個との差"""
    return {"hit": {str(w): band(v) for w, v in h.items()}, "diff_10": band(h[10] - h[30]), "diff_100": band(h[100] - h[30])}


def no_habit_after_30(F):
    """31番から後の語に癖がない書き手の割合"""
    r = F["rate"].copy(); r[:, :, 30:] = BASE[30:]
    return r


def main():
    out = {"field_check": check_field()}
    F = make_field(); q = F["sample"]; out["by_length"] = []
    for n, x in grow(F, LENS):
        h = by_words(x, q); r = {"length": n, **summary(h), "only_11_30": band(hit(distance(x, q, slice(10, 30)))), "only_31_100": band(hit(distance(x, q, slice(30, 100))))}
        out["by_length"].append(r)
        if n == 500:
            per, x500 = h, x
    out["main"] = out["by_length"][1]
    out["base_sum_pct"] = {str(w): float(100 * BASE[:w].sum()) for w in COUNTS} | {"31_100": float(100 * BASE[30:].sum())}
    out["other"] = []
    for S in (1000, 2000, 5000):
        out["other"].append({"case": f"手本{S:,}語", **summary(by_words(x500, write_sample(F["rate"], S)))})
    r = no_habit_after_30(F); out["other"].append({"case": "31番から後の語に癖がない", **summary(by_words(write_text(r, 500) / 500, write_sample(r)))})
    G = make_field(habit=(.25, .25)); out["other"].append({"case": "どの語も癖0.25", **summary(by_words(write_text(G["rate"], 500) / 500, G["sample"]))})
    del G
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); x = write_text(G["rate"], 500, sd) / 500; a = summary(by_words(x, G["sample"], (10, 30, 100))); b = summary(by_words(x, write_sample(G["rate"], 1000, sd), (10, 30, 100)))
        r = no_habit_after_30(G); c = summary(by_words(write_text(r, 500, sd) / 500, write_sample(r, SAMPLE, sd), (10, 30, 100)))
        out["remake"].append({"seed": sd, "hit_30": a["hit"]["30"][0], "diff_10": a["diff_10"][0], "diff_100": a["diff_100"][0], "sample1000_diff_100": b["diff_100"][0], "nohabit_diff_100": c["diff_100"][0]})
    out["remake_range"] = {k: low_high(out["remake"], k) for k in ("hit_30", "diff_10", "diff_100", "sample1000_diff_100", "nohabit_diff_100")}
    (RES / "a3071_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_words.csv", [{"case": c, "words": w, **flat("hit", r["hit"][str(w)])} for c, r in [(f"主な場・文{r['length']:,}語", r) for r in out["by_length"]] + [(r["case"], r) for r in out["other"]] for w in COUNTS])
    write_csv(DATA / "hit_by_group_500.csv", [{"group": i + 1, **{f"hit_pct_{w}": float(per[w][i]) for w in COUNTS}} for i in range(RUNS)])

    # ---- 図1：3つの置き方で、減らす・増やす ----
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.6), sharey=True); C = {r["case"]: r for r in out["other"]}
    for ax, (t, r) in zip(axes, (("主な場（手本20,000語）", out["main"]), ("手本を1,000語にする", C["手本1,000語"]), ("31番から後の語に癖がない", C["31番から後の語に癖がない"]))):
        for i, k in enumerate(("diff_10", "diff_100")):
            v = r[k]; bars(ax, i, v, BLUE, width=.55, label="当たる割合の動き" if i == 0 else None); ax.text(i, v[2] + .6 if v[0] > 0 else v[1] - .6, sign(v[0]), ha="center", va="bottom" if v[0] > 0 else "top", fontsize=11)
        ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks([0, 1]); ax.set_xticklabels(["10個に減らす", "100個に増やす"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(-22, 13); ax.set_title(f"{t}\n30個では{num(r['hit']['30'][0])}%", fontsize=11.5)
    axes[0].set_ylabel("30個のときとの差（ポイント）"); axes[0].legend(frameon=False, fontsize=9.5, loc="lower right"); fig.suptitle("語を100個に増やすと、上がる置き方と下がる置き方がある", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3071_fewer_or_more.png", SRC + "500語の文、候補10人、2,000組。細い縦線は95%の幅")

    # ---- 図2：語の数と当たる割合（手本の長さ） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); xs = range(len(COUNTS))
    for nm, r, ls, mk in (("手本20,000語（主な場）", out["main"], "-", "o"), ("手本5,000語", C["手本5,000語"], "-.", "D"), ("手本2,000語", C["手本2,000語"], "--", "s"), ("手本1,000語", C["手本1,000語"], ":", "^")):
        ax.plot(xs, [r["hit"][str(w)][0] for w in COUNTS], color=BLUE, ls=ls, marker=mk, label=nm)
        for i, w in enumerate(COUNTS):
            ax.plot([i, i], r["hit"][str(w)][1:], color=INK, lw=1)
    for i, w in enumerate(COUNTS):
        ax.text(i, out["main"]["hit"][str(w)][0] + 2.5, num(out["main"]["hit"][str(w)][0], 1), ha="center", fontsize=9); ax.text(i, C["手本1,000語"]["hit"][str(w)][0] - 6, num(C["手本1,000語"]["hit"][str(w)][0], 1), ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{w}個" for w in COUNTS]); ax.set_ylim(0, 105); ax.set_xlabel("照らすのに使う語の数（よく使う順の上から）"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right", ncol=2)
    ax.set_title("手本が1,000語だと、語を増やしても30〜50個のあたりで頭打ち")
    save(fig, "a3071_by_sample.png", SRC + "500語の文、候補10人、2,000組。細い縦線は95%の幅。横軸の間隔は等しくしてある")

    # ---- 図3：文の長さごとの動き ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, r in enumerate(out["by_length"]):
        for d, k, ht, nm in ((-.2, "diff_10", "//", "10個に減らす"), (.2, "diff_100", "", "100個に増やす")):
            v = r[k]; bars(ax, i + d, v, "white" if ht else BLUE, width=.38, edgecolor=BLUE, hatch=ht, label=nm if i == 0 else None); ax.text(i + d, v[2] + .5 if v[0] > 0 else v[1] - .5, sign(v[0]), ha="center", va="bottom" if v[0] > 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(range(3)); ax.set_xticklabels([f"{r['length']:,}語の文\n（30個で{num(r['hit']['30'][0], 1)}%）" for r in out["by_length"]]); ax.set_ylim(-21, 17); ax.set_ylabel("30個のときとの差（ポイント）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("手本20,000語：増やして上がる分は、文が長いほど小さい")
    save(fig, "a3071_by_text_length.png", SRC + "候補10人、2,000組。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
