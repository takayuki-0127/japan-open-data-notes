"""3072 手本と調べる文とで話題が違うと当たる割合は何ポイント下がり、話題で動く語を外すと戻るのか、さらに下がるのか（書き手の見分け）

語の3つに1つを、調べる文でだけ何倍か何分の1にする。向きは種の並び[3072, 1, 場の種]、手本の話題をばらばらにする確かめは[3072, 2, 場の種]。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw, write_sample, write_text, distance, hit, mean_band, rounded, round_half_up, field_check, save, FIELD_EXPECTED,
                    FIELD_SEED, RUNS, VOCAB, BASE, BLOCK, WORDS, DATA, RES, BLUE, GREEN, INK)

NO = 3072
SRC = "出典：作成者が置いた架空のデータ（記事3072）。"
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


TOPIC = np.arange(VOCAB) % 3 == 2                                  # 話題で動く語：3番・6番・9番…
ALL30 = slice(0, WORDS)
KEEP20 = np.array([j for j in range(WORDS) if not TOPIC[j]])       # 上位30個から、動く語を外した20個
FILL30 = np.array([j for j in range(VOCAB) if not TOPIC[j]][:WORDS])   # 動かない語を上から30個
MOVES = (1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2)
LENS = (200, 500, 1000)


def ways(seed, who=1, key=1):
    """話題で動く語の向き（＋1か−1、動かない語は0）。who=1 は10人とも同じ向き、who=10 は1人ごと"""
    return np.where(np.random.default_rng([NO, key, seed]).random((RUNS, who, VOCAB)) < .5, -1., 1.) * TOPIC


def three(x, q):
    """組ごとの当たる割合：30個のまま、動く語を外した20個、外して次の語で埋めた30個"""
    return hit(distance(x, q, ALL30)), hit(distance(x, q, KEEP20)), hit(distance(x, q, FILL30))


def main():
    out = {"field_check": check_field(), "topic_words_in_30": int(TOPIC[:WORDS].sum()), "topic_words_base_sum_pct": float(100 * BASE[:WORDS][TOPIC[:WORDS]].sum()), "words_30_base_sum_pct": float(100 * BASE[:WORDS].sum())}
    F = make_field(); q = F["sample"]; sg = ways(FIELD_SEED); base, rows, per = {}, [], {}
    for f in MOVES:
        for n, x in grow(F, LENS, F["rate"] * f ** sg):
            a, o, g = three(x, q)
            if f == 1:
                base[n] = (a, o)
            rows.append({"length": n, "move": float(f), "all30": band(a), "drop20": band(o), "fill30": band(g), "loss_by_topic": band(a - base[n][0]), "drop_change": band(o - a), "drop_vs_same_topic": band(o - base[n][0]), "fill_change": band(g - a)})
            if n == 500 and f in (1, 1.5, 2):
                per[f] = (a, o)
    out["by_move"] = rows; R = {(r["length"], r["move"]): r for r in rows}
    out["main"] = {"same_topic": R[500, 1.0], "move_1.5": R[500, 1.5], "move_1.7": R[500, 1.7], "move_2": R[500, 2.0]}
    x = write_text(F["rate"] * 1.5 ** sg, 500) / 500
    a, o, g = three(x, write_sample(F["rate"] * 1.5 ** sg)); out["same_topic_sample"] = {"all30": band(a), "drop20": band(o), "drop_change": band(o - a), "vs_plain_topic": band(a - base[500][0])}
    out["mixed_sample"] = []
    for f in (1.2, 1.5, 2):
        x = write_text(F["rate"] * f ** sg, 500) / 500; a, o, g = three(x, write_sample(F["rate"] * f ** ways(FIELD_SEED, 10, 2)))
        out["mixed_sample"].append({"move": float(f), "all30": band(a), "drop20": band(o), "drop_change": band(o - a), "loss_by_topic": band(a - base[500][0])})
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); s = ways(sd); r = {"seed": sd}
        for f in (1, 1.5, 1.7, 1.8, 2):
            a, o, g = three(write_text(G["rate"] * f ** s, 500, sd) / 500, G["sample"])
            if f == 1:
                b0 = a
            r |= {f"all30_{f}": float(a.mean()), f"loss_{f}": float((a - b0).mean()), f"drop_change_{f}": float((o - a).mean())}
        out["remake"].append(r)
    out["remake_range"] = {k: low_high(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    (RES / "a3072_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_move.csv", [{"length": r["length"], "move": r["move"], **{k2: v for k in ("all30", "drop20", "fill30", "loss_by_topic", "drop_change") for k2, v in flat(k, r[k]).items()}} for r in rows])
    write_csv(DATA / "hit_by_group_500.csv", [{"group": i + 1, **{f"{nm}_{f}": float(v[i]) for f in per for nm, v in zip(("all30", "drop20"), per[f])}} for i in range(RUNS)])

    # ---- 図1：1.5倍と2倍で、外したときの向きが逆 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True)
    for ax, f in zip(axes, (1.5, 2.0)):
        r = R[500, f]
        for i, (v, c) in enumerate(((R[500, 1.0]["all30"], BLUE), (r["all30"], BLUE), (r["drop20"], GREEN))):
            bars(ax, i, v, c, width=.58, label={1: "30個の語のまま照らす", 2: "話題で動く語を外して照らす"}.get(i)); ax.text(i, v[2] + 1.2, num(v[0]) + "%", ha="center", fontsize=10.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["同じ話題\n30個のまま", "違う話題\n30個のまま", "違う話題\n外して20個"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
        ax.set_title(f"話題で動く語が{'1.5倍か1.5分の1' if f == 1.5 else '2倍か2分の1'}になる\n外すと{sign(r['drop_change'][0])}ポイント", fontsize=11.5)
    axes[0].set_ylabel("当たる割合（%）"); axes[1].legend(frameon=False, fontsize=9, loc="upper right", ncol=2, columnspacing=1); fig.suptitle("話題で動く語を外すと、さらに下がるときと、一部だけ戻るときがある", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3072_two_moves.png", SRC + "500語の文、候補10人、2,000組。細い縦線は95%の幅")

    # ---- 図2：動きの大きさと当たる割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); v5 = [r for r in rows if r["length"] == 500]; xs = [r["move"] for r in v5]
    for k, c, mk, nm in (("all30", BLUE, "o", "30個の語のまま照らす"), ("drop20", GREEN, "s", "話題で動く語を外して、20個で照らす")):
        ax.plot(xs, [r[k][0] for r in v5], color=c, marker=mk, label=nm)
        for r in v5:
            ax.plot([r["move"]] * 2, r[k][1:], color=INK, lw=1)
    ax.axvline(1.7, color=INK, ls=":", lw=1.2); ax.text(1.71, 91.5, "1.7倍では差が\nあるとは言えない", fontsize=9.5, va="top")
    ax.set_xticks(MOVES); ax.set_xticklabels(["1\n（同じ話題）"] + [f"{m:g}" for m in MOVES[1:]]); ax.set_ylim(60, 92); ax.set_xlabel("話題で動く語の割合が、何倍か何分の1になるか"); ax.set_ylabel("当たる割合（%、軸は60から）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("500語の文：動きが小さいと外さない方が、大きいと外す方が当たる")
    save(fig, "a3072_by_move.png", SRC + "候補10人、2,000組。細い縦線は95%の幅", y=-.06)

    # ---- 図3：文の長さごとの、外したときの動き ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for n, ls, mk in ((200, ":", "^"), (500, "-", "o"), (1000, "--", "s")):
        v = [r for r in rows if r["length"] == n]; ax.plot(xs, [r["drop_change"][0] for r in v], color=GREEN, ls=ls, marker=mk, label=f"{n:,}語の文")
        for r in v:
            ax.plot([r["move"]] * 2, r["drop_change"][1:], color=INK, lw=1)
    ax.axhline(0, color=INK, ls=":", lw=1.3); ax.text(1.0, .5, "上：外す方が当たる", fontsize=9.5); ax.text(1.0, -1.6, "下：外さない方が当たる", fontsize=9.5)
    ax.set_xticks(MOVES); ax.set_xticklabels([f"{m:g}" for m in MOVES]); ax.set_xlabel("話題で動く語の割合が、何倍か何分の1になるか"); ax.set_ylabel("外したときの動き（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("文が長いほど、小さい動きから「外す方が当たる」に変わる")
    save(fig, "a3072_where_it_flips.png", SRC + "候補10人、2,000組。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
