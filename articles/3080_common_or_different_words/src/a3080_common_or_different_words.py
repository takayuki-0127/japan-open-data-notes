"""3080 100個の語から、よく使う順に30個を選ぶのと、書き手ごとの差が大きい順に30個を選ぶのとで、当たる割合は何ポイント違うか（書き手の見分け）

どちらの30個も、手本だけから組ごとに選ぶ。手本20,000語と1,000語を並べ、文の長さ・選ぶ個数・差の測り方を変えて数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, write_sample, distance, hit, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, BLOCK, BASE, VOCAB, WORDS,
                    SAMPLE_STEPS, DATA, RES, BLUE, GREEN, INK)

NO = 3080
N = 300                                     # 文の長さ（語）
LENGTHS = (200, 300, 500, 1000)
WAYS = ("often", "gap", "raw", "rel")       # よく使う順、分散÷平均の順（主な「差が大きい順」）、標準偏差の順、標準偏差÷平均の順
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空のデータ（記事3080）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def share(m):
    """組ごとの、あてはまる文の割合（%）"""
    return 100.0 * m.mean(1)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def texts(rate, lengths, seed):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 語の割合）を返す"""
    x = 0
    for k in range(max(lengths) // BLOCK):
        x = x + write_text(rate, BLOCK, seed, start=k)
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def choose(q, how, k=WORDS):
    """手本 q から、組ごとに k 個の語を選ぶ（選んだ語が1、ほかが0）"""
    m = q.mean(1); v = q.var(1, ddof=1); mm = np.where(m > 0, m, 1)
    s = {"often": m, "gap": v / mm, "raw": v, "rel": np.sqrt(v) / mm}[how]
    w = np.zeros_like(m); np.put_along_axis(w, np.argsort(-s, 1, kind="stable")[:, :k], 1., 1)
    return w


def compare(x, q, w):
    """選び方 w ごとの当たる割合と、よく使う順との差"""
    h = {a: hit(distance(x, q, v)) for a, v in w.items()}
    return {"hit": {a: band(v) for a, v in h.items()}, "minus_often": {a: band(v - h["often"]) for a, v in h.items() if a != "often"}}


def two(rate, seed, sample, n=N, k=WORDS):
    """2つの選び方だけを比べる"""
    q = write_sample(rate, sample, seed)
    return compare(write_text(rate, n, seed) / n, q, {a: choose(q, a, k) for a in ("often", "gap")})


def main():
    out = {"field_check": check_field()}
    F = make_field(); r, seed = F["rate"], F["seed"]; X = dict(texts(r, LENGTHS, seed)); Q = {S: write_sample(r, S, seed) for S in SAMPLE_STEPS}
    out["by_sample"] = []; W = {}; counts = []
    for S, q in Q.items():
        w = W[S] = {a: choose(q, a) for a in WAYS}; e = {"sample": S, "shared_words": band((w["often"] * w["gap"]).sum(1))}
        e["mean_habit_size"] = {a: band((F["size"] * v).sum(1) / WORDS) for a, v in w.items()}; e["base_rate_sum_pct"] = {a: band(100 * (BASE * v).sum(1)) for a, v in w.items()}; e["length"] = {}
        for n, x in X.items():
            c = compare(x, q, w); h = hit(distance(x, q, slice(0, VOCAB))); o = hit(distance(x, q, w["often"])); c["all100"] = band(h); c["all100_minus_often"] = band(h - o); e["length"][str(n)] = c
        out["by_sample"].append(e)
        counts.append({a: w[a].sum(0) for a in ("often", "gap")})
    out["main"] = {str(S): {k: e["length"][str(N)][k] for k in ("hit", "minus_often")} for S, e in ((e["sample"], e) for e in out["by_sample"]) if S in (1000, 20000)}
    out["split"] = {f"choose_{a}_compare_{b}": compare(X[N], Q[b], {k: W[a][k] for k in ("often", "gap")}) for a, b in ((20000, 1000), (1000, 20000))}      # 選ぶ手本と照らす手本を分ける
    G = make_field(habit=(.25, .25)); out["same_habit"] = {str(S): two(G["rate"], seed, S) for S in (1000, 20000)}
    out["words"] = {str(k): {str(S): two(r, seed, S, k=k) for S in (1000, 20000)} for k in (10, 50)}
    out["remake"] = [{"seed": s, **{str(S): two(R, s, S) for S in SAMPLE_STEPS}} for s in REMAKE for R in [make_field(s)["rate"]]]
    out["remake_range"] = {str(S): {"diff": [min(v), max(v)]} for S in SAMPLE_STEPS for v in [[e[str(S)]["minus_often"]["gap"][0] for e in out["remake"]]]}
    (RES / "a3080_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_sample_and_length.csv", [{"sample": e["sample"], "text": n, **flat("often", c["hit"]["often"]), **flat("gap", c["hit"]["gap"]), **flat("gap_minus_often", c["minus_often"]["gap"]), **flat("raw", c["hit"]["raw"]), **flat("raw_minus_often", c["minus_often"]["raw"]),
                                                  **flat("rel", c["hit"]["rel"]), **flat("rel_minus_often", c["minus_often"]["rel"]), **flat("all100", c["all100"])} for e in out["by_sample"] for n, c in e["length"].items()])
    rows = [(f"same_habit_sample_{S}", c) for S, c in out["same_habit"].items()] + [(f"choose_{k}_words_sample_{S}", c) for k, d in out["words"].items() for S, c in d.items()] + list(out["split"].items()) \
        + [(f"remake_{e['seed']}_sample_{S}", e[str(S)]) for e in out["remake"] for S in SAMPLE_STEPS]
    write_csv(RES / "other_cases.csv", [{"case": a, "often": c["hit"]["often"][0], "gap": c["hit"]["gap"][0], **flat("gap_minus_often", c["minus_often"]["gap"])} for a, c in rows])
    write_csv(DATA / "times_chosen.csv", [{"word": j + 1, "base_rate_pct": float(100 * BASE[j]), **{f"{a}_{S}": int(c[a][j]) for S, c in zip(SAMPLE_STEPS, counts) for a in ("often", "gap")}} for j in range(VOCAB)])

    # ---- 図1：手本の長さで答えが逆になる ----
    B = out["by_sample"]; fig, ax = plt.subplots(figsize=(8.8, 5))
    for d, a, col, nm in ((-.19, "often", BLUE, "よく使う順に30個"), (.19, "gap", GREEN, "書き手ごとの差が大きい順に30個")):
        for i, e in enumerate(B):
            b = e["length"][str(N)]["hit"][a]; ax.bar(i + d, b[0], width=.36, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + 1, show(b[0]) + "%", ha="center", fontsize=9.5)
    for i, e in enumerate(B):
        v = e["length"][str(N)]["minus_often"]["gap"][0]; ax.text(i, 90, f"差 {'+' if v > 0 else '−'}{show(abs(v), 2)}", ha="center", fontsize=11, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{S:,}語" for S in SAMPLE_STEPS]); ax.set_xlabel("手本の長さ（1人あたり）"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2); ax.set_title("差が大きい順の30個は、手本20,000語では高く、1,000語では逆に低い")
    save(fig, "a3080_by_sample.png", SRC + "300語の文。「差」は、差が大きい順−よく使う順（ポイント）。細い縦線は95%の幅", y=-.04)

    # ---- 図2：文の長さを変えても ----
    fig, axs = plt.subplots(1, 4, figsize=(11.4, 4.2), sharey=True)
    for ax, e in zip(axs, B):
        for a, col, mk, ls, nm in (("often", BLUE, "o", "-", "よく使う順に30個"), ("gap", GREEN, "D", "--", "書き手ごとの差が大きい順に30個")):
            v = [e["length"][str(n)]["hit"][a] for n in LENGTHS]; ax.plot(range(4), [b[0] for b in v], color=col, marker=mk, ls=ls, lw=2, label=nm)
            for i, b in enumerate(v):
                ax.plot([i, i], b[1:], color=INK, lw=1.1)
        ax.set_title(f"手本 {e['sample']:,}語", fontsize=11.5); ax.set_xticks(range(4)); ax.set_xticklabels([f"{n:,}" for n in LENGTHS]); ax.set_xlabel("文の長さ（語）"); ax.set_xlim(-.3, 3.3); ax.set_ylim(0, 104)
    axs[0].set_ylabel("当たる割合（%）"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .99), fontsize=10)
    fig.suptitle("どちらの30個が当たるかは、文の長さではなく手本の長さで入れかわる", fontsize=13, y=1.05); fig.subplots_adjust(top=.83, wspace=.2)
    save(fig, "a3080_by_sample_and_text.png", SRC + "細い縦線は95%の幅", y=-.05)

    # ---- 図3：「差」の測り方 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); names = ["よく使う順", "差：分散÷平均\n（主な測り方）", "差：標準偏差\nのまま", "差：標準偏差\n÷平均"]
    for ax, S in zip(axs, (20000, 1000)):
        c = next(e for e in B if e["sample"] == S)["length"][str(N)]["hit"]
        for i, (a, ht) in enumerate(zip(WAYS, (None, None, "//", ".."))):
            b = c[a]; ax.bar(i, b[0], width=.62, color=BLUE if a == "often" else GREEN, hatch=ht, edgecolor="white", linewidth=0, label={"often": "よく使う順に30個", "gap": "書き手ごとの差が大きい順に30個"}.get(a)); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + 1.2, show(b[0]) + "%", ha="center", fontsize=10)
        ax.axhline(c["often"][0], color=INK, ls=":", lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5); ax.set_title(f"手本 {S:,}語", fontsize=11.5); ax.set_ylim(0, 92)
    axs[0].set_ylabel("当たる割合（%）"); axs[1].legend(frameon=False, fontsize=10, loc="upper right"); fig.suptitle("何を「差」と呼ぶかでも、よく使う順より高いか低いかが変わる", fontsize=13, y=1.0); fig.subplots_adjust(wspace=.08)
    save(fig, "a3080_gap_measures.png", SRC + "300語の文。点線はよく使う順の値。細い縦線は95%の幅", y=-.04)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
