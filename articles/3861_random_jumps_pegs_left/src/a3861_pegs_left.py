"""記事3861：角を空けた15の穴の盤で、でたらめに動かし続けたときに残る駒の数を数え上げる"""
import csv, json
from common import *

NO = 3861
SRC = "出典：作成者が置いた架空の盤（全部の局面の数え上げ"
RULE = {"even": "でたらめ（手を同じ割合）", "piece": "動ける駒を同じ割合で選ぶ", "most": "手の多い手を選ぶ",
        "least": "手の少ない手を選ぶ", "centre": "真ん中に近い穴へ動く"}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def summary(p):
    """残る駒の数の割合 p［0〜15個］から、平均・1個・3個以下・散らばり"""
    k = np.arange(len(p)); m = float(p @ k)
    return {"mean_left": m, "one_pct": float(p[1] * 100), "three_or_less_pct": float(p[:4].sum() * 100),
            "sd": float(np.sqrt(p @ k ** 2 - m ** 2)), "pct_1_to_10": (p[1:11] * 100).tolist()}


def step_forward(bd, start):
    """別の数え方：始めの盤から1手ずつ前へ進め、止まった盤の割合を残る駒の数ごとに足す"""
    out = np.zeros(bd.n + 1); now = {start: 1.0}
    while now:
        nxt = {}
        for s, p in now.items():
            js = np.flatnonzero(can_jump(bd, [s])[0])
            if not len(js):
                out[s.bit_count()] += p
            for j in js:
                t = s ^ int(bd.look[j]); nxt[t] = nxt.get(t, 0.0) + p / len(js)
        now = nxt
    return out


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); corner = bd.start(STARTS["角"])
    tab = {r: left_table(bd, r) for r in RULE}
    p = tab["even"][corner]; out["main"] = summary(p); out["main"]["mode_left"] = int(p.argmax())
    out["forward_same"] = bool(np.allclose(step_forward(bd, corner), p, rtol=0, atol=1e-12))

    # 道を1本ずつ同じ重みで割る（読み違い）
    w = route_table(bd)[corner]; q = w / w.sum()
    out["routes"] = {"count_1_to_10": [int(x) for x in w[1:11]], "total": int(w.sum()), **summary(q)}

    # 決まりを変える
    out["rules"] = {RULE[r]: summary(tab[r][corner]) for r in RULE}
    out["starts"] = {n: summary(tab["even"][bd.start(h)]) for n, h in STARTS.items()}

    # 遊んで照らす
    out["play"] = []
    for seed in [NO] + [NO * 100 + i for i in range(1, 6)]:
        x = pegs(play(bd, np.full(PLAYS, corner), [seed, 0])); m, lo, hi = mean_band(x)
        out["play"].append({"seed": seed, "mean_left": m, "low": lo, "high": hi, "three_or_less_pct": float((x <= 3).mean() * 100),
                            "one_pct": float((x == 1).mean() * 100)})
    out["play_bands"] = {"bands": len(out["play"]), "count_value_outside": sum(not d["low"] <= out["main"]["mean_left"] <= d["high"] for d in out["play"])}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "left_share.csv", ["残る駒の数", "跳んだ回数", "でたらめに遊んだ割合_%", "道の数", "道の数の割合_%"],
         [[k, 14 - k, float(p[k] * 100), int(w[k]), float(q[k] * 100)] for k in range(1, 11)])
    wcsv(RES / "other_rules.csv", ["変えたもの", "残る駒の平均", "3個以下_%", "1個_%"],
         [[n, d["mean_left"], d["three_or_less_pct"], d["one_pct"]] for n, d in list(out["rules"].items()) + [(f"始めの空き：{a}", b) for a, b in out["starts"].items()]])
    wcsv(DATA / "play_check.csv", ["乱数の種", "残る駒の平均", "平均の幅の下", "平均の幅の上", "3個以下_%", "1個_%"],
         [[d["seed"], d["mean_left"], d["low"], d["high"], d["three_or_less_pct"], d["one_pct"]] for d in out["play"]])

    # 図1：盤と、残る駒の数の割合
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1, 1.9])
    draw_board(a, bd, corner, INK, number=True, size=330); a.set_title("始めの盤（角の穴0を空ける）", fontsize=11.5)
    k = np.arange(1, 9); b.bar(k, p[1:9] * 100, color=BLUE, width=0.7)
    for i in k:
        b.text(i, p[i] * 100 + 0.8, f"{round_half_up(p[i] * 100, 2):.2f}%", ha="center", fontsize=9)
    m = out["main"]["mean_left"]; b.plot([m, m], [0, 46.5], color="white", lw=1.2, ls="--"); b.plot([m, m], [50.8, 57.5], color=INK, lw=1.2, ls="--"); b.text(m - 0.08, 53.5, f"平均 {round_half_up(m, 2):.2f}個", ha="right", fontsize=10)
    b.set(xlabel="動けなくなったときに残る駒の数（個）", ylabel="でたらめに遊んだときの割合（%）", ylim=(0, 58), xticks=k)
    b.set_title("いちばん多いのは4個、3個以下は3割ほど", fontsize=11.5); fig.tight_layout()
    save(fig, f"a{NO}_left_share.png", SRC + f"。記事{NO}）")

    # 図2：遊んで出会う割合と、道の数の割合
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(k - 0.2, p[1:9] * 100, 0.38, color=BLUE, label=f"でたらめに遊んで出会う割合（平均{round_half_up(m, 2):.2f}個）")
    ax.bar(k + 0.2, q[1:9] * 100, 0.38, color=GRAY, label=f"道の数の割合（平均{round_half_up(out['routes']['mean_left'], 2):.2f}個）")
    for i in k:
        for x, v in ((i - 0.2, p[i]), (i + 0.2, q[i])):
            ax.text(x, v * 100 + 0.8, f"{round_half_up(v * 100, 1):.1f}", ha="center", fontsize=8)
    ax.set(xlabel="動けなくなったときに残る駒の数（個）", ylabel="割合（%）", xticks=k, ylim=(0, 72)); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("道を1本ずつ同じ重みで割ると、少なく残る側へ寄る")
    save(fig, f"a{NO}_routes_vs_play.png", SRC + f"。記事{NO}）")

    # 図3：手の選び方と始めの空きを変える
    names = list(out["rules"].items()) + [(f"始めの空きを{n}に", d) for n, d in out["starts"].items() if n != "角"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); y = np.arange(len(names))[::-1]
    for ax, key, lab, top, unit in ((axes[0], "mean_left", "残る駒の平均（個）", 5.6, "個"), (axes[1], "three_or_less_pct", "3個以下で終わる割合（%）", 118, "%")):
        v = [d[key] for _, d in names]; ax.barh(y, v, color=[BLUE] + [GRAY] * (len(v) - 1), height=0.62)
        for i, x in zip(y, v):
            ax.text(x + top * 0.012, i, f"{round_half_up(x, 2):.2f}{unit}", va="center", fontsize=9)
        ax.set(xlabel=lab, xlim=(0, top)); ax.set_yticks(y, [n for n, _ in names], fontsize=9.5)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="主な置き方（角・でたらめ）"), Patch(color=GRAY, label="1つだけ変えた置き方")], frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.36))
    fig.suptitle("値をいちばん動かすのは、手の選び方", y=0.99, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_other_rules.png", SRC + f"。記事{NO}）")
    print(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
