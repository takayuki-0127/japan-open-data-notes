"""3840 1枚目の相手が分からないとき、2枚目に見たことのある札をめくる人と、まだ見ていない札をめくる人が2人で遊ぶと、20組の遊びと10組の遊びで、勝つ割合は何ポイント違うのか？（札合わせ）

2人の取った組を数え、「見た札の人が勝つ割合−新しい札の人が勝つ割合」を出す。勝つ＝取った組が多い。
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (ALL, DATA, RES, save, exact_all, mean_band, share_band, round_half_up, play,
                    BLUE, GREEN, GRAY, INK)
from tools import field_part, low_high, name_of, write_csv, write_json, one_by_one

SEED = 3840
SRC = "出典：作成者が置いた架空の場（乱数の種 3840）"
FIRST = ("見た札の人が始める", "新しい札の人が始める")
BOTH = ("seen", "new")          # 1人目＝2枚目に見た札をめくる人、2人目＝まだ見ていない札をめくる人
r1 = lambda v, d=1: f"{round_half_up(v, d):,.{d}f}"


def count(score):
    d = score[:, 0] - score[:, 1]; g = mean_band(np.sign(d))
    return {"gap": [100 * v for v in g], "seen_wins": share_band(d > 0), "new_wins": share_band(d < 0), "tie": share_band(d == 0), "pairs_gap": mean_band(d)}


def duel(m=ALL, pairs=20, runs=20_000, seed=SEED, **k):
    return play((m, m), seed=seed, pairs=pairs, runs=runs, second=BOTH, **k)


def flat(name, pairs, c, runs):
    row = {"置き方": name, "組の数": pairs, "回数": runs, "勝つ割合の差（ポイント）": c["gap"][0], "差の幅の下": c["gap"][1], "差の幅の上": c["gap"][2],
           "見た札の人の勝ち（%）": c["seen_wins"][0], "新しい札の人の勝ち（%）": c["new_wins"][0], "引き分け（%）": c["tie"][0], "取る組の差": c["pairs_gap"][0]}
    print(row, flush=True)
    return row


def main():
    out = {"field_check": field_part()}

    # 主な値（50,000回）と作り直し5通り
    D = {n: duel(pairs=n, runs=50_000) for n in (20, 10)}
    out["main"] = {n: count(D[n]["score"]) for n in D}
    A = {n: [duel(pairs=n, runs=50_000, seed=SEED * 100 + j) for j in range(1, 6)] for n in D}
    out["remake"] = {n: low_high([count(r["score"])["gap"][0] for r in A[n]], out["main"][n]["gap"][0]) for n in D}
    print(out["main"], out["remake"], flush=True)

    # 覚える枚数を変える（2人とも同じ枚数）
    by = []
    for m in (3, 4, 5, 6, 8, 10, 12, ALL):
        for n in (20, 10): by.append(flat(name_of(m), n, count(duel(m, n)["score"]), 20_000))
    write_csv(RES / "by_memory.csv", by); out["by_memory"] = by

    # 組の数を変える（2人とも全部覚える）
    sz = [flat("全部", n, count(duel(pairs=n)["score"]), 20_000) for n in (6, 8, 10, 12, 14, 16, 18, 20, 24, 30, 40)]
    write_csv(DATA / "by_pairs.csv", sz); out["by_pairs"] = sz

    # 決まりを1つ変える（2人とも全部覚える）
    var = []
    for name, k in (("主な場", {}), ("分かった組を後回し", dict(hold=True)), ("組を取っても続けてめくれない", dict(again=False)), ("1枚目をすぐ覚える", dict(enter="at once"))):
        for n in (20, 10): var.append(flat(name, n, count(duel(pairs=n, **k)["score"]), 20_000))
    write_csv(RES / "settings.csv", var); out["settings"] = var

    # 逆になる例の作り直し3通り
    out["remake_reversed"] = {name: {n: low_high([count(duel(pairs=n, seed=SEED * 100 + j, **k)["score"])["gap"][0] for j in (1, 2, 3)], count(duel(pairs=n, **k)["score"])["gap"][0]) for n in (20, 10)}
                              for name, k in (("3枚", dict(m=3)), ("5枚", dict(m=5)), ("6枚", dict(m=6)), ("後回し", dict(hold=True)))}
    out["remake_by_pairs"] = {n: low_high([count(duel(pairs=n, seed=SEED * 100 + j)["score"])["gap"][0] for j in (1, 2, 3)], next(r for r in sz if r["組の数"] == n)["勝つ割合の差（ポイント）"]) for n in (6, 8, 12, 16)}
    print(out["remake_reversed"], out["remake_by_pairs"], flush=True)

    # 始める人ごと（50,000回を半分ずつ）
    out["by_first"] = {n: {w: count(D[n]["score"][D[n]["first"] == i]) for i, w in enumerate(FIRST)} for n in D}
    out["remake_by_first"] = {n: {w: low_high([count(r["score"][r["first"] == i])["gap"][0] for r in A[n]], out["by_first"][n][w]["gap"][0]) for i, w in enumerate(FIRST)} for n in D}
    # 始める人ごと。主な値と作り直し5通りを合わせた30万回（片方ずつ15万回）
    out["together_by_first"] = {n: {w: count(np.concatenate([r["score"][r["first"] == i] for r in [D[n]] + A[n]])) for i, w in enumerate(FIRST)} for n in D}

    # 手数：1人ずつ・2人とも同じめくり方・1人で遊ぶ
    H = {}
    for n in (20, 10):
        one = {s: play((ALL,), seed=SEED, pairs=n, second=s) for s in ("new", "seen")}; two = {s: play((ALL, ALL), seed=SEED, pairs=n, second=s) for s in ("new", "seen")}
        H[n] = {"2人とも新しい札": mean_band(two["new"]["hands"]), "1人ずつ": mean_band(D[n]["hands"][:20_000]), "2人とも見た札": mean_band(two["seen"]["hands"]),
                "1人で遊ぶのと同じ値": all(np.array_equal(one[s]["hands"], two[s]["hands"]) for s in one), "式（全部覚える人が新しい札をめくる）": exact_all(n)[0]}
    out["hands"] = H; print(out["by_first"], out["remake_by_first"], H, flush=True)

    o = {}
    for name, m, n in (("全部・20組", ALL, 20), ("全部・10組", ALL, 10), ("3枚・20組", 3, 20)):
        o[name] = count(one_by_one(m, n, BOTH, 10_000, SEED)[1])
    out["other_program"] = {**o, "runs": 10_000}; print(o)
    write_json("a3840_main.json", out)

    # 図1：勝つ割合
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for y, n in ((1, 20), (0, 10)):
        c = out["main"][n]; left = 0
        for key, col, tc in (("seen_wins", GREEN, "white"), ("tie", GRAY, INK), ("new_wins", BLUE, "white")):
            v = c[key][0]; ax.barh(y, v, left=left, color=col, height=.5); ax.text(left + v / 2, y, f"{r1(v)}%", ha="center", va="center", color=tc, fontsize=10.5); left += v
        ax.text(50, y + .33, f"差 {r1(c['gap'][0])}ポイント（作り直し5通り {r1(out['remake'][n]['min'])}〜{r1(out['remake'][n]['max'])}）", ha="center", fontsize=10)
    for col, lab in ((GREEN, "見たことのある札をめくる人の勝ち"), (GRAY, "引き分け"), (BLUE, "まだ見ていない札をめくる人の勝ち")): ax.barh(0, 0, color=col, label=lab)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["20組", "10組"]); ax.set_xlim(0, 100); ax.set_ylim(-.4, 1.6); ax.set_xlabel("回の割合（%）")
    ax.set_title("2枚目の選び方が違う2人の勝ち（2人とも全部覚える場）"); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16), columnspacing=1.2, handlelength=1.3)
    save(fig, "a3840_wins.png", SRC, y=-.1)

    def bars(ax, x, rows, labels):
        g = np.array([r["勝つ割合の差（ポイント）"] for r in rows]); e = [[r["勝つ割合の差（ポイント）"] - r["差の幅の下"] for r in rows], [r["差の幅の上"] - r["勝つ割合の差（ポイント）"] for r in rows]]
        ax.bar(x, g, color=[GREEN if v > 0 else BLUE for v in g], width=.62); ax.errorbar(x, g, yerr=e, fmt="none", ecolor=INK, lw=1, capsize=3)
        for p, v, u in zip(x, g, e[1]): ax.text(p, v + (u + .8) * np.sign(v), f"{'+' if v > 0 else '−'}{r1(abs(v))}", ha="center", va="bottom" if v > 0 else "top", fontsize=8.5)
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)

    def key(ax, loc):
        ax.bar(0, 0, color=GREEN, label="見た札の人の勝ちが多い"); ax.bar(0, 0, color=BLUE, label="新しい札の人の勝ちが多い"); ax.legend(frameon=False, fontsize=9, loc=loc)

    # 図2：覚える枚数ごと
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True)
    for ax, n in zip(axes, (20, 10)):
        rs = [r for r in by if r["組の数"] == n]; bars(ax, np.arange(len(rs)), rs, [r["置き方"] for r in rs]); ax.set_title(f"{n}組の遊び", fontsize=12); ax.set_xlabel("2人の覚える枚数")
    axes[0].set_ylim(-29, 29); axes[0].set_ylabel("見た札の人の勝ち−新しい札の人の勝ち（ポイント）", fontsize=9.5); key(axes[1], "lower right")
    fig.suptitle("2人の覚える枚数を変えたときの差（20,000回。線は幅）", y=1.0, fontsize=13)
    save(fig, "a3840_by_memory.png", SRC)

    # 図3：組の数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); bars(ax, np.arange(len(sz)), sz, [str(r["組の数"]) for r in sz]); key(ax, "upper left")
    ax.set_ylim(-12, 30); ax.set_xlabel("組の数"); ax.set_ylabel("見た札の人の勝ち−新しい札の人の勝ち（ポイント）", fontsize=9.5)
    ax.set_title("組の数を変えたときの差（2人とも全部覚える場、20,000回。線は幅）", fontsize=12.5)
    save(fig, "a3840_by_pairs.png", SRC)

    # 図4：後回しの決まり
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); rs = [r for r in var if r["置き方"] != "1枚目をすぐ覚える"]; bars(ax, np.array([0, 1, 2.6, 3.6, 5.2, 6.2]), rs, [f"{r['組の数']}組" for r in rs])
    for x, s in ((.5, "主な場\n（分かった組はすぐ取る）"), (3.1, "分かった組を\n後回しにする"), (5.7, "組を取っても\n続けてめくれない")): ax.text(x, 36, s, ha="center", va="center", fontsize=9.5)
    ax.set_ylim(-16, 40); ax.set_ylabel("見た札の人の勝ち−新しい札の人の勝ち（ポイント）", fontsize=9.5); key(ax, "lower right")
    ax.set_title("取り方・番の決まりを変えたときの差（2人とも全部覚える場）", fontsize=12.5)
    save(fig, "a3840_rules.png", SRC)


if __name__ == "__main__":
    main()
