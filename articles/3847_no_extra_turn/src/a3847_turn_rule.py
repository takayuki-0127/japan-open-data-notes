"""3847 組を取った人が続けてめくれる決まりをやめて1手ずつ交代にすると、12枚覚える人と6枚の人の差は何組縮み、勝つ割合は何ポイント下がるのか？（札合わせ）

同じ並べ方の札を、続けてめくる決まりと1手ずつ交代の決まりで遊ばせて比べる。始める人は遊びごとに入れかえる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import play, ALL, mean_band, share_band, round_half_up, save, RES, DATA, ORANGE, GRAY, INK, LIGHT, PURPLE
from tools import FADE, check_field, duel, span, outside, wcsv, plain

SEED = 3847
SRC = "出典：作成者が置いた架空の絵札（記事3847。乱数の種 3847）"


def pair(p=(12, 6), seed=SEED, keep_raw=False, **k):
    """続ける決まりと1手ずつ交代の決まりで遊び、差の縮みと、勝つ割合の下がりを出す（2つの決まりは別々の遊びとして幅を出す）"""
    r = [play(p, seed=seed, again=a, **k) for a in (True, False)]; a, b = duel(r[0]), duel(r[1])
    def fall(key):
        x, y = a[key], b[key]; d = x[0] - y[0]; e = float(np.hypot(x[2] - x[0], y[2] - y[0])); return [d, d - e, d + e]
    o = {"again": a, "alternate": b, "gap_shrink": fall("gap"), "win_drop_pt": fall("win_more_pct"), "win_tie_half_drop_pt": fall("win_tie_half_pct"),
         "less_win_drop_pt": fall("win_less_pct"), "tie_rise_pt": [-fall("tie_pct")[i] for i in (0, 2, 1)]}
    return (o, r) if keep_raw else o


def brief(o):
    return {k: round(v[0], 3) for k, v in (("gap", o["again"]["gap"]), ("gap2", o["alternate"]["gap"]), ("win", o["again"]["win_more_pct"]), ("win2", o["alternate"]["win_more_pct"]), ("tie", o["again"]["tie_pct"]), ("tie2", o["alternate"]["tie_pct"]), ("shrink", o["gap_shrink"]), ("drop", o["win_drop_pt"]), ("half", o["win_tie_half_drop_pt"]))}


KEYS = ("gap_shrink", "win_drop_pt", "win_tie_half_drop_pt", "tie_rise_pt", "less_win_drop_pt")


def ranges(rs):
    o = {k: span([r[k][0] for r in rs]) for k in KEYS}
    for w in ("again", "alternate"):
        for k in ("gap", "win_more_pct", "tie_pct", "win_less_pct"):
            o[f"{w}_{k}"] = span([r[w][k][0] for r in rs])
    return o


def main():
    out = {"field_check": check_field()}
    out["main"], raw = pair(keep_raw=True)
    out["remake"] = ranges([pair(seed=SEED * 100 + j) for j in range(1, 6)])
    val = lambda k: out["main"][k][0] if k in KEYS else out["main"][k.split("_", 1)[0]][k.split("_", 1)[1]][0]
    out["remake_main_is"] = {k: outside(val(k), v) for k, v in out["remake"].items()}
    print(brief(out["main"]), out["remake"], out["remake_main_is"], flush=True)

    # ---- 組の数 ----
    out["by_pairs"] = {}
    for n in (10, 15, 20, 30, 40):
        out["by_pairs"][f"pairs{n}"] = out["main"] if n == 20 else pair(pairs=n); print(n, brief(out["by_pairs"][f"pairs{n}"]), flush=True)
    out["by_pairs_remake"] = {f"pairs{n}": ranges([pair(seed=SEED * 100 + j, pairs=n) for j in (1, 2, 3)]) for n in (10, 40)}

    # ---- 取る順・覚える枚数・決まり ----
    out["order"] = {"新しい組から取る": pair(order="new"), "古い組から取る": pair(order="old")}
    out["order_again_same"] = all(np.array_equal(raw[0]["score"], play((12, 6), seed=SEED, order=o)["score"]) for o in ("new", "old"))
    nm = lambda m: "全部" if m == ALL else f"{m}枚"
    out["combos"] = {f"{nm(a)}対{nm(b)}": pair((a, b)) for a, b in ((8, 6), (ALL, 6), (ALL, 12), (6, 6))}
    out["rules"] = {"1枚目をめくった時に覚える": pair(enter="at once"), "分かった組を後回しにする": pair(hold=True), "2枚目に2人とも覚えている札をめくる": pair(second="seen"),
                    "割合で忘れる2人": pair((ALL, ALL), fade=(FADE[12], FADE[6]))}
    for d in ("order", "combos", "rules"):
        print(d, {k: brief(v) for k, v in out[d].items()}, flush=True)

    # ---- 1枚ずつ動かす別の作り ----
    out["plain"] = {}
    for w, a in (("again", True), ("alternate", False)):
        s = plain((12, 6), 6000, SEED, again=a)["score"]; d = s[:, 0] - s[:, 1]
        x, y = list(share_band(d > 0)), list(mean_band(d)); m = out["main"][w]
        out["plain"][w] = {"win_more_pct": x, "gap": y, "inside": bool(x[1] <= m["win_more_pct"][0] <= x[2] and y[1] <= m["gap"][0] <= y[2])}
    print(out["plain"], flush=True)

    json.dump(out, open(RES / "a3847_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def row(o):
        z = {}
        for w, t in (("again", "again"), ("alternate", "alternate")):
            z.update({f"{t}_gap": o[w]["gap"][0], f"{t}_win_more_pct": o[w]["win_more_pct"][0], f"{t}_tie_pct": o[w]["tie_pct"][0], f"{t}_win_less_pct": o[w]["win_less_pct"][0], f"{t}_gap_sd": o[w]["gap_sd"]})
        for k in ("gap_shrink", "win_drop_pt", "win_tie_half_drop_pt"):
            z.update({k: o[k][0], k + "_low": o[k][1], k + "_high": o[k][2]})
        return z
    wcsv(RES / "by_pairs.csv", [{"pairs": int(n[5:]), **row(o)} for n, o in out["by_pairs"].items()])
    wcsv(RES / "changed.csv", [{"setting": k, **row(o)} for d in ("order", "combos", "rules") for k, o in out[d].items()])
    ks = range(-20, 21, 2); ds = [r["score"][:, 0] - r["score"][:, 1] for r in raw]
    wcsv(DATA / "gap_counts.csv", [{"gap_pairs": k, "games_again": int(np.sum(ds[0] == k)), "games_alternate": int(np.sum(ds[1] == k))} for k in ks])

    # ---- 図1：組の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); ns = [n[5:] + "組" for n in out["by_pairs"]]; x = np.arange(len(ns)); L = list(out["by_pairs"].values())
    for i, (w, t) in enumerate((("again", "続けてめくる"), ("alternate", "1手ずつ交代"))):
        v = np.array([o[w]["win_more_pct"][0] for o in L]); s = np.array([o[w]["tie_pct"][0] for o in L]); p = x + (i - .5) * .4
        axes[0].bar(p, v, .37, facecolor=PURPLE if i == 0 else "white", edgecolor=PURPLE, lw=1.6, label=f"12枚の人の勝ち（{t}）")
        axes[0].bar(p, s, .37, bottom=v, facecolor=GRAY if i == 0 else "white", edgecolor=GRAY, lw=1.2, hatch=None if i == 0 else "///", label=f"引き分け（{t}）")
        for a, b in zip(p, v):
            axes[0].text(a, b - 2, f"{b:.1f}", ha="center", va="top", fontsize=8, color="white" if i == 0 else INK)
        g = [o[w]["gap"][0] for o in L]; axes[1].bar(p, g, .37, facecolor=PURPLE if i == 0 else "white", edgecolor=PURPLE, lw=1.6, label=t)
        for a, b in zip(p, g):
            axes[1].text(a, b + .3, f"{b:.1f}", ha="center", fontsize=8.5)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(ns)
    axes[0].set_ylim(0, 128); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("遊びの回の割合（%）"); axes[0].legend(frameon=False, ncol=2, fontsize=7.8, loc="upper right", columnspacing=.9, handlelength=1.5); axes[0].set_title("勝つ割合")
    axes[1].set_ylabel("12枚の人−6枚の人（組）"); axes[1].legend(frameon=False, loc="upper left"); axes[1].set_title("取る組の差の平均"); fig.tight_layout()
    save(fig, "a3847_by_pairs.png", SRC + "。20,000回ずつ")

    # ---- 図2：差の分布 ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, sharey=True)
    for ax, d, w, t in zip(axes, ds, ("again", "alternate"), ("続けてめくる", "1手ずつ交代")):
        m = out["main"][w]; ax.bar(list(ks), [100 * np.mean(d == k) for k in ks], 1.7, color=LIGHT); ax.axvline(0, color=INK, lw=1); ax.axvline(m["gap"][0], color=INK, ls=":", lw=1.6)
        ax.set_title(f"{t}（点線は平均 {m['gap'][0]:.2f}組、散らばり {m['gap_sd']:.2f}組）", fontsize=12); ax.set_ylabel("回の割合（%）")
        ax.text(-20, 21, f"6枚の人の勝ち {m['win_less_pct'][0]:.1f}%\n引き分け {m['tie_pct'][0]:.1f}%\n12枚の人の勝ち {m['win_more_pct'][0]:.1f}%", fontsize=9.5, va="top")
    axes[1].set_xlabel("取った組の差（12枚の人−6枚の人）"); fig.tight_layout()
    save(fig, "a3847_gap.png", SRC + "。20組、20,000回ずつ。散らばりは標準偏差")

    # ---- 図3：勝ちの数え方 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (k, c, t) in enumerate((("win_drop_pt", PURPLE, "勝ちだけを数える"), ("win_tie_half_drop_pt", GRAY, "引き分けを半分の勝ちに数える"))):
        v = np.array([o[k] for o in L]); p = x + (i - .5) * .38
        ax.bar(p, v[:, 0], .35, color=c, label=t); ax.errorbar(p, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, lw=1, capsize=3)
        for a, b in zip(p, v):
            ax.text(a, max(b[2], 0) + .4, f"{round_half_up(round(b[0], 6), 2):.2f}", ha="center", fontsize=9)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_xticklabels(ns); ax.set_ylabel("勝つ割合の下がり（ポイント）"); ax.set_ylim(-1, 21); ax.legend(frameon=False)
    ax.set_title("1手ずつ交代にしたときの、12枚の人の勝つ割合の下がり"); save(fig, "a3847_win_drop.png", SRC + "。20,000回ずつ、黒い線は幅")


if __name__ == "__main__":
    main()
