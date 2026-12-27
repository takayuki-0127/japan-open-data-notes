"""3846 12枚覚える人と6枚の人、8枚の人と6枚の人が2人で遊ぶと、多く覚える人が勝つのは何%ずつか？（札合わせ）

2人とも同じ札を見て、それぞれ直前のM枚を覚える。組を取った人は続けてめくる。始める人は遊びごとに入れかえる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import play, ALL, mean_band, share_band, save, RES, DATA, ORANGE, GRAY, INK, LIGHT, PURPLE
from tools import FADE, check_field, duel, span, outside, wcsv, plain

SEED = 3846
GAMES = {"12_6": (12, 6), "8_6": (8, 6)}
SRC = "出典：作成者が置いた架空の絵札（記事3846。乱数の種 3846）"


def run(p, seed=SEED, **k):
    return play(p, seed=seed, **k)


def main():
    out = {"field_check": check_field()}
    raw = {g: run(p) for g, p in GAMES.items()}
    out["main"] = {g: duel(r) for g, r in raw.items()}
    out["remake"] = {}
    for g, p in GAMES.items():
        rs = [duel(run(p, SEED * 100 + j)) for j in range(1, 6)]
        out["remake"][g] = {k: {"range": span([r[k][0] for r in rs]), "main_is": outside(out["main"][g][k][0], span([r[k][0] for r in rs]))}
                            for k in ("win_more_pct", "tie_pct", "win_less_pct", "win_tie_half_pct", "pairs_more", "gap")}
    print(out["main"], out["remake"], flush=True)

    # ---- 組の数 ----
    out["by_pairs"] = {}
    for n in (6, 10, 15, 20, 30, 40):
        out["by_pairs"][f"pairs{n}"] = {g: (out["main"][g] if n == 20 else duel(run(p, pairs=n))) for g, p in GAMES.items()}
        print(n, {g: [round(v[k][0], 2) for k in ("win_more_pct", "tie_pct", "win_less_pct")] for g, v in out["by_pairs"][f"pairs{n}"].items()}, flush=True)
    out["by_pairs_remake"] = {}
    for n in (10, 40):
        for g, p in GAMES.items():
            rs = [duel(run(p, SEED * 100 + j, pairs=n)) for j in (1, 2, 3)]
            out["by_pairs_remake"][f"pairs{n}_{g}"] = {k: span([r[k][0] for r in rs]) for k in ("win_more_pct", "pairs_more")}

    # ---- 覚える枚数の組み合わせ ----
    combos = [(7, 6), (10, 6), (16, 6), (ALL, 6), (6, 3), (24, 12), (12, 10)]
    nm = lambda m: "全部" if m == ALL else f"{m}枚"
    out["combos"] = {f"{nm(a)}対{nm(b)}": duel(run((a, b))) for a, b in combos}
    print("combos", flush=True)

    # ---- 始める人・決まり ----
    out["starter"] = {}
    for g, r in raw.items():
        d = r["score"][:, 0] - r["score"][:, 1]
        out["starter"][g] = {lab: {"win_more_pct": list(share_band(d[r["first"] == w] > 0)), "pairs_more": list(mean_band(r["score"][r["first"] == w, 0]))}
                             for w, lab in ((0, "多く覚える人が始める"), (1, "6枚の人が始める"))}
    out["rules"] = {}
    for name, k in (("1枚目をめくった時に覚える", dict(enter="at once")), ("分かった組を後回しにする", dict(hold=True)), ("2枚目に2人とも覚えている札をめくる", dict(second="seen"))):
        out["rules"][name] = {g: duel(run(p, **k)) for g, p in GAMES.items()}
    out["rules"]["割合で忘れる2人"] = {g: duel(run((ALL, ALL), fade=(FADE[p[0]], FADE[p[1]]))) for g, p in GAMES.items()}
    out["solo_hands"] = {f"m{m}": {"keep": list(mean_band(run((m,))["hands"])), "fade": list(mean_band(run((ALL,), fade=FADE[m])["hands"])), "fade_pct_per_hand": 100 * FADE[m]} for m in (6, 8, 12)}
    print(out["rules"], out["solo_hands"], flush=True)

    # ---- 1枚ずつ動かす別の作り ----
    out["plain"] = {}
    for g, p in GAMES.items():
        s = plain(p, 6000, SEED)["score"]; d = s[:, 0] - s[:, 1]
        a, b = list(share_band(d > 0)), list(mean_band(s[:, 0])); m = out["main"][g]
        out["plain"][g] = {"win_more_pct": a, "pairs_more": b, "inside": bool(a[1] <= m["win_more_pct"][0] <= a[2] and b[1] <= m["pairs_more"][0] <= b[2])}
    print(out["plain"], flush=True)

    json.dump(out, open(RES / "a3846_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    row = lambda v: {"win_more_pct": v["win_more_pct"][0], "win_band_low": v["win_more_pct"][1], "win_band_high": v["win_more_pct"][2], "tie_pct": v["tie_pct"][0],
                     "win_less_pct": v["win_less_pct"][0], "pairs_more": v["pairs_more"][0], "pairs_less": v["pairs_less"][0], "gap_sd": v["gap_sd"]}
    lab = {"12_6": "12枚対6枚", "8_6": "8枚対6枚"}
    wcsv(RES / "by_pairs.csv", [{"pairs": int(n[5:]), "who": lab[g], **row(v)} for n, d in out["by_pairs"].items() for g, v in d.items()])
    wcsv(RES / "combos.csv", [{"who": k, **row(v)} for k, v in [("12枚対6枚", out["main"]["12_6"]), ("8枚対6枚", out["main"]["8_6"])] + list(out["combos"].items())])
    ds = {g: r["score"][:, 0] - r["score"][:, 1] for g, r in raw.items()}
    ks = range(-20, 21, 2)
    wcsv(DATA / "gap_counts.csv", [{"gap_pairs": k, **{f"games_{g}": int(np.sum(d == k)) for g, d in ds.items()}} for k in ks])

    # ---- 図 ----
    def stack(ax, labels, vals):
        y = np.arange(len(labels))[::-1]
        a, t, b = (np.array([v[k][0] for v in vals]) for k in ("win_more_pct", "tie_pct", "win_less_pct"))
        ax.barh(y, a, color=PURPLE, label="多く覚える人の勝ち"); ax.barh(y, t, left=a, color=GRAY, label="引き分け"); ax.barh(y, b, left=a + t, color=ORANGE, label="少なく覚える人の勝ち")
        for i, v in zip(y, a):
            ax.text(2, i, f"{v:.1f}%", ha="left", va="center", color="white", fontsize=9.5)
        ax.axvline(50, color=INK, lw=.8, ls=":"); ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 100); ax.set_xlabel("遊びの回の割合（%）")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, g in zip(axes, GAMES):
        stack(ax, [n[5:] + "組" for n in out["by_pairs"]], [d[g] for d in out["by_pairs"].values()]); ax.set_title(lab[g])
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.07)); fig.suptitle("組の数で、多く覚える人の勝つ割合は大きく動く", y=1.12); fig.tight_layout()
    save(fig, "a3846_by_pairs.png", SRC + "。20,000回ずつ")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, sharey=True)
    for ax, g in zip(axes, GAMES):
        d = ds[g]; v = [100 * np.mean(d == k) for k in ks]
        ax.bar(list(ks), v, 1.7, color=LIGHT); ax.axvline(0, color=INK, lw=1); m = out["main"][g]
        ax.axvline(m["gap"][0], color=INK, ls=":", lw=1.6)
        ax.set_title(f"{lab[g]}（点線は平均 {m['gap'][0]:.2f}組）", fontsize=12); ax.set_ylabel("回の割合（%）")
        ax.text(-20, max(v) * .8, f"6枚の人の勝ち {m['win_less_pct'][0]:.1f}%\n引き分け {m['tie_pct'][0]:.1f}%", fontsize=9.5, va="top")
    axes[1].set_xlabel("取った組の差（多く覚える人−6枚の人）"); fig.tight_layout()
    save(fig, "a3846_gap.png", SRC + "。20組、20,000回ずつ")

    fig, ax = plt.subplots(figsize=(8.6, 4.8)); z = {"12枚対6枚": out["main"]["12_6"], "8枚対6枚": out["main"]["8_6"], **out["combos"]}
    od = ["7枚対6枚", "8枚対6枚", "10枚対6枚", "12枚対6枚", "16枚対6枚", "全部対6枚", "6枚対3枚", "24枚対12枚", "12枚対10枚"]
    stack(ax, od, [z[k] for k in od]); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, 1.1), fontsize=9.5); ax.set_title("覚える枚数の組み合わせと勝つ割合（20組）", pad=26)
    save(fig, "a3846_combos.png", SRC + "。20,000回ずつ")


if __name__ == "__main__":
    main()
