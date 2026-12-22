"""2971 詰んだ遊び方では、何枚目の扉を開けたところで、あとからどう開けても出口へ行けなくなったのか、その平均は何枚目なのか？（鍵と扉）

でたらめに扉を開ける遊ぶ人が詰んだ分だけを集め、もう出口に着けなくなった所と、開ける扉がなくなった所が何枚目かを数える。
割合は扉の組み合わせをたどってそのまま足すので、遊ばせるための乱数は使わない。
"""
import json
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 2961）。部屋20・扉8・鍵8"
M = 40_000
SEEDS = (296_101, 296_102, 296_103)


def pc(b, s=100):
    """幅つきの値 (平均, 下, 上) を s 倍する"""
    return [float(x) * s for x in b]


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    return dict(expected=FIELD_EXPECTED, got=got, all_equal=got == FIELD_EXPECTED)


def field(play=False, **k):
    """面を作り、全部の開け方を調べる。最後の値は「面」の印"""
    L = make_levels(**k); R = solve(L, False, play)
    return L, R, usable(L, R)


def turn(R, t):
    """詰む面 t の、遊ぶ人が詰んだ分のまとめ。面を1つの単位にして幅を付ける"""
    l, e = R["lost"][t], R["end"][t]; a = np.arange(l.shape[1]); s = l.sum(1)
    each = (l * a).sum(1) / s                                   # 面ごとの平均（どの面も同じ重みで見るとき）
    return dict(n_trap=int(t.sum()), lost=pc(sum_ratio_band((l * a).sum(1), s), 1), end=pc(sum_ratio_band((e * a).sum(1), e.sum(1)), 1),
                gap=pc(sum_ratio_band((e * a).sum(1) - (l * a).sum(1), s), 1), same=pc(sum_ratio_band(R["same"][t], s)),
                first=pc(sum_ratio_band(l[:, 1], s)), equal_weight=pc(mean_band(each), 1), stuck_play_pct=pc(mean_band(s)))


def by_door(R, t):
    l, e = R["lost"][t], R["end"][t]; s = l.sum(1); rows = []
    for k in range(1, l.shape[1]):
        x, y = pc(sum_ratio_band(l[:, k], s)), pc(sum_ratio_band(e[:, k], s))
        rows.append(dict(door=k, lost_pct=x[0], lost_low=x[1], lost_high=x[2], end_pct=y[0], end_low=y[1], end_high=y[2]))
    return rows


def flat(r):
    o = {}
    for k, v in r.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def main():
    out = dict(field_check=check())
    L, R, u = field(play=True); t = u & R["trap"]
    out["main"] = turn(R, t); out["main"].update(n_use=int(u.sum()), end_at_0=float(R["end"][t][:, 0].sum()))
    out["by_door"] = by_door(R, t); base = dict(name="主な場", levels=LEVELS, **turn(R, t)); del L, R
    # ---- 置き方を変える ----
    var = [base]
    for name, k in (("2色", dict(colors=2)), ("4色", dict(colors=4)), ("鍵9本", dict(keys=9)), ("鍵10本", dict(keys=10)), ("手前に置く決まり", dict(place="front")),
                    ("扉10・鍵10", dict(doors=10, keys=10, n=10_000)), ("出口でたらめ", dict(exit_rule="any")), ("輪2本", dict(loops=2)),
                    ("部屋15", dict(rooms=15)), ("部屋30", dict(rooms=30)), ("扉6・鍵6", dict(doors=6, keys=6)), ("扉7・鍵7", dict(doors=7, keys=7))):
        k = {"n": M, **k}; L, S, v = field(play=True, **k); var.append(dict(name=name, levels=k["n"], **turn(S, v & S["trap"]))); del L, S
    out["variants"] = var
    # ---- 種を変える ----
    out["other_seeds"] = []
    for sd in SEEDS:
        for c in (1, 4):
            L, S, v = field(play=True, seed=sd, n=M, colors=c); out["other_seeds"].append(dict(seed=sd, colors=c, levels=M, **turn(S, v & S["trap"]))); del L, S
    with open(RES / "a2971_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", [flat(r) for r in var]); wcsv(RES / "other_seeds.csv", [flat(r) for r in out["other_seeds"]])
    wcsv(DATA / "by_door.csv", out["by_door"])

    # ---- 図1：何枚目か ----
    rows = out["by_door"]; x = np.arange(1, len(rows) + 1); w = .43
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    for dx, key, c, lb in ((-w / 2, "lost", C_TRAP, "もう出口に着けなくなった扉"), (w / 2, "end", C_END, "開ける扉がなくなった扉")):
        v = [r[key + "_pct"] for r in rows]; ax.bar(x + dx, v, w, color=c, label=lb)
        for a, b in zip(x, v):
            if b > 0:
                ax.text(a + dx, b + .5, f"{round_half_up(b, 1)}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}枚目" for k in x]); ax.set_ylim(0, 32); ax.set_ylabel("詰んだ遊び方のうちの割合（%）"); ax.legend(frameon=False)
    ax.set_title(f"平均は{round_half_up(out['main']['lost'][0], 2)}枚目でも、いちばん多いのは1枚目")
    save(fig, "a2971_which_door.png", SRC + "、輪のない面", y=-0.03)
    # ---- 図2：色の数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); w = .4; cs = [var[0], var[1], var[2]]; x = np.arange(3)
    for dx, key, c, lb in ((-w / 2, "lost", C_TRAP, "もう出口に着けなくなった扉"), (w / 2, "end", C_END, "開ける扉がなくなった扉")):
        b = [r[key] for r in cs]; v = [q[0] for q in b]
        ax.bar(x + dx, v, w, color=c, label=lb); ax.errorbar(x + dx, v, yerr=[[q[0] - q[1] for q in b], [q[2] - q[0] for q in b]], fmt="none", ecolor=INK, capsize=3, lw=1)
        for a, q in zip(x, b):
            ax.text(a + dx, q[2] + .07, f"{round_half_up(q[0], 2)}枚目", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n（同時は{round_half_up(r['same'][0], 1)}%）" for n, r in zip(("1色（主な場）", "2色", "4色"), cs)])
    ax.set_ylim(0, 4.9); ax.set_ylabel("平均で何枚目か"); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    ax.set_title("色が多いと、手遅れになってから扉がなくなるまでが長い")
    save(fig, "a2971_colors_gap.png", "出典：作成者が置いた架空の場（乱数の種 2961）。黒い線は散らばりの幅、同時＝手遅れと同時に開ける扉もなくなった割合。輪のない面", y=-0.07)
    # ---- 図3：置き方ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 5.2)); y = np.arange(len(var))[::-1]
    ax.hlines(y, [r["lost"][0] for r in var], [r["end"][0] for r in var], color=GRAY, lw=1.5, zorder=1)
    ax.plot([r["end"][0] for r in var], y, "s", color=C_END, ms=9, label="開ける扉がなくなった扉"); ax.plot([r["lost"][0] for r in var], y, "o", color=C_TRAP, ms=8, label="もう出口に着けなくなった扉")
    for r, b in zip(var, y):
        ax.text(r["lost"][0] - .1, b, f"{round_half_up(r['lost'][0], 2)}", ha="right", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in var]); ax.set_xlim(0, 5); ax.set_ylim(-.7, len(var) + .6); ax.set_xlabel("平均で何枚目か（数字は、もう出口に着けなくなった扉）")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10); ax.set_title("どの置き方でも、平均は2〜4枚目")
    save(fig, "a2971_by_setting.png", "出典：作成者が置いた架空の場（乱数の種 2961）。主な場のほかは40,000枚（扉10・鍵10は10,000枚）。「輪2本」のほかは輪のない面", y=-0.01)
    print("一致", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
