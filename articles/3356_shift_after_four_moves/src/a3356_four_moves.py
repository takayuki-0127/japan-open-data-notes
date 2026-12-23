"""3356 1回の移動ごとに着く場所が縦横0.2ずつずれ、直さずに4回続けると、0.5より近い2人がいる2列は、1回の後の4倍に増えるのか、何倍なのか？（隊形の移り変わり）

ずれは縦・横それぞれ、平均0・標準偏差0.2の左右対称の山の形で、人ごと・回ごとに関係なく決まる（共通の場の種3345から分けた乱数）。
k 回目までのずれを足した立ち位置で2列を組み、0.5より近い2人がいる2列の割合を数える。途中の道は見ない。
"""
import json
import numpy as np
from common import (circle, grid, two_rows, wedge, mean_band, ratio_band, round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED,
                    MOVES, PEOPLE, NEAR, RES, DATA, save, plt, LIGHT, GRAY, INK)

SRC = "出典：作成者が置いた架空の場（記事3356。乱数の種 3345）"
SHIFT = .2; ROWS = two_rows()


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def shifts(seed=FIELD_SEED):
    """1回ごとのずれ［回×移り変わり×人×2］"""
    return SHIFT * np.random.default_rng([seed, 5]).standard_normal((4, MOVES, PEOPLE, 2))


def tight(shape, c):
    """形 shape にずれ c を足したとき、NEAR より近い2人がいるか［回×移り変わり］（1か0）"""
    i, j = np.triu_indices(PEOPLE, 1)
    return np.array([(np.sqrt(((shape[i] + x[:, i] - shape[j] - x[:, j]) ** 2).sum(-1)) < NEAR).any(1) for x in c]) * 1.


def size(c):
    return np.sqrt((c ** 2).sum(-1))


def pct(b):
    return [100 * v for v in b]


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = shifts(); c = z.cumsum(0); D = size(c); f = D.mean(2); g = tight(ROWS, c); h = tight(ROWS, z)
    out["shift_size"] = [{"after": k + 1, "formula": float(SHIFT * np.sqrt(np.pi / 2 * (k + 1))), "counted": mean_band(f[k])} for k in range(4)]
    out["shift_size_times"] = {"formula": 2., "counted": ratio_band(f[3], f[0])}
    out["person_nearer_after4_pct"] = 100 * float((D[3] < D[0]).mean())
    by = []
    for k in range(4):
        a, b = pct(mean_band(g[k])), pct(mean_band(h[k])); by.append({"after": k + 1, "left_pct": a[0], "left_low": a[1], "left_high": a[2], "fixed_pct": b[0], "fixed_low": b[1], "fixed_high": b[2]})
    out["by_move"] = by; wcsv(DATA / "by_move.csv", by); out["main_times"] = ratio_band(g[3], g[0])
    out["both_1_and_4_pct"] = 100 * float((g[0] * g[3]).mean())
    re = []
    for s in range(FIELD_SEED * 100 + 1, FIELD_SEED * 100 + 6):
        q = tight(ROWS, shifts(s).cumsum(0)[[0, 3]]); re.append({"seed": s, "after1_pct": 100 * float(q[0].mean()), "after4_pct": 100 * float(q[1].mean()), "times": float(q[1].mean() / q[0].mean())})
    out["remake"] = re; out["remake_range"] = {k: [min(r[k] for r in re), max(r[k] for r in re)] for k in ("after1_pct", "after4_pct", "times")}
    cs = []

    def add(nm, shape, c, times=True):
        q = tight(shape, c[[0, 3]]); a, b = pct(mean_band(q[0])), pct(mean_band(q[1])); r = ratio_band(q[1], q[0]) if times else ("", "", "")
        cs.append({"case": nm, "after1_pct": a[0], "after1_low": a[1], "after1_high": a[2], "after4_pct": b[0], "after4_low": b[1], "after4_high": b[2], "times": r[0], "times_low": r[1], "times_high": r[2]})
    wide = lambda w: np.stack([5 + (ROWS[:, 0] - 5) * w / 1.2, ROWS[:, 1]], 1)
    add("2列・間1.2・ずれ0.2", ROWS, c); add("くさび形・ずれ0.2", wedge(), c); add("2列・間1・ずれ0.2", wide(1.), c); add("2列・間1.2・ずれ0.3", ROWS, c * 1.5)
    add("2列・毎回同じ向きにずれる", ROWS, z[0] * np.arange(1, 5)[:, None, None, None])
    add("2列・間1.2・ずれ0.15", ROWS, c * .75, False); add("円（間1.56）・ずれ0.2", circle(), c, False); add("格子（間2）・ずれ0.2", grid(), c, False)
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    kp = []
    for rho in (0., .5, .9, 1.):          # 毎回、前のずれのうち rho だけ残す
        y = z[0]
        for k in range(1, 4):
            y = rho * y + z[k]
        q = tight(ROWS, y[None])[0]; kp.append({"fixed_share": round(1 - rho, 1), "size_times_formula": float(np.sqrt(sum(rho ** (2 * k) for k in range(4)))), "size_times": float(size(y).mean() / f[0].mean()), "after4_pct": 100 * float(q.mean())})
    out["fix_part"] = kp; wcsv(RES / "fix_part.csv", kp)
    with open(RES / "a3356_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    # ---- 図1：1通り目の2列 ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1)); i, j = np.triu_indices(16, 1)
    for ax, k in ((axs[0], 0), (axs[1], 3)):
        P = ROWS + c[k, 0]; d = np.sqrt(((P[i] - P[j]) ** 2).sum(-1)); n = int((d < NEAR).sum())
        ax.scatter(P[:, 0], P[:, 1], s=130, fc=LIGHT, ec=INK, zorder=3)
        for a, b in zip(P, ROWS):
            ax.plot([b[0], a[0]], [b[1], a[1]], color=INK, lw=1, zorder=2)
        ax.scatter(ROWS[:, 0], ROWS[:, 1], s=16, marker="s", color=INK, zorder=4)
        ax.set_aspect("equal"); ax.set_xlim(-.2, 10.2); ax.set_ylim(2.6, 7.4); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{k + 1}回の後（いちばん近い2人の間 {lab(d.min())}）", fontsize=12)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(INK)
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=INK, ms=4, label="決めた場所"), plt.Line2D([], [], marker="o", ls="", mfc=LIGHT, mec=INK, ms=11, label="立った場所（線は決めた場所からのずれ）")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .0))
    save(fig, "a3356_sample.png", SRC + "。2列（間1.2）、直さずに続けた1通り目。舞台の真ん中の帯だけを描いた")

    # ---- 図2：回ごとの割合とずれの大きさ ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"wspace": .25}); x = np.arange(4)
    for v, k, st, n in ((-.2, "left", {"fc": LIGHT, "ec": INK}, "直さずに続ける"), (.2, "fixed", {"fc": "white", "ec": INK}, "毎回直す")):
        y = [r[k + "_pct"] for r in by]; ax.bar(x + v, y, .38, label=n, **st); ax.errorbar(x + v, y, [[r[k + "_pct"] - r[k + "_low"] for r in by], [r[k + "_high"] - r[k + "_pct"] for r in by]], fmt="none", color=INK, lw=1, capsize=3)
        for a, b, r in zip(x + v, y, by):
            ax.text(a, r[k + "_high"] + 1, lab(b), ha="center", fontsize=9.5, zorder=5, bbox={"fc": "white", "ec": "none", "pad": .5})
    ax.axhline(4 * by[0]["left_pct"], color=INK, ls=":", lw=1.2, zorder=0, label=f"1回の後の4倍（{lab(4 * by[0]['left_pct'])}%）"); ax.set_ylim(0, 66); ax.legend(frameon=False, loc="upper left"); ax.set_ylabel("0.5より近い2人がいる2列の割合（%）"); ax.set_title("間1.2の2列では、4倍より多く増える", fontsize=12)
    y = [r["formula"] for r in out["shift_size"]]; bx.bar(x, y, .5, color=GRAY)
    for a, b in zip(x, y):
        bx.text(a, b + .01, f"{lab(b, 3)}\n（{lab(b / y[0], 3)}倍）", ha="center", fontsize=9.5)
    bx.set_ylim(0, .62); bx.set_ylabel("1人のずれの大きさの平均（式の値）"); bx.set_title("ずれの大きさは、式どおり4回で2倍", fontsize=12)
    for q in (ax, bx):
        q.set_xticks(x); q.set_xticklabels([f"{k + 1}回の後" for k in range(4)])
    save(fig, "a3356_by_move.png", SRC + "。2列（間1.2）、1回のずれは縦横0.2ずつ、10,000通り。黒い線は幅")

    # ---- 図3：置き方を変える ----
    v = [r for r in cs if r["times"] != ""]; fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for i_, r in enumerate(v):
        ax.barh(i_, r["times"], .6, fc=LIGHT, ec=INK); ax.plot([r["times_low"], r["times_high"]], [i_, i_], color=INK, lw=1.6)
        ax.text(max(r["times_high"], 4) + .25, i_, f"{lab(r['times'])}倍（{lab(r['after1_pct'])}%→{lab(r['after4_pct'])}%）", va="center", fontsize=10)
    ax.axvline(4, color=INK, ls=":", lw=1.3, label="4倍"); ax.legend(frameon=False, loc="center right"); ax.set_yticks(range(len(v))); ax.set_yticklabels([r["case"] for r in v]); ax.invert_yaxis()
    ax.set_xlim(0, max(r["times_high"] for r in v) * 1.45); ax.set_xlabel("4回の後の割合は、1回の後の何倍か（1回の後→4回の後）"); ax.set_title("間やずれの置き方しだいで、4倍より大きくも小さくもなる")
    save(fig, "a3356_cases.png", SRC + "。0.5より近い2人がいる並びの割合。10,000通り。黒い線は幅")


if __name__ == "__main__":
    main()
