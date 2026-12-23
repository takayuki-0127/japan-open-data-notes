"""3454 目録を5,000曲から20,000曲に4倍にすると、同じ数の曲まで絞るのに要る音は4倍になるのか、何音増えるだけなのか？（旋律の探し方）

共通の場（場の種3453）を使う。残る曲の平均が20曲以下になる最初の音の数を、目録の大きさと書き方と偏りで比べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(v):
    """印（回ごと）の割合（%）と幅。幅は0〜100%で止める"""
    m, lo, hi = mean_band(v)
    return [100 * m, max(100 * lo, 0.0), min(100 * hi, 100.0)]


def times(a, b):
    """平均どうしの比（a÷b）と幅"""
    return list(boot_band(lambda x, y: x / y, a, b))


def lab(x, nd):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


WAYS = (("three", "3通り", THREE, tuple(range(9, 21)), BLUE), ("width", "音の幅", WIDTH, tuple(range(5, 14)), ORANGE))
GOALS = (100, 20, 10)


def need(m, goal):
    """残る曲の平均 m{音の数} が goal 以下になる最初の音の数と、前の音との間を対数でつないだ音の数"""
    ks = sorted(m)
    for a, b in zip(ks, ks[1:]):
        if m[a] > goal >= m[b]:
            return int(b), float(a + np.log(m[a] / goal) / np.log(m[a] / m[b]))
    raise ValueError("線をまたがない")


def left(songs, who, at, way, notes, size):
    """目録の大きさ size で、音の数ごとの残る曲の数（回ごと）。500曲の目録では、選ぶ曲もその中に入れる"""
    return {n: find(songs[:size], sing(songs, who % size, at, n), way, None)[0] for n in notes}


def gaps(m, small, big, goals=GOALS):
    """線ごとに、要る音の数と増える音"""
    r = {}
    for g in goals:
        p, q = need(m[small], g), need(m[big], g)
        r[str(g)] = {"notes": [p[0], q[0]], "joined": [p[1], q[1]], "more_notes": q[0] - p[0], "more_joined": q[1] - p[1]}
    return r


def main():
    out = checked(); out["by_bias"] = {}; rows = []; data = []
    for nm, b in BIAS:
        s, w, a, _ = make_field(bias=b); g = {}
        for k, _, way, notes, _ in WAYS:
            L = {z: left(s, w, a, way, notes, z) for z in ((500, SONGS, SONGS_MAX) if b == MAIN else (SONGS, SONGS_MAX))}
            m = {z: {n: float(v.mean()) for n, v in q.items()} for z, q in L.items()}
            f = {z: {n: float(expect_left(sing(s, w, a, n), way, z, bias=b).mean()) for n in notes} for z in (SONGS, SONGS_MAX)}
            r = {"left": {str(z): {str(n): list(mean_band(v)) for n, v in q.items()} for z, q in L.items()}, "formula": {str(z): {str(n): v for n, v in q.items()} for z, q in f.items()},
                 "need": gaps(m, SONGS, SONGS_MAX), "need_formula": gaps(f, SONGS, SONGS_MAX), "same_notes_times": {str(n): times(L[SONGS_MAX][n], L[SONGS][n]) for n in notes}}
            n = r["need"]["20"]["notes"][0]; cut = m[SONGS][n - 1] / m[SONGS][n]
            r["one_note_cut"] = cut; r["more_by_cut"] = float(np.log(SONGS_MAX / SONGS) / np.log(cut))
            if b == MAIN:
                r["need_500_to_5000"] = gaps(m, 500, SONGS, (20,))
                data += [{"way": k, "songs": z, "notes": n, "left_mean": v} for z, q in m.items() for n, v in q.items()]
            g[k] = r
            rows += [{"bias": b, "way": k, "goal": t, "notes_5000": v["notes"][0], "notes_20000": v["notes"][1], "more_notes": v["more_notes"], "joined_5000": v["joined"][0], "joined_20000": v["joined"][1], "more_joined": v["more_joined"]} for t, v in r["need"].items()]
        out["by_bias"][nm] = g
    out["naive"] = {"four_times_notes": {k: 4 * out["by_bias"]["主"][k]["need"]["20"]["notes"][0] for k in ("three", "width")}, "halving_steps": 2, "three_equal_steps": float(np.log(4) / np.log(3))}
    out["remake"] = []
    for z in REMAKES:
        s, w, a, _ = make_field(z); r = {"seed": z}
        for (k, _, way, _, _), span in zip(WAYS, (range(11, 18), range(6, 11))):      # 線をまたぐ所だけを数える
            m = {c: {n: float(v.mean()) for n, v in left(s, w, a, way, span, c).items()} for c in (SONGS, SONGS_MAX)}; r[k] = gaps(m, SONGS, SONGS_MAX)
        out["remake"].append(r)
    dump(out, "a3454_main.json"); write(RES / "a3454_need.csv", rows); write(DATA / "a3454_left.csv", data)
    M = out["by_bias"]["主"]

    # 図1：音の数と残る曲（目録2つ）
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, (k, l, _, notes, c) in zip(axs, WAYS):
        for z, ls, mk in ((SONGS_MAX, "--", "s"), (SONGS, "-", "o")):
            ax.plot(notes, [M[k]["left"][str(z)][str(n)][0] for n in notes], ls + mk, color=c, ms=5, label=f"目録{z:,}曲：数えた値")
            ax.plot(notes, [M[k]["formula"][str(z)][str(n)] for n in notes], "_", color=INK, ms=11, mew=1.3, zorder=5, label="割合の表から出した式の値" if z == SONGS else None)
        ax.axhline(20, color=INK, ls=":", lw=1); ax.text(notes[-1] + .3, 21.5, "20曲", ha="right", fontsize=9.5)
        p, q = M[k]["need"]["20"]["notes"]
        for n, z in ((p, SONGS), (q, SONGS_MAX)):
            y = M[k]["left"][str(z)][str(n)][0]; ax.plot(n, y, "o", ms=15, mfc="none", mec=INK, mew=1.3)
        ax.set_yscale("log"); ax.set_yticks((1, 10, 100, 1000, 10000), ["1", "10", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_ylim(.8, 20000); ax.set_xticks(notes)
        ax.set(title=f"{l}の書き方：{p}音 → {q}音", xlabel="続けて口ずさんだ音の数"); ax.legend(frameon=False, fontsize=9)
    axs[0].set_ylabel("残る曲の平均（曲、対数の目盛り）"); fig.suptitle("主の偏りでは、目録を4倍にしても、20曲以下に絞るのに要る音は1〜2音増えるだけ", fontsize=13); fig.tight_layout()
    save(fig, "a3454_left_by_notes.png", SRC + "。4,000回の平均、主の偏り。大きい丸は、平均が初めて20曲以下になる音の数")

    # 図2：増える音（偏りと線の置き方）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (k, l, _, _, c) in zip(axs, WAYS):
        for j, (g, mk) in enumerate(zip(GOALS, ("o", "s", "^"))):
            v = [out["by_bias"][nm][k]["need"][str(g)] for nm, _ in BIAS]; x = np.arange(3) + (j - 1) * .24
            ax.plot(x, [q["more_joined"] for q in v], mk, color=c, ms=8, mfc=c if j == 1 else "white", mew=1.6, label=f"平均{g}曲以下まで")
            for u, q in zip(x, v): ax.text(u, q["more_joined"] + .1, f"{q['more_notes']}音", ha="center", fontsize=9.5)
        ax.set_xticks(range(3), ["弱い偏り", "主の偏り", "強い偏り"]); ax.set(title=f"{l}の書き方", ylim=(0, 2.6)); ax.legend(frameon=False, fontsize=9, loc="lower right")
    axs[0].set_ylabel("増える音（間を対数でつないだ値）"); fig.suptitle("増える音は、偏りと線の置き方で0〜2音に分かれる（点の上の字は、整数の音で数えた増え）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3454_more_notes.png", SRC + "。目録5,000曲から20,000曲。4,000回の平均")

    # 図3：同じ音の数で、残る曲は何倍か
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for k, l, _, notes, c in WAYS:
        v = [M[k]["same_notes_times"][str(n)] for n in notes]; ax.plot(notes, [q[0] for q in v], "-" + ("o" if k == "three" else "s"), color=c, label=f"{l}の書き方")
        for n, q in zip(notes, v): edge(ax, n, q)
    ax.axhline(4, color=INK, ls=":", lw=1); ax.text(20.2, 4.06, "4倍", ha="right", fontsize=9.5); ax.axhline(1, color=INK, ls=":", lw=1); ax.text(20.2, .8, "1倍（本当の1曲だけが残る）", ha="right", fontsize=9.5)
    ax.set_xticks(range(5, 21)); ax.set(ylim=(0, 4.5), xlabel="続けて口ずさんだ音の数", ylabel="残る曲の平均が何倍か（20,000曲÷5,000曲）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("少ない音では残る曲も4倍、1曲に近づくと1倍へ寄る"); save(fig, "a3454_same_notes.png", SRC + "。4,000回の平均どうしの比、主の偏り。細い線は95%の幅")


if __name__ == "__main__":
    main()
