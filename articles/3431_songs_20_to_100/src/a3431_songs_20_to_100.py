"""3431 直前の3音を見る決まりで、手本を20曲から100曲に5倍にすると、手本と同じ8音の続きは5分の1に減るのか、何分の1なのか？（自動の旋律）

共通の場（場の種3429）を使う。手本の数だけを5〜100曲に替える。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(342901 + i for i in range(5))
COLOR = {2: BLUE, 3: ORANGE, 4: GREEN}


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


def pct(t):
    """割合の組（値・幅の下・幅の上）を%にする。幅の下は0で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), 100 * t[2]]


def pts(t):
    return [100 * x for x in t]


def hit(hand, mel, run=RUN):
    """組ごとの、手本と同じ続きの数と、続きの数"""
    return per_set(*same_run(hand, mel, run))


def by_set(v):
    """旋律ごとの印［組×本］の割合（%）と幅。組を単位にする"""
    return pct(mean_band(np.asarray(v, float).reshape(len(v), -1).mean(1)))


def times(a, b, c, d):
    """（a÷b）は（c÷d）の何倍か"""
    return list(boot_band(lambda p, q, r, s: (p / q) / (r / s), a, b, c, d))


def edge(ax, x, t, **k):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5, **k)


NS = (5, 10, 20, 40, 100)


def by_songs(hand, other, u, k, ns=NS):
    """手本の数ごとに、手本と同じ割合・見ていない手本との割合・引いた残り"""
    a, c, r = {}, {}, {}
    for n in ns:
        m = grow(hand[:, :n], u, k); a[n], c[n] = hit(hand[:, :n], m), hit(other[:, :n], m)
        r[str(n)] = {"same_pct": pct(ratio_band(*a[n])), "unseen_pct": pct(ratio_band(*c[n])), "rest_points": pts(gap_band(*a[n], *c[n]))}
    r["times_20_over_100"] = times(*a[20], *a[100]); r["unseen_times_100_over_20"] = times(*c[100], *c[20])
    r["rest_times_20_over_100"] = list(boot_band(lambda p, q, s, t, e, f, g, i: (p / q - s / t) / (e / f - g / i), *a[20], *c[20], *a[100], *c[100]))
    return r, a, c


def main():
    out = checked(); f = make_field(); out["main"] = {}; data = []
    for k in (3, 2, 4):
        out["main"][str(k)], a, c = by_songs(*f, k)
        if k == 3:
            data = [{"set": s + 1, "songs": n, "same_runs": int(a[n][0][s]), "same_runs_unseen": int(c[n][0][s]), "runs": int(a[n][1][s])} for n in NS for s in range(SETS)]
    del f
    out["bias"] = {nm: {str(k): by_songs(*make_field(bias=b), k)[0] for k in (3, 2)} for nm, b in (BIAS[0], BIAS[2])}
    out["remake"] = [{"seed": q, **by_songs(*make_field(q), 3, (20, 100))[0]} for q in REMAKES]
    dump(out, "a3431_main.json")
    three = {"弱い": out["bias"]["弱い"]["3"], "主": out["main"]["3"], "強い": out["bias"]["強い"]["3"]}
    sets = [(nm, 3, three[nm]) for nm in three] + [("主", k, out["main"][str(k)]) for k in (2, 4)] + [(nm, 2, out["bias"][nm]["2"]) for nm in ("弱い", "強い")]
    write(RES / "a3431_by_songs.csv", [{"bias": nm, "look_back": k, "songs": n, **{q: v[str(n)][q][0] for q in ("same_pct", "unseen_pct", "rest_points")}} for nm, k, v in sets for n in NS])
    write(DATA / "a3431_sets.csv", data)

    # 図1
    x = np.arange(5); fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.6), sharey=True)
    for ax, (nm, v) in zip(axs, three.items()):
        g = lambda q: [v[str(n)][q][0] for n in NS]; ax.plot(x, g("same_pct"), "-o", color=ORANGE, label="手本と同じ"); ax.plot(x, g("unseen_pct"), "-D", color=GRAY, ms=5, label="見ていない手本と同じ（偶然）")
        ax.plot(x, g("rest_points"), "--o", color=ORANGE, mfc="white", lw=1, label="引いた残り（ポイント）")
        for n, i in ((20, 2), (100, 4)): t = v[str(n)]["same_pct"][0]; ax.text(i + .1, t + 2, f"{round_half_up(t, 1)}%", fontsize=10, ha="left" if i == 2 else "center")
        ax.set_xticks(x, NS); ax.set_xlabel("手本の曲の数"); t = v["times_20_over_100"][0]; ax.set_title(f"偏り：{nm}（20曲は100曲の{round_half_up(t, 2)}倍）", fontsize=11); ax.set_ylim(0, 60); ax.set_xlim(-.3, 4.45)
    axs[0].set_ylabel("同じ8音の続きの割合（%）"); axs[2].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("20曲から100曲へ：弱い偏りと主では減り、強い偏りでは増える", fontsize=13); fig.tight_layout(); save(fig, "a3431_by_songs.png", SRC + "。直前の3音を見る。弱い偏りでは「手本と同じ」と「引いた残り」がほぼ重なる。横軸の曲の数は等しい間隔ではない")

    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); rows = [("弱い偏り・3音", three["弱い"], 3), ("弱い偏り・2音", out["bias"]["弱い"]["2"], 2), ("主の偏り・3音", three["主"], 3), ("主の偏り・4音", out["main"]["4"], 4), ("主の偏り・2音", out["main"]["2"], 2), ("強い偏り・3音", three["強い"], 3), ("強い偏り・2音", out["bias"]["強い"]["2"], 2)]
    y = np.arange(len(rows))[::-1]; ax.axvline(1, color=INK, ls=":", lw=1.2); ax.axvline(5, color=INK, ls=":", lw=1.2); ax.text(1.04, len(rows) - .45, "1倍：変わらない", fontsize=9); ax.text(5.05, len(rows) - .45, "5倍：5分の1", fontsize=9)
    for b, (nm, v, k) in zip(y, rows):
        t = v["times_20_over_100"]; ax.hlines(b, t[1], t[2], color=INK, lw=1.3); ax.plot(t[0], b, "o", color=COLOR[k], ms=8); ax.text(t[2] + .1, b, f"{round_half_up(t[0], 2)}倍", va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks(y, [q[0] for q in rows]); ax.set(xlabel="手本20曲のときの割合は、100曲のときの何倍か（1より左は、増やすと増える）", xlim=(0, 7), ylim=(-.6, len(rows) - .1))
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COLOR[k], ms=8) for k in (2, 3, 4)], labels=["直前の2音", "直前の3音", "直前の4音"], frameon=False, fontsize=9, loc="center right")
    ax.set_title("手本を5倍にしたときの向きは、偏りと見る音の数で変わる"); save(fig, "a3431_times.png", SRC + "。細い線は95%の幅。手本と同じ8音の続きの割合で比べた")

    # 図3
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, k, top in zip(axs, (2, 4), (6, 90)):
        v = out["main"][str(k)]; ax.plot(x, [v[str(n)]["same_pct"][0] for n in NS], "-o", color=COLOR[k], label=f"手本と同じ（直前の{k}音）"); ax.plot(x, [v[str(n)]["unseen_pct"][0] for n in NS], "-D", color=GRAY, ms=5, label="見ていない手本と同じ（偶然）")
        for i, n in enumerate(NS): t = v[str(n)]["same_pct"][0]; ax.text(i, t + top * .035, f"{round_half_up(t, 1)}", fontsize=9, ha="right" if (k, n) == (2, 40) else "left")
        ax.set_xticks(x, NS); ax.set(xlabel="手本の曲の数", ylim=(0, top), xlim=(-.3, 4.45), title=f"直前の{k}音を見る"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axs[0].set_ylabel("同じ8音の続きの割合（%）"); fig.suptitle("2音では20曲より多くすると増え、4音では減り続ける（縦の目盛りは左右で違う）", fontsize=13); fig.tight_layout(); save(fig, "a3431_look_2_4.png", SRC + "。主の偏り。横軸の曲の数は等しい間隔ではない")


if __name__ == "__main__":
    main()
