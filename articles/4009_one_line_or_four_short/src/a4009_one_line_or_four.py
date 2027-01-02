"""4009 長さ1kmの線1本と、250mの線4本を離れた所に置くのとでは、横切る跡の数の晩ごとの振れは、それぞれ平均の何割なのか？（雪の足跡）

共通の場（縦横2km、10匹、一晩）で、同じ晩の同じ跡を、線の置き方だけ変えて数える。
振れ＝晩ごとの本数の標準偏差÷平均。幅は、500晩のまとまりを1つずつ抜いて出す。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 4009
N = 20_000                                      # 主な値の晩の数。刻み5mの確かめは半分
TURNS = (STRAIGHT, TURN, WINDING)
NAMES = {STRAIGHT: "ほぼまっすぐ（10度）", TURN: "共通の場（25度）", WINDING: "よく曲がる（60度）"}
COL = {STRAIGHT: GREEN, TURN: BLUE, WINDING: ORANGE}
KEY = {0: "0deg", STRAIGHT: "10deg", TURN: "25deg", WINDING: "60deg"}
SRC = f"出典：作成者が置いた架空の雪の原（乱数の種 {NO}）"
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v: f"{round_half_up(v, 1):.1f}"
SEED = [NO, 1]
again_seed = lambda j: [NO * 100 + j, 1]        # 作り直し


def few(nights, kw):
    return nights // 2 if kw.get("step") == 5 else nights


def write_csv(path, head, rows):
    assert len(set(head)) == len(head)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(out):
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def tally(fun, seed, nights=N, **kw):
    """まとまり（500晩）ごとに fun（（分子, 分母）の並び）を流した表"""
    return np.array([fun(w) for w in blocks(seed, few(nights, kw), **kw)], float)


def pct(tab, scale=100):
    """組ごとの [値, ±幅]"""
    return [[r4(scale * v) for v in ratio(tab[:, i])] for i in range(tab.shape[1])]


def span(rows):
    """作り直し5通りの、列ごとの [いちばん小さい値, いちばん大きい値]"""
    r = np.array(rows); return [[r4(a), r4(b)] for a, b in zip(r.min(0), r.max(0))]

# 線の置き方。（始まりの横, 縦, 長さ, 南北の線なら1）
PLACES = {"1km 1本": [(0, 0, 1000, 0)], "250m 4本（ななめにずらす）": [(q * 500, q * 500, 250, 0) for q in range(4)],
          "250m 4本（横に500mおき）": [(q * 500, 0, 250, 0) for q in range(4)], "250m 4本（縦に500mおき）": [(0, q * 500, 250, 0) for q in range(4)],
          "250m 4本（縦に50mおき）": [(0, q * 50, 250, 0) for q in range(4)], "250m 4本（東西2本と南北2本）": [(0, 0, 250, 0), (500, 500, 250, 1), (1000, 1000, 250, 0), (1500, 1500, 250, 1)],
          "100m 10本": [(q * 200, (q * 600) % 2000, 100, 0) for q in range(10)], "2km 1本": [(0, 0, 2000, 0)]}
ONE, FOUR = list(PLACES)[:2]
GAPS = (50, 100, 200, 300, 400, 500)            # 縦に並べた4本の間（m）
STACK = {f"縦に{g}mおき": [(0, q * g, 250, 0) for q in range(4)] for g in GAPS}


def tracks(w, place):
    """（晩, 動物）の跡の数"""
    return sum(table(crossings(w, ln, x, y, bool(u)), w) for x, y, ln, u in place)


def swing(seed, places, nights=N, **kw):
    """置き方ごとの、振れ（%）・幅・平均の本数・跡を付けた動物1匹あたりの跡・1匹で2本以上付けた割合（%）と、晩ごとの本数"""
    got = {k: [] for k in places}; an = {k: np.zeros(3) for k in places}
    for w in blocks(seed, few(nights, kw), **kw):
        for k, p in places.items():
            t = tracks(w, p); got[k].append(t.sum(1)); an[k] += [t.sum(), (t > 0).sum(), (t > 1).sum()]
    out = {}; sd = lambda c: 100 * c.std() / c.mean()
    for k in places:
        c = np.array(got[k], float); n = len(c); one = np.array([sd(np.delete(c, i, 0)) for i in range(n)])
        out[k] = {"swing_pct": r4(sd(c)), "raw_swing": sd(c), "half_width": r4(1.96 * np.sqrt((n - 1) / n * ((one - one.mean()) ** 2).sum())), "mean_tracks": r4(c.mean()),
                  "tracks_per_animal": r4(an[k][0] / an[k][1]), "two_or_more_pct": r4(100 * an[k][2] / an[k][1])}
        out[k, "raw"] = c.ravel().astype(int)
    return out


plain = lambda r: {k: {a: b for a, b in v.items() if a != "raw_swing"} for k, v in r.items() if isinstance(k, str)}
both = {k: PLACES[k] for k in (ONE, FOUR)}


def by_hand(seed, nights=500):
    """別の作りの照らし：1歩ずつ、原を写した枚数だけ線をずらし、線分の交わりを見る。食い違った（晩, 置き方）の数"""
    w = next(blocks(seed, nights)); bad = 0
    for k, p in both.items():
        fast = tracks(w, p).sum(1)
        for m in range(60):
            c = 0
            for a in range(ANIMALS):
                x, y = w["x"][m, a], w["y"][m, a]
                for x0, y0, ln, _ in p:
                    for i in range(-3, 4):
                        for j in range(-3, 4):
                            lx, ly = x0 + i * WIDE, y0 + j * WIDE
                            for s in np.nonzero((y[1:] >= ly) != (y[:-1] >= ly))[0]:
                                at = x[s] + (ly - y[s]) / (y[s + 1] - y[s]) * (x[s + 1] - x[s]); c += lx <= at < lx + ln
            bad += c != fast[m]
    return int(bad)


def main():
    res = {t: swing(SEED, {**PLACES, **STACK} if t else both, turn=t) for t in (0, *TURNS)}
    gap = {t: {k: v for k, v in plain(res[t]).items() if k in STACK} for t in TURNS}
    redo = {t: span([[plain(swing(again_seed(j), both, turn=t))[k]["swing_pct"] for k in both] for j in range(1, 6)]) for t in TURNS}
    steps = {st: {t: plain(swing(SEED, both, turn=t, step=st)) for t in TURNS} for st in (10, 5)}
    diff = {}
    for t in (0, STRAIGHT):                      # 差の向き：別の種10通り
        d = []
        for j in range(11, 21):
            v = swing(again_seed(j), both, turn=t); d.append(v[FOUR]["raw_swing"] - v[ONE]["raw_swing"])
        diff[t] = {"mean": r4(np.mean(d)), "half_width": r4(1.96 * np.std(d, ddof=1) / np.sqrt(10)), "min": r4(min(d)), "max": r4(max(d)), "four_larger": int(sum(x > 0 for x in d))}
    heads = {a: plain(swing(SEED, both, animals=a)) for a in (5, 20, 40)}
    dump({"main": {KEY[t]: {**{k: v for k, v in plain(r).items() if k in PLACES}, **({"redo_one_and_four": redo[t]} if t else {})} for t, r in res.items()}, "formula_scattered_tracks_pct": r4(100 / np.sqrt(tracks_by_formula())),
          "formula_mean_tracks": r4(tracks_by_formula()), "four_minus_one_10_seeds": {KEY[t]: v for t, v in diff.items()}, "step_m": {str(s): {KEY[t]: v for t, v in q.items()} for s, q in steps.items()},
          "stacked_gap": {KEY[t]: v for t, v in gap.items()}, "animals_25deg": heads, "by_hand_mismatch_of_120": by_hand(SEED)})
    write_csv(RES / "by_place.csv", ["歩き方", "線の置き方", "振れ（平均の%）", "幅（±）", "平均の本数", "跡を付けた動物1匹あたりの跡", "2本以上付けた動物の割合（%）"],
              [[NAMES.get(t, "まったく曲がらない（0度）"), k, *v.values()] for t, r in res.items() for k, v in plain(r).items() if k in PLACES])
    write_csv(RES / "stacked_gap.csv", ["4本の間（m）"] + [f"{NAMES[t]}の振れ（%）" for t in TURNS], [[g] + [gap[t][f"縦に{g}mおき"]["swing_pct"] for t in TURNS] for g in GAPS])
    write_csv(RES / "checks.csv", ["変えた決まり", "歩き方", "1km 1本の振れ（%）", "250m 4本の振れ（%）"],
              [[f"刻み{s}m", NAMES[t], v[ONE]["swing_pct"], v[FOUR]["swing_pct"]] for s, q in steps.items() for t, v in q.items()] + [[f"{a}匹", NAMES[TURN], v[ONE]["swing_pct"], v[FOUR]["swing_pct"]] for a, v in heads.items()])
    top = 16; hist = {(t, k): np.bincount(np.minimum(res[t][k, "raw"], top), minlength=top + 1) / N * 100 for t in TURNS for k in both}
    write_csv(DATA / "tracks_per_night.csv", ["跡の本数（16は16本以上）"] + [f"{NAMES[t]}・{k}（晩の%）" for t in TURNS for k in both], [[i] + [r4(hist[t, k][i]) for t in TURNS for k in both] for i in range(top + 1)])

    # 図1：一晩の跡と線
    w = next(blocks(SEED, 500)); c1, c4 = tracks(w, PLACES[ONE]), tracks(w, PLACES[FOUR]); n = int(np.nonzero((c1.sum(1) == 2) & (c4.sum(1) == 2))[0][0]); a = int(np.argmax(c1[n]))
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True)
    for ax, k in zip(axs, both):
        draw_night(ax, w, n, [PURPLE if i == a else GRAY for i in range(ANIMALS)], lw=1.4); first = True
        for x, y, ln, _ in PLACES[k]:
            ax.plot([x, x + ln], [y + 4, y + 4], color=INK, lw=4, solid_capstyle="butt", label="人が歩く線" if first else None); c = crossings(w, ln, x, y); q = c["night"] == n
            ax.scatter(c["at"][q] + x, np.full(q.sum(), y + 4), s=70, color=BROWN, zorder=5, clip_on=False, label="横切った所" if first else None); first = False
        ax.set_title(f"{k.split('（')[0]}：跡は{int(tracks(w, PLACES[k])[n].sum())}本"); ax.set_xticks(range(0, 2001, 500)); ax.set_yticks(range(0, 2001, 500))
    axs[1].set_ylabel(""); h, l = axs[1].get_legend_handles_labels(); h += [plt.Line2D([], [], color=PURPLE), plt.Line2D([], [], color=GRAY)]; l += ["注目する1匹の跡", "ほかの9匹の跡"]
    fig.tight_layout(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.05)); save(fig, f"a{NO}_night_map.png", SRC + f"。{n + 1}晩め（どちらの置き方でも跡が平均の約2.4本に近い2本だった、はじめの晩）。曲がり方25度", y=-.06)

    # 図2：振れ
    fig, ax = plt.subplots(figsize=(8.8, 5)); F = r4(100 / np.sqrt(tracks_by_formula()))
    for i, t in enumerate(TURNS):
        for j, k in enumerate(both):
            v = res[t][k]; ax.bar(i + (j - .5) * .38, v["swing_pct"], .35, color=COL[t] if j == 0 else "white", edgecolor=COL[t], hatch=None if j == 0 else "///", lw=1.5)
            ax.errorbar(i + (j - .5) * .38, v["swing_pct"], v["half_width"], color=INK, capsize=3, lw=1); ax.text(i + (j - .5) * .38, v["swing_pct"] + v["half_width"] + 1.5, f"{t1(v['swing_pct'])}%", ha="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=.4))
    ax.axhline(F, color=INK, ls=":", lw=1.5); ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[t] for t in TURNS]); ax.set_ylim(0, 155); ax.set_ylabel("晩ごとの振れ（平均に対する%）")
    h = [plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="///"), plt.Line2D([], [], color=INK, ls=":")]
    ax.legend(h, ["1kmの線1本", "250mの線4本（離して置く）", f"跡が1本ずつばらばらに付く時の式の値（{t1(F)}%）"], frameon=False, loc="upper left"); ax.set_title("線を4本に分けた時の振れは、曲がる動物では縮み、ほぼまっすぐでは差が見えない")
    save(fig, f"a{NO}_swing_bars.png", SRC + "。20,000晩ずつ。平均の本数はどれも約2.4本")

    # 図3：4本の間
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for t in TURNS:
        ax.plot(GAPS, [gap[t][f"縦に{g}mおき"]["swing_pct"] for g in GAPS], color=COL[t], marker="o", lw=2.4, label=f"{NAMES[t]}・4本"); ax.axhline(res[t][ONE]["swing_pct"], color=COL[t], ls="--", lw=1.4, label=f"{NAMES[t]}・1km 1本")
    ax.set_xticks(GAPS); ax.set_ylim(0, 200); ax.set_xlabel("縦に並べた250mの線4本の間（m）"); ax.set_ylabel("晩ごとの振れ（平均に対する%）"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=9.5); ax.set_title("4本を近くに並べると、1本より振れが大きい")
    save(fig, f"a{NO}_gap.png", SRC + "。20,000晩ずつ。破線は1kmの線1本", y=-.12)


if __name__ == "__main__":
    t0 = time.time(); main(); print("秒", round(time.time() - t0, 1), "（計算の時間", round(time.process_time(), 1), "）")
