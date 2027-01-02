"""4010 囲いを出入りする足跡から中の動物の増減を数えるとき、歩いた向きを1割読み違えるのと、跡を1割見落とすのとでは、どちらが何匹多く外れるのか？（雪の足跡）

一辺1kmの四角い線を人が一周し、線を越えた跡の向きを見て、中の増減＝入る跡−出る跡 と見込む。
本当の増減との差の大きさ（外れ）を晩ごとに出して平均する。読み違いも見落としも、跡1本ごとに同じ割合で起きる。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 4010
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

MISS = [q / 100 for q in (*range(5, 35, 5), *range(30, 50), *range(50, 101, 5))]; MISS = sorted(set(MISS))
FLIP = [q / 100 for q in range(1, 26)]
P1, P2 = (.1, 0), (0, .1)


def count(seed, pairs, nights=N, side=1000.0, **kw):
    """pairs は（向きの読み違い, 見落とし）の並び。組ごとに、外れの平均［幅］・合わない晩（%）・増えた減ったが逆の晩（%）・ずれの平均"""
    rng, r2 = np.random.default_rng(seed), np.random.default_rng([*seed, 9]); G = {p: [] for p in pairs}; base = []
    for _ in range(few(nights, kw) // BLOCK):
        w = walk(rng, **kw); a = inside(w, side); d = a[..., 1:].astype(np.int8) - a[..., :-1]; k = np.nonzero(d); v = d[k]; m = d.shape[0]
        true = np.bincount(k[0], v, m); base.append(np.c_[np.bincount(k[0], v > 0, m), np.bincount(k[0], v < 0, m), a[..., 0].sum(1), abs(true), true != 0])
        u, z = r2.random(len(v)), r2.random(len(v))
        for e, q in pairs:
            g = np.bincount(k[0], np.where(u < e, -v, v) * (z >= q), m); G[e, q].append([abs(g - true).sum(), (g != true).sum(), (g * true < 0).sum(), (g - true).sum(), m])
    b = np.concatenate(base).mean(0); out = {}
    for p, g in G.items():
        g = np.array(g, float); v, h = ratio(g[:, [0, 4]]); s = g.sum(0) / g[:, 4].sum(); out[p] = {"off": r4(v), "half_width": r4(h), "not_equal_pct": r4(100 * s[1]), "opposite_pct": r4(100 * s[2]), "mean_shift": r4(s[3]), "raw": float(v)}
    return {"in_tracks": r4(b[0]), "out_tracks": r4(b[1]), "inside_at_start": r4(b[2]), "true_change": r4(b[3]), "true_change_not0_pct": r4(100 * b[4]), "raw_true": float(b[3])}, out


def meet(points, level):
    """値が level をはじめて越える割合（%）。1%刻みの2点の間は直線でつなぐ"""
    for (a, x), (b, y) in zip(points, points[1:]):
        if x < level <= y: return r4(100 * (a + (b - a) * (level - x) / (y - x)))
    return None


def balance(b, g):
    """読み違い1割と並ぶ見落としの割合と、増減0と書いた時の外れ（＝本当の増減の大きさ）に並ぶ読み違いの割合"""
    return meet([(q, g[0, q]["raw"]) for q in MISS], g[P1]["raw"]), meet([(e, g[e, 0]["raw"]) for e in FLIP], b["raw_true"])


def by_hand(seed, nights=60):
    """別の作りの照らし：1歩ずつ、始めと終わりが囲いの中かを数字の大小で見て、入る・出るを足す。中の匹数の始めと終わりの差とも比べる"""
    w = next(blocks(seed, 500)); a = inside(w); bad = 0
    for m in range(nights):
        s = 0; first = last = 0
        for i in range(ANIMALS):
            now = [(x - WIDE * np.floor(x / WIDE)) < 1000 and (y - WIDE * np.floor(y / WIDE)) < 1000 for x, y in zip(w["x"][m, i], w["y"][m, i])]
            s += sum((not p) and q for p, q in zip(now, now[1:])) - sum(p and (not q) for p, q in zip(now, now[1:])); first += now[0]; last += now[-1]
        d = a[m, :, 1:].astype(int) - a[m, :, :-1]; bad += (s != d.sum()) or (s != last - first)
    return int(bad)


def main():
    pairs = [(e, 0) for e in FLIP] + [(0, q) for q in MISS] + [(.1, .1)]; small = [P1, P2]
    clean = lambda g: {k: v for k, v in g.items() if k != "raw"}
    res = {t: count(SEED, pairs, turn=t) for t in TURNS}; bal = {t: balance(*res[t]) for t in TURNS}
    redo = {t: [count(again_seed(j), pairs, turn=t) for j in range(1, 6)] for t in TURNS}
    rs = {t: span([[g[P1]["raw"], g[P2]["raw"], g[P1]["raw"] - g[P2]["raw"], *balance(b, g)] for b, g in redo[t]]) for t in TURNS}
    var = {}
    for nm, kw in (("動物5匹", dict(animals=5)), ("動物20匹", dict(animals=20)), ("囲いの一辺500m", dict(side=500.)), ("囲いの一辺1.5km", dict(side=1500.)), ("刻み10m", dict(step=10)), ("刻み5m", dict(step=5))):
        var[nm] = count(SEED, pairs, **kw)
    s60 = {st: count(SEED, small, step=st, turn=WINDING) for st in (10, 5)}
    out = {}
    for t, (b, g) in res.items():
        out[KEY[t]] = {**{k: v for k, v in b.items() if k != "raw_true"}, "flip10": clean(g[P1]), "miss10": clean(g[P2]), "difference": r4(g[P1]["raw"] - g[P2]["raw"]), "both10": clean(g[.1, .1]), "miss_equal_to_flip10_pct": bal[t][0], "flip_equal_to_writing_0_pct": bal[t][1],
                       "redo_flip10_miss10_difference_missequal_flipequal": rs[t]}
    dump({"main": out, "variants_25deg": {nm: {"true_change": b["true_change"], "flip10": g[P1]["off"], "miss10": g[P2]["off"], "miss_equal_to_flip10_pct": balance(b, g)[0], "flip_equal_to_writing_0_pct": balance(b, g)[1]} for nm, (b, g) in var.items()},
          "step_60deg": {f"{s}m": [g[P1]["off"], g[P2]["off"]] for s, (b, g) in s60.items()}, "by_hand_mismatch_of_60": by_hand(SEED)})
    write_csv(RES / "by_rate.csv", ["間違いの種類", "割合（%）"] + [f"{NAMES[t]}の外れ（匹）" for t in TURNS], [["向きの読み違い", round(100 * e)] + [res[t][1][e, 0]["off"] for t in TURNS] for e in FLIP] + [["見落とし", round(100 * q)] + [res[t][1][0, q]["off"] for t in TURNS] for q in MISS])
    write_csv(RES / "variants.csv", ["変えた決まり（25度）", "本当の増減の大きさ（匹）", "読み違い1割（匹）", "見落とし1割（匹）"], [["もとの場", res[TURN][0]["true_change"], res[TURN][1][P1]["off"], res[TURN][1][P2]["off"]]] + [[nm, b["true_change"], g[P1]["off"], g[P2]["off"]] for nm, (b, g) in var.items()])

    # 図1：囲いと出入り
    w = next(blocks(SEED, 500)); a = inside(w); d = a[..., 1:].astype(int) - a[..., :-1]; I, O = (d > 0).sum((1, 2)), (d < 0).sum((1, 2)); n = int(np.nonzero((I == 5) & (O == 4))[0][0]); star = int(np.argmax(abs(d[n]).sum(1)))
    write_csv(DATA / "first_500_nights.csv", ["晩", "入る跡", "出る跡", "始めに中にいた動物", "増減（匹）"], [[i + 1, int(I[i]), int(O[i]), int(a[i, :, 0].sum()), int(I[i] - O[i])] for i in range(500)])
    fig, ax = plt.subplots(figsize=(7.4, 7)); draw_night(ax, w, n, [PURPLE if i == star else GRAY for i in range(ANIMALS)], lw=1.4)
    ax.plot([0, 1000, 1000, 0, 0], [0, 0, 1000, 1000, 0], color=INK, lw=3.5, clip_on=False, label="人が一周する線（一辺1km）"); ax.plot([], [], color=PURPLE, label="注目する1匹の跡"); ax.plot([], [], color=GRAY, label="ほかの9匹の跡")
    for sgn, mk, lab in ((1, "o", f"中へ入る跡（{I[n]}本）"), (-1, "s", f"外へ出る跡（{O[n]}本）")):
        k = np.nonzero(d[n] == sgn); X, Y = [], []
        for i, s in zip(*k):
            x, y = w["x"][n, i], w["y"][n, i]; q = np.linspace(0, 1, 401); px, py = (x[s] + q * (x[s + 1] - x[s])) % WIDE, (y[s] + q * (y[s + 1] - y[s])) % WIDE; j = int(np.argmax(((px < 1000) & (py < 1000)) == (sgn > 0))); X.append(px[j] if px[j] < 1500 else 0); Y.append(py[j] if py[j] < 1500 else 0)      # 左と下の線の向こうは、原の反対側
        ax.scatter(X, Y, s=75, marker=mk, facecolor=BROWN if sgn > 0 else "white", edgecolor=BROWN, lw=2, zorder=5, label=lab, clip_on=False)
    ax.set_xticks(range(0, 2001, 500)); ax.set_yticks(range(0, 2001, 500)); ax.set_title(f"入る{I[n]}本−出る{O[n]}本で、中の動物は1匹増えた"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.09)); save(fig, f"a{NO}_square_map.png", SRC + f"。{n + 1}晩め（入る跡・出る跡が平均の約4.8本・約4.7本に近い、はじめの晩）。曲がり方25度。左と下の線の向こうは、原の反対側（右の端・上の端）につながる", y=-.14)

    # 図2：1割どうし
    fig, ax = plt.subplots(figsize=(8.8, 5))
    for i, t in enumerate(TURNS):
        for j, p in enumerate(small):
            v = res[t][1][p]; x = i + (j - .5) * .38; ax.bar(x, v["off"], .35, color=COL[t] if j == 0 else "white", edgecolor=COL[t], hatch=None if j == 0 else "///", lw=1.5); ax.errorbar(x, v["off"], v["half_width"], color=INK, capsize=3, lw=1); ax.text(x, v["off"] + v["half_width"] + .02, f"{round_half_up(v['off'], 2):.2f}匹", ha="center")
        ax.plot([i - .42, i + .42], [res[t][0]["true_change"]] * 2, color=INK, ls=":", lw=1.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[t] for t in TURNS]); ax.set_ylim(0, 1.95); ax.set_ylabel("外れの大きさ（晩ごとの平均、匹）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="///"), plt.Line2D([], [], color=INK, ls=":")], ["向きを1割読み違える", "跡を1割見落とす", "跡を数えず「増減0」と書いた時の外れ"], frameon=False, loc="upper left", ncol=2); ax.set_title("同じ1割なら、向きの読み違いの方が約0.6匹多く外れる")
    save(fig, f"a{NO}_ten_percent.png", SRC + "。20,000晩ずつ")

    # 図3：割合を動かす
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.8), sharey=True)
    for ax, t in zip(axs, TURNS):
        b, g = res[t]; ax.plot([0] + [100 * e for e in FLIP], [0] + [g[e, 0]["off"] for e in FLIP], color=COL[t], lw=2.8, label="向きの読み違い"); ax.plot([0] + [100 * q for q in MISS], [0] + [g[0, q]["off"] for q in MISS], color=COL[t], lw=2.2, ls="--", label="見落とし"); ax.axhline(b["true_change"], color=INK, ls=":", lw=1.5, label="「増減0」と書いた時")
        ax.scatter([10, bal[t][0]], [g[P1]["off"]] * 2, s=55, color=COL[t], zorder=5); ax.plot([10, bal[t][0]], [g[P1]["off"]] * 2, color=GRAY, lw=1); ax.annotate(f"見落とし約{round_half_up(bal[t][0], 0):.0f}%で\n読み違い1割と並ぶ", (bal[t][0], g[P1]["off"]), (45, .55), fontsize=10.5, arrowprops=dict(arrowstyle="-", color=GRAY)); ax.set_title(NAMES[t]); ax.set_xlim(0, 100); ax.set_ylim(0, 2.2); ax.set_xlabel("間違えた跡の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    axs[0].set_ylabel("外れの大きさ（晩ごとの平均、匹）"); fig.tight_layout(); save(fig, f"a{NO}_equal_rate.png", SRC + "。20,000晩ずつ。読み違いは25%まで")


if __name__ == "__main__":
    t0 = time.time(); main(); print("秒", round(time.time() - t0, 1), "（計算の時間", round(time.process_time(), 1), "）")
