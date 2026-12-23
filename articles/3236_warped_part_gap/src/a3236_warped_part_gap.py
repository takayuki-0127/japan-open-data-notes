"""3236 部品の反り（始めのすき間）を入れると、いちばん弱いねじの力は1周の締めで何ポイント、3周の締めで何ポイント下がるのか？（ねじ締めの順番）

共通の場（場の種3225）の8本・20,000組を1番から順に締める。始めのすき間を「閉じるのにかかる力」で置き、
すき間の閉じ方を2通り（初めて締めたとき全部閉じる・締めるたびに残りの半分だけ閉じる）並べる。反りの向きは組ごとにでたらめ（種3236）。
"""
import json
import numpy as np
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, turn_one, weakest, spread, has_weak,
                    mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, SETS, BOLTS, NOISE, RES, DATA,
                    save, plt, ORANGE, LIGHT, INK)

SRC = "出典：作成者が置いた架空の部品とねじ（記事3236。乱数の種 3225、反りの向きは 3236）"
LAPS = 6


def band(x, k=1.0):
    return [k * v for v in mean_band(x)]


def bent(seed=FIELD_SEED, big=1.0, lobes=1):
    """始めのすき間［組×ねじ］：閉じるのにかかる力。いちばん開いた所で big、いちばん閉じた所で0"""
    g = np.random.default_rng(3236 if seed == FIELD_SEED else [3236, seed]).random(SETS) * 2 * np.pi
    return big * (1 + np.cos(lobes * 2 * np.pi * np.arange(BOLTS)[None, :] / BOLTS - g[:, None])) / 2


def close(z, gap, share, laps=3, order=None, noise=NOISE, c=None, loosen=False, floor=True, only_turned=False):
    """締めるたびに、残ったすき間の share だけが閉じる（1なら初めて締めたとき全部閉じる）。周の終わりごとの力。
    only_turned=True は確かめ用：もう狙い以上で回さなかったねじの所は、すき間も閉じない"""
    c = drop_table() if c is None else c; order = around() if order is None else order
    F = np.zeros((len(z), BOLTS)); g = np.broadcast_to(gap, F.shape).copy(); out = []
    for r in range(laps):
        for i in order:
            goal = 1 + noise * z[:, r, i]; q = share * g[:, i]
            if only_turned:
                q = np.where(goal > F[:, i], q, 0.0)
            g[:, i] -= q; turn_one(F, i, goal, c, q, loosen, floor)
        out.append(F.copy())
    return out


def by_lap(A, B, name):
    """A（反りなし）と B（反りあり）の周ごとの比べ"""
    rows = []
    for r, (F, G) in enumerate(zip(A, B)):
        o = {"case": name, "lap": r + 1}
        for k, v in {"flat": band(weakest(F)), "bent": band(weakest(G)), "change": band(weakest(G) - weakest(F)),
                     "below80_flat_pct": band(has_weak(F), 100), "below80_bent_pct": band(has_weak(G), 100),
                     "zero_bolt_pct": band(G.min(1) == 0, 100), "spread_change": band(spread(G) - spread(F))}.items():
            o[k], o[k + "_low"], o[k + "_high"] = v
        rows.append(o)
    return rows


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z, g = make_noise(laps=LAPS), bent(); A = tighten(z, aims=(1,) * LAPS)[0]
    whole, half, third = (close(z, g, s, LAPS) for s in (1.0, .5, .3))
    same = tighten(z, aims=(1,) * LAPS, gap=g)[0]
    out["same_as_common"] = {"largest_gap": float(max(np.abs(a - b).max() for a, b in zip(whole, same)))}
    out["whole"], out["half"], out["third"] = by_lap(A, whole, "初めて締めたとき全部閉じる"), by_lap(A, half, "残りの半分ずつ閉じる"), by_lap(A, third, "残りの3割ずつ閉じる")
    out["half_only_turned"] = by_lap(A, close(z, g, .5, LAPS, only_turned=True), "残りの半分ずつ（回したときだけ）")
    out["half_minus_whole"] = [band(weakest(h) - weakest(w)) for h, w in zip(half, whole)]
    out["left_of_first_lap_pct"] = {k: [100 * q["change"] / out[k][0]["change"] for q in out[k]] for k in ("whole", "half", "third")}
    wcsv(DATA / "by_lap.csv", out["whole"] + out["half"] + out["third"] + out["half_only_turned"])
    # ---- 反りの大きさ・形・締める順・置き方 ----
    z3 = z[:, :3]; A3 = A[:3]; rows = []; zf = make_noise(flat=True); mix = mixed_drop()
    for nm, gap, k, fl in [("主な場", g, {}, False)] + [(f"反りの大きさ{b:g}", bent(big=b), {}, False) for b in (.25, .5, 1.5, 2)] + [
            ("2か所が開く形", bent(lobes=2), {}, False), ("向かい合わせに締める", g, dict(order=across()), False), ("ぶれ5%", g, dict(noise=.05), False),
            ("ぶれ20%", g, dict(noise=.2), False), ("均しくばらつくぶれ", g, {}, True), ("抜け10%", g, dict(c=drop_table(drop=.1)), False),
            ("抜け20%", g, dict(c=drop_table(drop=.2)), False), ("離れるごとに0.7倍", g, dict(c=drop_table(far=.7)), False),
            ("離れるごとに0.3倍", g, dict(c=drop_table(far=.3)), False), ("ねじごとに違う抜け", g, dict(c=mix), False),
            ("強すぎるねじはゆるめて合わせる", g, dict(loosen=True), False), ("0で止めない", g, dict(floor=False), False)]:
        zz = zf if fl else z3; base = close(zz, np.zeros(BOLTS), 1.0, **k)
        o = {"case": nm}
        for way, s in (("whole", 1.0), ("half", .5)):
            B = close(zz, gap, s, **k)
            for r in (0, 1, 2):
                o[f"{way}_lap{r + 1}"], o[f"{way}_lap{r + 1}_low"], o[f"{way}_lap{r + 1}_high"] = band(weakest(B[r]) - weakest(base[r]))
        rows.append(o)
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    out["across_minus_around"] = {way: [band(weakest(a) - weakest(b)) for a, b in zip(close(z3, g, s, order=across()), B[:3])]
                                  for way, s, B in (("flat", 0.0, A), ("whole", 1.0, whole), ("half", .5, half))}
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in range(322501, 322506):
        zz, gg = make_noise(s), bent(s); a = tighten(zz)[0]; o = {"seed": s}
        for way, sh in (("whole", 1.0), ("half", .5)):
            b = close(zz, gg, sh); o[way] = [float((weakest(b[r]) - weakest(a[r])).mean()) for r in range(3)]; o[way + "_below80_pct"] = [float(100 * has_weak(b[r]).mean()) for r in range(3)]
        out["remake"].append(o)
    with open(RES / "a3236_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); W, H = out["whole"], out["half"]
    for off, src, k, fc, ht, lb in ((-.27, W, "flat", ORANGE, None, "反りなし"), (0, W, "bent", "white", "///", "反りあり・初めて締めたとき全部閉じる"), (.27, H, "bent", "white", None, "反りあり・残りの半分ずつ閉じる")):
        for r in range(3):
            v, lo, hi = src[r][k], src[r][k + "_low"], src[r][k + "_high"]
            ax.bar(r + off, v, .25, color=fc, edgecolor=ORANGE, hatch=ht, lw=1.3, label=lb if r == 0 else None)
            ax.errorbar(r + off, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=2); ax.text(r + off, v + 1.8, lab(v), ha="center", fontsize=9)
    ax.axhline(100, color=INK, ls=":", lw=1); ax.text(2.45, 101, "目標", fontsize=8.5, ha="right")
    ax.set_xticks(range(3)); ax.set_xticklabels(["1周", "2周", "3周"]); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("いちばん弱いねじの力（目標を100とした%）", fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("始めのすき間があるとき、いちばん弱いねじに残る力", fontsize=12)
    save(fig, "a3236_flat_or_bent.png", SRC + "。8本・順に締める・20,000組の平均")

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = range(1, LAPS + 1)
    for q, mk, ls, fc, lb in ((out["whole"], "o", "-", ORANGE, "初めて締めたとき全部閉じる"), (out["half"], "s", "--", "white", "残りの半分ずつ閉じる"), (out["third"], "^", ":", "white", "残りの3割ずつ閉じる")):
        ax.plot(x, [p["change"] for p in q], ls, marker=mk, color=ORANGE, mfc=fc, ms=7, label=lb)
    for r, (dw, dh) in enumerate(((-1.5, 1.2), (1.0, -1.6), (1.0, -1.6))):
        ax.text(r + 1 + (.12 if r == 0 else 0), W[r]["change"] + dw, lab(W[r]['change']), ha="left" if r == 0 else "center", fontsize=9, va="center" if r == 0 else "bottom")
        ax.text(r + 1 + (.12 if r == 0 else 0), H[r]["change"] + (-1 if r == 0 else dh), lab(H[r]['change']), ha="left" if r == 0 else "center", fontsize=9, va="top")
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_ylim(-30, 3); ax.set_xticks(list(x)); ax.set_xlabel("周の数"); ax.set_ylabel("反りによる、いちばん弱いねじの力の変わり（ポイント）", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("下がりの縮み方は、すき間の閉じ方の置き方で違う", fontsize=12)
    save(fig, "a3236_change_by_lap.png", SRC + "。反りなしとの差、20,000組の平均")

    # ---- 図3 ----
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.2)); shape = 100 * (1 + np.cos(2 * np.pi * np.arange(BOLTS) / BOLTS)) / 2
    ax[0].bar(range(8), shape, .65, color=LIGHT, edgecolor=INK, lw=.7, label="始めのすき間")
    for i, v in enumerate(shape):
        ax[0].text(i, v + 2, lab(v, 1), ha="center", fontsize=8.5)
    ax[0].set_xticks(range(8)); ax[0].set_xticklabels(["いちばん\n開いた所"] + [f"{i}つ先" for i in range(1, 8)], fontsize=8.5)
    ax[0].set_ylabel("閉じるのにかかる力（目標を100とした%）", fontsize=9.5); ax[0].set_title("すき間の置き方（いちばん開いた向きにねじがある例）", fontsize=11.5)
    for off, y, ht, lb in ((-.2, [100, 0, 0, 0], "///", "初めて締めたとき全部閉じる"), (.2, [100, 50, 25, 12.5], None, "残りの半分ずつ閉じる")):
        ax[1].bar(np.arange(4) + off, y, .38, color=LIGHT, edgecolor=INK, hatch=ht, lw=.7, label=lb)
        for j, v in enumerate(y):
            ax[1].text(j + off, v + 2, f"{v:g}", ha="center", fontsize=8.5)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["始め", "1周のあと", "2周のあと", "3周のあと"]); ax[1].set_ylabel("いちばん開いた所に残るすき間（%）", fontsize=9.5)
    ax[1].set_title("2通りの閉じ方", fontsize=11.5)
    for a in ax:
        a.set_ylim(0, 122); a.legend(frameon=False, fontsize=9, loc="upper center" if a is ax[0] else "upper right")
    fig.tight_layout(); save(fig, "a3236_gap_setting.png", "出典：作成者が置いた架空の部品とねじ（記事3236。置いた値で、数えた値ではない）")


if __name__ == "__main__":
    main()
