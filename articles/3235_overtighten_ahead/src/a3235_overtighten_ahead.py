"""3235 抜ける分を見込んで先のねじほど強く締める1周の締め方は、抜ける割合を本当より3割少なく見込むと、いちばん弱いねじの力が何ポイント下がり、3割多く見込むとどうなるのか？（ねじ締めの順番）

共通の場（場の種3225）の8本・20,000組を1番から順に1周だけ締める。狙いの力は、後から抜ける分を見込んで最後のねじから逆に決める。
本当の抜け方は15%のまま、狙いを決めるときの割合だけを変える。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, weakest, spread, has_weak, mean_band,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, BOLTS, BOLTS_MAX, RES, DATA, save, plt,
                    ORANGE, BROWN, GRAY, INK)

SRC = "出典：作成者が置いた架空の部品とねじ（記事3235。乱数の種 3225）"
CALM = np.zeros((1, 3, BOLTS_MAX))


def band(x, k=1.0):
    return [k * v for v in mean_band(x)]


def ahead(c, order=None):
    """1周で全部のねじが目標（1）に落ち着くように、後から抜ける分を足した狙いの力［ねじの番号ごと］。最後のねじから逆に決める"""
    order = around(len(c)) if order is None else order
    x = np.ones(len(c))
    for t in range(len(order) - 2, -1, -1):
        x[order[t]] = 1 + sum(c[u, order[t]] * x[u] for u in order[t + 1:])
    return x


def one_lap(z, f, c=None, real=None, order=None, **k):
    """割合 c を f 倍に見込んだ狙いで1周だけ締めたあとの力。real は本当に抜ける割合"""
    c = drop_table() if c is None else c
    return tighten(z, order, (ahead(c * f, order),), c=c if real is None else real, **k)[0][0]


def flat(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def three(z, **k):
    """正しい・3割少ない・3割多い見込みの、いちばん弱いねじの力と差、開きの差"""
    R, L, H = (one_lap(z, f, **k) for f in (1, .7, 1.3)); w = weakest(R)
    return {"right": band(w), "low": band(weakest(L)), "high": band(weakest(H)), "low_change": band(weakest(L) - w), "high_change": band(weakest(H) - w),
            "low_spread_change": band(spread(L) - spread(R)), "high_spread_change": band(spread(H) - spread(R))}


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z, c = make_noise(), drop_table(); R = one_lap(z, 1.0); rows, bolts = [], []
    for f in (0, .5, .7, .9, 1, 1.1, 1.3, 1.5):
        F = one_lap(z, f)
        rows.append(flat(f"{f:g}", {"weakest": band(weakest(F)), "change": band(weakest(F) - weakest(R)), "mean_force": band(100 * F.mean(1)),
                                    "spread": band(spread(F)), "spread_change": band(spread(F) - spread(R)), "strongest": band(100 * F.max(1)),
                                    "below80_pct": band(has_weak(F), 100)}))
        aim, calm = 100 * ahead(c * f), 100 * one_lap(CALM, f)[0]
        for i in range(BOLTS):
            bolts.append({"guess_times": f, "bolt": i + 1, "aim": float(aim[i]), "calm_left": float(calm[i]), "mean_left": float(100 * F[:, i].mean()),
                          "weakest_share_pct": float(100 * np.mean(F.argmin(1) == i))})
    out["by_guess"] = rows; wcsv(RES / "by_guess.csv", rows); out["by_bolt"] = bolts; wcsv(DATA / "by_bolt.csv", bolts)
    full = tighten(z)[0]
    out["no_guess"] = {f"{q + 1}周": {"weakest": band(weakest(full[q])), "right_minus": band(weakest(R) - weakest(full[q])),
                                     "spread": band(spread(full[q])), "mean_force": band(100 * full[q].mean(1)), "below80_pct": band(has_weak(full[q]), 100)} for q in range(3)}
    # ---- 見込みは15%のまま、本当の方が違うとき ----
    out["real_moves"] = {}
    for d in (.105, .195):
        cc = drop_table(drop=d); F = one_lap(z, 1.0, c, real=cc); G = one_lap(z, 1.0, cc)
        out["real_moves"][f"{100 * d:g}%"] = {"weakest": band(weakest(F)), "right_guess": band(weakest(G)), "change": band(weakest(F) - weakest(G)),
                                              "change_from_main": band(weakest(F) - weakest(R)), "below80_pct": band(has_weak(F), 100)}
    # ---- 置き方を変える ----
    cases = [("主な場", {}, False), ("ぶれ5%", dict(noise=.05), False), ("ぶれ20%", dict(noise=.2), False), ("均しくばらつくぶれ", {}, True),
             ("抜け10%", dict(c=drop_table(drop=.1)), False), ("抜け20%", dict(c=drop_table(drop=.2)), False),
             ("離れるごとに0.7倍", dict(c=drop_table(far=.7)), False), ("離れるごとに0.3倍", dict(c=drop_table(far=.3)), False),
             ("ねじごとに違う抜け", dict(real=mixed_drop()), False), ("強すぎるねじはゆるめて合わせる", dict(loosen=True), False),
             ("0で止めない", dict(floor=False), False), ("向かい合わせに締める", dict(order=across()), False)]
    zf = make_noise(flat=True)
    out["cases"] = [flat(nm, three(zf if fl else z, **k)) for nm, k, fl in cases]; wcsv(RES / "cases.csv", out["cases"])
    out["remake"] = [flat(str(s), three(make_noise(s))) for s in range(322501, 322506)]
    with open(RES / "a3235_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1 ----
    by = {q["case"]: q for q in rows}; fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = [("見込まない\n1周", out["no_guess"]["1周"]["weakest"], ORANGE)] + [
        (lb, [by[k]["weakest"], by[k]["weakest_low"], by[k]["weakest_high"]], BROWN) for lb, k in (("3割少なく\n見込む1周", "0.7"), ("正しく\n見込む1周", "1"), ("3割多く\n見込む1周", "1.3"))] + [
        ("見込まない\n2周", out["no_guess"]["2周"]["weakest"], ORANGE), ("見込まない\n3周", out["no_guess"]["3周"]["weakest"], ORANGE)]
    for j, (lb, (v, lo, hi), col) in enumerate(bars):
        ax.bar(j, v, .6, color=col, label={0: "見込まずに順に締める", 1: "抜ける分を見込んで締める"}.get(j))
        ax.errorbar(j, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3); ax.text(j, v + 1.8, lab(v), ha="center", fontsize=10)
    ax.axhline(100, color=INK, ls=":", lw=1); ax.text(5.45, 101, "目標", fontsize=8.5, ha="right")
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=9.5); ax.set_ylim(0, 125)
    ax.set_ylabel("いちばん弱いねじの力（目標を100とした%）", fontsize=9.5); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("少なく見込むと弱いねじは下がり、多く見込むと上がる", fontsize=12)
    save(fig, "a3235_guess_and_laps.png", SRC + "。8本・順に締める・20,000組の平均")

    # ---- 図2 ----
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3)); x = [100 * float(q["case"]) for q in rows]
    for a, k, yl, tt, top in ((ax[0], "weakest", "いちばん弱いねじの力（目標を100とした%）", "いちばん弱いねじは上がり続ける", 108), (ax[1], "spread", "いちばん強いねじと弱いねじの差（ポイント）", "開きは、正しい見込みの近くで小さい", 70)):
        y = [q[k] for q in rows]; a.plot(x, y, "-o", color=BROWN, label="見込んで締める1周")
        for xx, yy in zip(x, y):
            side, down = xx > 120, xx == 100      # 線・点線と重ならない位置に数字を置く
            a.text(xx - 3 * side, yy + top * (-.03 if down else .025), lab(yy, 1), ha="right" if side else "center", va="top" if down else "bottom",
                   fontsize=8.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.4) if down else None)
        a.axvline(100, color=INK, ls=":", lw=1); a.set_ylim(0, top); a.set_xlabel("見込んだ割合（本当の抜ける割合を100とした%）", fontsize=9.5)
        a.set_ylabel(yl, fontsize=9.5); a.set_title(tt, fontsize=12); a.legend(frameon=False, fontsize=9, loc="lower left"); a.set_xlim(-8, 158)
    fig.tight_layout(); save(fig, "a3235_weak_and_spread.png", SRC + "。8本・順に締める・20,000組の平均。点線は正しい見込み")

    # ---- 図3 ----
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3))
    for a, k, tt in ((ax[0], "aim", "狙いの力（式の値）"), (ax[1], "calm_left", "1周のあとに残る力（ぶれがない場）")):
        for f, mk, ls, lb in ((1.3, "^", "--", "3割多く見込む"), (1, "o", "-", "正しく見込む"), (.7, "v", ":", "3割少なく見込む")):
            y = [q[k] for q in bolts if q["guess_times"] == f]
            a.plot(range(1, 9), y, ls, marker=mk, color=GRAY, mec=INK, mew=.6, ms=7, label=lb)
        a.axhline(100, color=INK, ls=":", lw=.8); a.set_ylim(0, 225 if k == "aim" else 145); a.set_xticks(range(1, 9))
        a.set_xlabel("ねじの番号（締める順）"); a.set_ylabel("力（目標を100とした%）"); a.set_title(tt, fontsize=12); a.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); save(fig, "a3235_aim_and_left.png", "出典：作成者が置いた架空の部品とねじ（記事3235。乱数は使わない）")


if __name__ == "__main__":
    main()
