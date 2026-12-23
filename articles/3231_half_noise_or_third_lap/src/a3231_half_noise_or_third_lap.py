"""3231 締めのぶれを10%から5%に半分にして2周で終えるのと、ぶれ10%のまま3周締めるのとで、いちばん弱いねじの力はどちらが何ポイント高いのか？（ねじ締めの順番）

共通の場（場の種3225）を使う。この場面で足した乱数はない。
力は目標の力を100とした%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, weakest, spread, has_weak, mean_band,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, BOLTS, BOLTS_MAX, NOISE, RES, DATA, save,
                    ORANGE, GRAY, INK)


SRC = f"出典：作成者が置いた架空のねじ締めの場（乱数の種 {FIELD_SEED}）"
REMAKES = (322501, 322502, 322503, 322504, 322505)
CALM = np.zeros((1, 3, BOLTS_MAX))          # ぶれのない場（1組だけ）
AR, AC = around(), across()                 # 順に締める・向かい合わせに締める


def band(v, k=1.0):
    """平均と幅［平均, 幅の下, 幅の上］。k=100 で組の割合を%にする"""
    return [k * x for x in mean_band(v)]


def options():
    """確かめの置き方：名前・締める計算へ渡す値・均しいぶれを使うか"""
    return [("主な置き方", {}, False), ("ぶれ5%", dict(noise=.05), False), ("ぶれ20%", dict(noise=.2), False),
            ("均しくばらつくぶれ", {}, True), ("隣から抜ける割合10%", dict(c=drop_table(drop=.10)), False),
            ("隣から抜ける割合20%", dict(c=drop_table(drop=.20)), False), ("離れるごとに0.7倍", dict(c=drop_table(far=.7)), False),
            ("離れるごとに0.3倍", dict(c=drop_table(far=.3)), False), ("ねじごとに抜け方が違う", dict(c=mixed_drop()), False),
            ("強すぎるねじはゆるめて合わせる", dict(loosen=True), False), ("0で止めない", dict(floor=False), False)]


def last(z, order=None, aims=(1, 1), **k):
    """決めた回数を締め終えたときの力［組×ねじ］"""
    return tighten(z, order, aims, **k)[0][-1]


def plain(zz, order, aims, n, c, noise=NOISE):
    """照らし合わせ用：1組を1本ずつ素朴に数える（配列の計算を使わない）"""
    F = [0.0] * n
    for r, aim in enumerate(aims):
        for i in order:
            up = max(aim * (1 + noise * zz[r][i]) - F[i], 0.0)
            F = [F[j] + up if j == i else max(F[j] - up * c[i][j], 0.0) for j in range(n)]
    return F


def plain_gap(z, order, aims, n=BOLTS, c=None, noise=NOISE, sets=300):
    """はじめの300組で、素朴に数えた力との差の最大"""
    c = drop_table(n) if c is None else c
    f = last(z[:sets], order, aims, n=n, c=c, noise=noise)
    return float(np.abs(f - np.array([plain(z[s], order, aims, n, c, noise) for s in range(sets)])).max())


def cell(v):
    return f"{round_half_up(v, 4):.4f}" if isinstance(v, (float, np.floating)) else str(v)


def write_csv(path, rows):
    """幅つきの値は 名前・名前_lo・名前_hi の3列に分ける。小数は四捨五入で4桁"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]})
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(cell(v) for v in d.values()) + "\n")


def err(b):
    """棒や点に付ける幅の線の長さ（下・上）"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def hist_rows(cols, width=5, top=130):
    """組ごとの値を width ごとに数えた表（以上・未満）"""
    e = np.arange(0, top + width, width)
    H = {k: np.histogram(v, e)[0] for k, v in cols.items()}
    return [{"from": int(e[i]), "to": int(e[i + 1]), **{k: int(h[i]) for k, h in H.items()}} for i in range(len(e) - 1)]


def finish(out, name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("終わり", round(time.time() - t0, 1), "秒")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


TWO, THREE = (1, 1), (1, 1, 1)


def ratio(F):
    """組ごとの、いちばん弱いねじの力÷いちばん強いねじの力（%）"""
    return 100 * F.min(1) / F.max(1)


def pair(z, order=None, half=.05, noise=.10, **k):
    """ぶれを半分にして2周 と もとのぶれで3周 を、同じ組で比べる"""
    F, G = last(z, order, TWO, noise=half, **k), last(z, order, THREE, noise=noise, **k)
    return F, G, {"weakest_half2": band(weakest(F)), "weakest_lap3": band(weakest(G)), "weakest_lap3_minus_half2": band(weakest(G) - weakest(F)),
                  "spread_half2": band(spread(F)), "spread_lap3": band(spread(G)), "spread_lap3_minus_half2": band(spread(G) - spread(F))}


def main():
    t0 = time.time(); out = start(); z = make_noise(); F, G, m = pair(z)
    out["main"] = {**m, "sets_lap3_weakest_higher_pct": band(weakest(G) > weakest(F), 100), "sets_lap3_spread_larger_pct": band(spread(G) > spread(F), 100),
                   "both_pct": band((weakest(G) > weakest(F)) & (spread(G) > spread(F)), 100),
                   "strongest_half2": band(100 * F.max(1)), "strongest_lap3": band(100 * G.max(1)), "strongest_lap3_minus_half2": band(100 * (G.max(1) - F.max(1))),
                   "ratio_half2": band(ratio(F)), "ratio_lap3": band(ratio(G)), "ratio_lap3_minus_half2": band(ratio(G) - ratio(F)),
                   "has_weak_half2_pct": band(has_weak(F), 100), "has_weak_lap3_pct": band(has_weak(G), 100),
                   "has_weak_lap3_minus_half2": band(has_weak(G) - has_weak(F), 100),
                   "mean_half2": band(100 * F.mean(1)), "mean_lap3": band(100 * G.mean(1))}
    grid = []
    for nz in (0, .02, .05, .10, .15, .20, .30):
        L = tighten(CALM if nz == 0 else z, AR, THREE, noise=nz)[0]
        for r in range(3):
            w, s = weakest(L[r]), spread(L[r])
            grid.append({"noise_pct": round(100 * nz), "laps": r + 1, "weakest": [float(w[0])] * 3 if nz == 0 else band(w),
                         "spread": [float(s[0])] * 3 if nz == 0 else band(s)})
    out["by_noise_and_laps"] = grid
    hv = [{"noise_pct": round(100 * nz), "half_pct": 50 * nz, **pair(z, half=nz / 2, noise=nz)[2]} for nz in (.10, .15, .20, .30)]
    out["by_noise_half"] = hv
    rob = []
    for name, k, flat in options():
        if "noise" not in k:
            rob.append({"setting": name, **pair(make_noise(flat=True) if flat else z, **k)[2]})
    rob.append({"setting": "向かい合わせに締める", **pair(z, AC)[2]}); out["settings"] = rob
    rem = [{"seed": s, **pair(make_noise(s))[2]} for s in REMAKES]; out["remake"] = rem
    out["plain_check_max_gap"] = max(plain_gap(z, o, a, noise=nz) for o in (AR, AC) for a, nz in ((TWO, .05), (THREE, .10)))
    write_csv(RES / "by_noise_and_laps.csv", grid); write_csv(RES / "by_noise_half.csv", hv)
    write_csv(RES / "settings.csv", rob); write_csv(RES / "remake.csv", rem)
    write_csv(DATA / "hist.csv", hist_rows({"sets_weakest_half2": weakest(F), "sets_weakest_lap3": weakest(G), "sets_spread_half2": spread(F), "sets_spread_lap3": spread(G)}))

    # 図1：2つの物差し
    M = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for ax, a, b, yl, tt, un in ((axes[0], M["weakest_half2"], M["weakest_lap3"], "いちばん弱いねじの力（%）", "弱いねじで見ると、3周の方が高い", "%"),
                                 (axes[1], M["spread_half2"], M["spread_lap3"], "開き（ポイント）", "開きで見ると、3周の方が大きい", "")):
        for i, (v, fc, lb) in enumerate(((a, "white", "ぶれ5%で2周"), (b, ORANGE, "ぶれ10%で3周"))):
            ax.bar(i, v[0], color=fc, edgecolor=ORANGE, lw=2, width=.55, yerr=err(v), ecolor=INK, capsize=3, error_kw={"lw": 1}, label=lb)
            ax.text(i, v[0] * 1.02 + .3, f"{v[0]:.1f}{un}", ha="center", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["ぶれ5%\n2周", "ぶれ10%\n3周"]); ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, max(a[0], b[0]) * 1.3); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("主な場では、どちらの物差しで見るかで向きが逆になる", y=.98); fig.tight_layout()
    save(fig, "a3231_two_measures.png", SRC + "。8本・順に締める。20,000組の平均、細い線は平均の幅")

    # 図2：ぶれと周
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for nz, ls, mk, fc in ((0, "--", "s", GRAY), (5, "-", "o", "white"), (10, "-", "o", ORANGE), (20, ":", "^", ORANGE)):
        y = [g["weakest"][0] for g in grid if g["noise_pct"] == nz]; co = GRAY if nz == 0 else ORANGE
        ax.plot((1, 2, 3), y, ls=ls, marker=mk, color=co, mfc=fc, mec=co, mew=1.8, lw=2, ms=8, label="ぶれなし（計算の決まりどおり）" if nz == 0 else f"ぶれ{nz}%")
        ax.text(3.06, y[2] - 1.2, f"{y[2]:.1f}%", fontsize=10)
        dx, dy, ha = {0: (-.07, 5.5, "right"), 5: (-.07, .8, "right"), 10: (.04, -6.5, "left"), 20: (.04, -6.5, "left")}[nz]
        ax.text(2 + dx, y[1] + dy, f"{y[1]:.1f}%", fontsize=10, ha=ha)
    ax.set_xticks((1, 2, 3)); ax.set_xticklabels(("1周", "2周", "3周")); ax.set_xlim(.8, 3.35); ax.set_ylim(0, 108)
    ax.set_ylabel("いちばん弱いねじの力の平均（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("ぶれを0にしても、2周ではぶれ10%の3周（83.8%）に届かない")
    save(fig, "a3231_noise_and_laps.png", SRC + "。8本・順に締める")

    # 図3：もとのぶれを変えたときの差
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2)); lab = [f"{h['noise_pct']}%で3周\n{h['half_pct']:g}%で2周" for h in hv]
    for ax, key, tt in ((axes[0], "weakest_lap3_minus_half2", "いちばん弱いねじの力の差"), (axes[1], "spread_lap3_minus_half2", "開きの差")):
        v = [h[key] for h in hv]; top = max(a[2] for a in v)
        for i, a in enumerate(v):
            ax.bar(i, a[0], color="white", edgecolor=INK, lw=1.3, width=.55, yerr=err(a), ecolor=INK, capsize=3, error_kw={"lw": 1}, label="3周−ぶれ半分の2周" if i == 0 else None)
            ax.text(i, a[2] + top * .02, f"+{a[0]:.2f}", ha="center", fontsize=10)
        ax.axhline(0, color=INK, lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(0, top * 1.25)
        ax.set_ylabel("差（ポイント）"); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right" if "weak" in key else "upper left")
    fig.suptitle("もとのぶれが大きいほど、弱いねじの差は縮み、開きの差は広がる", y=.98); fig.tight_layout()
    save(fig, "a3231_gap_by_noise.png", SRC + "。3周の値から、ぶれを半分にした2周の値を引いた")
    finish(out, "a3231_main.json", t0)


if __name__ == "__main__":
    main()
