"""3229 同じ2周でも、半分の力→全部の力と段に分けるのと、2周とも全部の力で締めるのとで、いちばん弱いねじの力は何ポイント違うのか？（ねじ締めの順番）

共通の場（場の種3225）を使う。この場面で足した乱数はない。
力は目標の力を100とした%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, turn_one, weakest, spread, mean_band, q_inv,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, BOLTS, BOLTS_MAX, NOISE, RES, DATA, save,
                    ORANGE, GREEN, INK)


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


STEP, FULL = (.5, 1), (1, 1)


def second_lap(z, first):
    """2周目に増やした力の合計（8本分、1本分の目標を100とした%）を組ごとに数える"""
    F = last(z, AR, (first,)).copy(); c = drop_table(); add = np.zeros(len(F))
    for i in AR:
        add += turn_one(F, i, 1 + NOISE * z[:, 1, i], c)
    return 100 * add


def main():
    t0 = time.time(); out = start(); z = make_noise()
    F, _, pf = tighten(z, AR, FULL); G, _, pg = tighten(z, AR, STEP)
    a, b = weakest(G[1]), weakest(F[1])
    out["main"] = {
        "weakest_step": band(a), "weakest_full": band(b), "step_minus_full": band(a - b), "sets_step_lower_pct": band(a < b, 100),
        "gap_q10_q90": [float(q_inv(a - b, .1)), float(q_inv(a - b, .9))],
        "weakest_one_full_lap": band(weakest(F[0])), "step_minus_one_full_lap": band(a - weakest(F[0])),
        "mean_step": band(100 * G[1].mean(1)), "mean_full": band(100 * F[1].mean(1)),
        "spread_step": band(spread(G[1])), "spread_full": band(spread(F[1])),
        "spread_step_minus_full": band(spread(G[1]) - spread(F[1])),
        "pull_step": band(pg), "pull_full": band(pf), "pull_step_minus_full": band(pg - pf),
        "added_in_lap2_step": band(second_lap(z, .5)), "added_in_lap2_full": band(second_lap(z, 1)),
        "calm_step": float(weakest(last(CALM, AR, STEP))[0]), "calm_full": float(weakest(last(CALM, AR, FULL))[0]),
        "by_bolt_step": [float(x) for x in 100 * G[1].mean(0)], "by_bolt_full": [float(x) for x in 100 * F[1].mean(0)]}
    x, w = tighten(z, AC, STEP), tighten(z, AC, FULL)
    out["across"] = {"weakest_step": band(weakest(x[0][1])), "weakest_full": band(weakest(w[0][1])),
                     "step_minus_full": band(weakest(x[0][1]) - weakest(w[0][1])), "pull_step": band(x[2]), "pull_full": band(w[2])}
    # 1周目の狙いを変える
    aim = []
    for first in (.3, .5, .7, .8, .9, 1.0):
        v = weakest(last(z, AR, (first, 1)))
        aim.append({"first_aim_pct": round(100 * first), "weakest": band(v), "minus_full": band(v - b)})
    out["by_first_aim"] = aim
    # 周の数え方を変える
    laps = []; full3 = weakest(last(z, AR, (1, 1, 1)))
    for name, aims in (("全部の力を1周", (1,)), ("半分→全部（2周）", STEP), ("全部→全部（2周）", FULL), ("半分→全部→全部（3周）", (.5, 1, 1)),
                       ("全部→全部→全部（3周）", (1, 1, 1))):
        v = weakest(last(z, AR, aims))
        laps.append({"way": name, "laps": len(aims), "weakest": band(v), "minus_full2": band(v - b), "minus_full3": band(v - full3)})
    out["by_laps"] = laps
    rob = []
    for name, k, flat in options():
        zz = make_noise(flat=True) if flat else z
        p, q = weakest(last(zz, AR, STEP, **k)), weakest(last(zz, AR, FULL, **k))
        rob.append({"setting": name, "weakest_step": band(p), "weakest_full": band(q), "step_minus_full": band(p - q)})
    rob.append({"setting": "向かい合わせに締める", **{k: out["across"][k] for k in ("weakest_step", "weakest_full", "step_minus_full")}})
    out["settings"] = rob
    rem = []
    for s in REMAKES:
        zz = make_noise(s, 2); p, q = weakest(last(zz, AR, STEP)), weakest(last(zz, AR, FULL))
        rem.append({"seed": s, "weakest_step": band(p), "weakest_full": band(q), "step_minus_full": band(p - q)})
    out["remake"] = rem
    out["plain_check_max_gap"] = max(plain_gap(z, o, m) for o in (AR, AC) for m in (STEP, FULL, (.5, 1, 1)))
    write_csv(RES / "by_first_aim.csv", aim); write_csv(RES / "by_laps.csv", laps)
    write_csv(RES / "settings.csv", rob); write_csv(RES / "remake.csv", rem)
    hist = hist_rows({"sets_step": a, "sets_full": b}); write_csv(DATA / "weakest_hist.csv", hist)
    write_csv(DATA / "by_bolt.csv", [{"bolt": i + 1, "step": out["main"]["by_bolt_step"][i], "full": out["main"]["by_bolt_full"][i]} for i in range(BOLTS)])

    # 図1：2周の終わりの、いちばん弱いねじの分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.2)); x0 = [h["from"] for h in hist]
    ax.bar(x0, [h["sets_full"] for h in hist], width=5, align="edge", color=ORANGE, alpha=.8, label=f"2周とも全部の力（平均{b.mean():.1f}%）")
    ax.bar(x0, [h["sets_step"] for h in hist], width=5, align="edge", color=GREEN, alpha=.75, label=f"半分→全部の2周（平均{a.mean():.1f}%）")
    ax.axvline(80, color=INK, ls=":", lw=1.2); top = max(max(h["sets_full"], h["sets_step"]) for h in hist); ax.set_ylim(0, top * 1.25)
    ax.text(81, top * 1.03, "目標の8割", fontsize=9)
    ax.set_xlim(0, 105); ax.set_xlabel("組ごとの、いちばん弱いねじの力（目標を100とした%）"); ax.set_ylabel("組の数（20,000組のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("同じ2周なら、段に分けた方がいちばん弱いねじは弱い")
    save(fig, "a3229_weakest_two_laps.png", SRC + "。8本・順に締める・ぶれ10%")

    # 図2：周の数え方
    fig, ax = plt.subplots(figsize=(8, 4.2)); col = [ORANGE, GREEN, ORANGE, GREEN, ORANGE]
    for i, r in enumerate(laps):
        w = r["weakest"]; ax.bar(i, w[0], color=col[i], width=.6, yerr=err(w), ecolor=INK, capsize=3, error_kw={"lw": 1})
        ax.text(i, w[0] + 2, f"{w[0]:.1f}%", ha="center", fontsize=10)
    ax.axhline(100, color=INK, ls=":", lw=1.2); ax.text(4.42, 101.5, "目標", fontsize=9, ha="right")
    ax.set_xticks(range(5)); ax.set_xticklabels(["1周\n全部", "2周\n半分→全部", "2周\n全部→全部", "3周\n半分→全部→全部", "3周\n全部→全部→全部"], fontsize=9)
    ax.set_ylim(0, 122); ax.set_ylabel("いちばん弱いねじの力の平均（%）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=GREEN)],
              labels=["どの周も全部の力", "1周目だけ半分の力"], frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("半分の周を足して3周にすると、2周とも全部よりわずかに高い")
    save(fig, "a3229_by_laps.png", SRC + "。20,000組の平均。細い線は平均の幅")

    # 図3：1周目の狙い
    fig, ax = plt.subplots(figsize=(8, 4.2)); xs = [r["first_aim_pct"] for r in aim]; ys = [r["weakest"][0] for r in aim]
    ax.plot(xs[:-1], ys[:-1], "o-", color=GREEN, lw=2, ms=7, label="1周目を弱くする2周"); ax.plot(xs[-1], ys[-1], "o", color=ORANGE, ms=9, label="2周とも全部の力")
    for p, q in zip(xs, ys):
        ax.text(p, q + 3, f"{q:.1f}%", ha="center", fontsize=10)
    ax.axhline(out["main"]["weakest_one_full_lap"][0], color=ORANGE, ls="--", lw=1.2, label="全部の力で1周だけ（43.9%）")
    ax.set_xticks(xs); ax.set_xlim(25, 105); ax.set_ylim(0, 95); ax.set_xlabel("1周目の狙いの力（%。2周目はどれも100%）"); ax.set_ylabel("いちばん弱いねじの力の平均（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("1周目の狙いが全部の力に近いほど、2周のあとのいちばん弱いねじは高い")
    save(fig, "a3229_by_first_aim.png", SRC + "。20,000組の平均")
    finish(out, "a3229_main.json", t0)


if __name__ == "__main__":
    main()
