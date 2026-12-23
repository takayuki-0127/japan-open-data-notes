"""3232 1周の後で、いちばん弱いねじを探して締め直すことを8回くり返すのと、もう1周を順に締めるのとは、同じ8回の締めで、いちばん弱いねじの力が何ポイント違うのか？（ねじ締めの順番）

共通の場（場の種3225）を使う。力を読むときのぶれだけ、場面の乱数（種3232）で引く。
力は目標の力を100とした%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, turn_one, weakest, spread, has_weak,
                    mean_band, round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, BOLTS, BOLTS_MAX, NOISE, RES,
                    DATA, save, ORANGE, PURPLE, INK)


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


SCENE_SEED = 3232


def hunt(z, times=8, seed=SCENE_SEED, read=0.0, noise=NOISE, c=None):
    """1周のあと、8本の力を読んでいちばん弱いねじを探し、締め直すことを times 回くり返す。
    k 回目のぶれは、2周目の k 番のぶれを使う。read は力を読むときのぶれ（目標に対する標準偏差。毎回8本とも読む）"""
    c = drop_table() if c is None else c
    F = last(z, AR, (1,), noise=noise, c=c).copy(); r = np.arange(len(F)); cc = np.broadcast_to(c, (len(F), BOLTS, BOLTS))
    g = np.random.default_rng(seed); out = [F.copy()]; hits = np.zeros((len(F), BOLTS), int)
    for m in range(times):
        i = (F + (read * g.standard_normal(F.shape) if read else 0)).argmin(1); hits[r, i] += 1
        up = np.maximum(1 + noise * z[:, 1, m] - F[r, i], 0)
        F -= up[:, None] * cc[r, i]; np.maximum(F, 0, out=F); F[r, i] += up; out.append(F.copy())
    return out, hits


def plain_hunt(zz, c):
    """照らし合わせ用：1組ずつ素朴に数える"""
    F = plain(zz, AR, (1,), BOLTS, c)
    for m in range(BOLTS):
        i = F.index(min(F)); up = max(1 + NOISE * zz[1][m] - F[i], 0.0)
        F = [F[j] + up if j == i else max(F[j] - up * c[i][j], 0.0) for j in range(BOLTS)]
    return F


def both(z, read=0.0, seed=SCENE_SEED, **k):
    x, y = weakest(hunt(z, read=read, seed=seed, **k)[0][-1]), weakest(last(z, AR, (1, 1), **k))
    return {"weakest_hunt": band(x), "weakest_lap": band(y), "hunt_minus_lap": band(x - y)}


def main():
    t0 = time.time(); out = start(); z = make_noise(); H, hits = hunt(z); L = last(z, AR, (1, 1)); x, y = weakest(H[-1]), weakest(L)
    out["main"] = {**both(z), "reads": BOLTS * BOLTS, "sets_hunt_higher_pct": band(x > y + 1e-9, 100), "sets_same_pct": band(abs(x - y) <= 1e-9, 100), "sets_hunt_lower_pct": band(x < y - 1e-9, 100),
                   "spread_hunt": band(spread(H[-1])), "spread_lap": band(spread(L)), "has_weak_hunt_pct": band(has_weak(H[-1]), 100), "has_weak_lap_pct": band(has_weak(L), 100),
                   "mean_hunt": band(100 * H[-1].mean(1)), "mean_lap": band(100 * L.mean(1)),
                   "kinds_of_bolts": band((hits > 0).sum(1)), "same_bolt_twice_pct": band((hits > 1).any(1), 100),
                   "times_by_bolt": [float(v) for v in hits.mean(0)], "never_by_bolt_pct": [float(v) for v in 100 * (hits == 0).mean(0)]}
    rd = []
    for read in (0.0, .05, .10, .20):
        h = weakest(hunt(z, read=read)[0][-1])
        rd.append({"read_noise_pct": round(100 * read), **both(z, read), "sets_hunt_higher_pct": band(h > y + 1e-9, 100)})
    out["by_read_noise"] = rd
    F = last(z, AR, (1,)).copy(); lap = [weakest(F)]
    for i in AR:
        turn_one(F, i, 1 + NOISE * z[:, 1, i], drop_table()); lap.append(weakest(F))
    steps = [{"times": m, "weakest_hunt": band(weakest(H[m])), "weakest_lap": band(lap[m])} for m in range(BOLTS + 1)]
    out["by_times"] = steps
    H16 = weakest(hunt(z, 16)[0][-1]) if z.shape[2] >= 16 else None; three = weakest(last(z, AR, (1, 1, 1)))
    out["sixteen_times"] = {"weakest_hunt16": band(H16), "weakest_three_laps": band(three), "hunt16_minus_three_laps": band(H16 - three), "reads": 16 * BOLTS}
    calm = {"hunt": float(weakest(hunt(CALM)[0][-1])[0]), "lap": float(weakest(last(CALM, AR, (1, 1)))[0]),
            "times_by_bolt": hunt(CALM)[1][0].tolist()}
    out["calm"] = calm
    rob = []
    for name, k, flat in options():
        if not ({"loosen", "floor"} & set(k)):
            rob.append({"setting": name, **both(make_noise(flat=True) if flat else z, **k)})
    out["settings"] = rob
    rem = []
    for s in REMAKES:
        zz = make_noise(s, 2); a, b = both(zz), both(zz, .10, [SCENE_SEED, s])
        rem.append({"seed": s, **a, "hunt_minus_lap_read10": b["hunt_minus_lap"]})
    out["remake"] = rem
    c = drop_table(); out["plain_check_max_gap"] = max(plain_gap(z, AR, (1, 1)), float(np.abs(H[-1][:300] - np.array([plain_hunt(z[s], c) for s in range(300)])).max()))
    write_csv(RES / "by_read_noise.csv", rd); write_csv(RES / "by_times.csv", steps); write_csv(RES / "settings.csv", rob); write_csv(RES / "remake.csv", rem)
    write_csv(DATA / "hits_by_bolt.csv", [{"bolt": i + 1, "times": out["main"]["times_by_bolt"][i], "never_pct": out["main"]["never_by_bolt_pct"][i]} for i in range(BOLTS)])
    write_csv(DATA / "weakest_hist.csv", hist_rows({"sets_hunt": x, "sets_lap": y}))

    # 図1：回数ごと
    fig, ax = plt.subplots(figsize=(8, 4.3)); t = range(BOLTS + 1)
    a, b = [s["weakest_hunt"][0] for s in steps], [s["weakest_lap"][0] for s in steps]
    ax.plot(t, a, "o-", color=PURPLE, lw=2.2, ms=7, label="いちばん弱いねじを探して締め直す（読みにぶれなし）"); ax.plot(t, b, "s-", color=ORANGE, lw=2.2, ms=6, label="もう1周を順に締める")
    ax.text(8.12, a[8] - .3, f"{a[8]:.1f}%", fontsize=10); ax.text(8.12, b[8] - 3.2, f"{b[8]:.1f}%", fontsize=10); ax.text(-.05, a[0] - 6, f"{a[0]:.1f}%", fontsize=10, ha="center")
    ax.set_xlim(-.4, 8.9); ax.set_ylim(0, 95); ax.set_xticks(list(t)); ax.set_xlabel("1周の後の、締めの回数"); ax.set_ylabel("いちばん弱いねじの力の平均（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("読みにぶれがなければ、同じ8回で3.1ポイント違う（読む回数は64回）")
    save(fig, "a3232_by_times.png", SRC + "。8本・ぶれ10%、20,000組の平均")

    # 図2：読みのぶれ
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, r in enumerate(rd):
        v = r["hunt_minus_lap"]; ax.bar(i, v[0], color="white", edgecolor=INK, lw=1.3, width=.55, yerr=err(v), ecolor=INK, capsize=3, error_kw={"lw": 1}, label="探して締め直す−もう1周" if i == 0 else None)
        ax.text(i, v[2] + .2 if v[0] > 0 else (v[1] - .75 if i == 3 else .35), f"{v[0]:+.2f}".replace("-", "−"), ha="center", fontsize=11)
    ax.axhline(0, color=INK, ls=":", lw=1.3); ax.set_xticks(range(4)); ax.set_xticklabels(["読みにぶれなし", "目標の5%", "目標の10%", "目標の20%"])
    ax.set_ylim(-6.2, 5); ax.set_xlabel("力を読むときのぶれ（標準偏差）"); ax.set_ylabel("いちばん弱いねじの力の差（ポイント）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("読みに10%のぶれがあると差はほぼ消え、20%では逆になる")
    save(fig, "a3232_by_read_noise.png", SRC.replace("）", f"、読みのぶれの種 {SCENE_SEED}）") + "。8回の締めのあと")

    # 図3：どのねじに当たるか
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = out["main"]["times_by_bolt"]
    ax.bar(range(1, 9), v, color=PURPLE, width=.6, label="探して締め直す（平均の回数）"); ax.axhline(1, color=ORANGE, lw=2, label="もう1周を順に締める（どのねじも1回）")
    for i, q in enumerate(v):
        ax.text(i + 1, q + (.03 if q > .99 or q < .8 else -.09), f"{round_half_up(q, 2):.2f}", ha="center", fontsize=10, color=INK if q > .99 or q < .8 else "white")
    ax.set_xticks(range(1, 9)); ax.set_xticklabels([f"{i}番" for i in range(1, 9)]); ax.set_ylim(0, 1.6); ax.set_xlabel("ねじの番号（1周目に締めた順）"); ax.set_ylabel("8回のうち、当たった回数の平均")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("探して締め直すと、早く締めたねじに多く、最後の8番に少なく当たる")
    save(fig, "a3232_hits_by_bolt.png", SRC + "。読みにぶれなし、20,000組の平均")
    finish(out, "a3232_main.json", t0)


if __name__ == "__main__":
    main()
