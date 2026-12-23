"""3230 ねじを4本から16本に増やすと、2周の締めで残るいちばん弱いねじの力は何ポイント下がるのか？（ねじ締めの順番）

共通の場（場の種3225）を使う。この場面で足した乱数はない。
力は目標の力を100とした%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, around, across, tighten, weakest, mean_band, round_half_up, rounded, field_check,
                    FIELD_EXPECTED, FIELD_SEED, BOLTS, BOLTS_MAX, NOISE, FAR, RES, DATA, save, ORANGE, GRAY)


SRC = f"出典：作成者が置いた架空のねじ締めの場（乱数の種 {FIELD_SEED}）"
REMAKES = (322501, 322502, 322503, 322504, 322505)
CALM = np.zeros((1, 3, BOLTS_MAX))          # ぶれのない場（1組だけ）
AR, AC = around(), across()                 # 順に締める・向かい合わせに締める


def band(v, k=1.0):
    """平均と幅［平均, 幅の下, 幅の上］。k=100 で組の割合を%にする"""
    return [k * x for x in mean_band(v)]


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


COUNTS = (4, 8, 12, 16)


def same_total(n):
    """確かめ用：抜ける割合を円の上の近さ（角度）で決め、1本を締めて抜ける割合の合計を8本の場とそろえる"""
    a = np.arange(n); d = np.abs(a[:, None] - a); d = np.minimum(d, n - d) * BOLTS / n
    c = FAR ** (d - 1.0); np.fill_diagonal(c, 0)
    return c * drop_table(BOLTS)[0].sum() / c[0].sum()


def family(z, laps=2, table=drop_table, way=around, **k):
    """本数ごとの、いちばん弱いねじの力（組ごと）"""
    return {n: weakest(last(z, way(n), (1,) * laps, n=n, c=table(n), **k)) for n in COUNTS}


def row(name, W):
    return {"setting": name, **{f"bolts{n}": band(W[n]) for n in COUNTS}, "drop_4_to_16": band(W[4] - W[16])}


def main():
    t0 = time.time(); out = start(); z = make_noise(); W = family(z)
    calm = [float(weakest(last(CALM, around(n), (1, 1), n=n))[0]) for n in COUNTS]
    out["main"] = {"weakest": {str(n): band(W[n]) for n in COUNTS}, "drop_4_to_16": band(W[4] - W[16]),
                   "drop_4_to_8": band(W[4] - W[8]), "drop_8_to_12": band(W[8] - W[12]), "drop_12_to_16": band(W[12] - W[16]),
                   "sets_16_lower_pct": band(W[16] < W[4], 100)}
    out["formula"] = {"calm_weakest": dict(zip(map(str, COUNTS), calm)), "calm_drop_4_to_16": calm[0] - calm[3],
                      "total_drop_pct": {str(n): round(float(100 * drop_table(n)[0].sum()), 8) for n in COUNTS},
                      "same_total_next_bolt_pct": {str(n): float(100 * same_total(n)[0, 1]) for n in COUNTS}}
    mean = {n: 100 * last(z, around(n), (1, 1), n=n).mean(1) for n in COUNTS}
    out["mean_force"] = {str(n): band(mean[n]) for n in COUNTS}
    T = family(z, table=same_total); out["same_total"] = {**{str(n): band(T[n]) for n in COUNTS}, "drop_4_to_16": band(T[4] - T[16])}
    rob = [row("主な置き方（2周）", W), row("抜ける合計をそろえ、近さで分ける", T), row("1周", family(z, 1)), row("3周", family(z, 3)),
           row("向かい合わせに締める", family(z, way=across)), row("ぶれ5%", family(z, noise=.05)), row("ぶれ20%", family(z, noise=.2)),
           row("均しくばらつくぶれ", family(make_noise(flat=True))),
           row("隣から抜ける割合10%", family(z, table=lambda n: drop_table(n, .10))),
           row("隣から抜ける割合20%", family(z, table=lambda n: drop_table(n, .20)))]
    out["settings"] = rob
    rem = [{"seed": s, **{k: v for k, v in row("", family(make_noise(s, 2))).items() if k != "setting"}} for s in REMAKES]
    out["remake"] = rem
    out["plain_check_max_gap"] = max(plain_gap(z, w(n), (1, 1), n=n, c=t(n)) for n in COUNTS for w in (around, across) for t in (drop_table, same_total))
    write_csv(RES / "settings.csv", rob); write_csv(RES / "remake.csv", rem)
    table = [{"bolts": n, "weakest": band(W[n]), "calm": calm[i], "total_drop_pct": out["formula"]["total_drop_pct"][str(n)],
              "mean_force": band(mean[n]), "same_total_weakest": band(T[n])} for i, n in enumerate(COUNTS)]
    write_csv(RES / "by_bolts.csv", table)
    write_csv(DATA / "weakest_hist.csv", hist_rows({f"sets_bolts{n}": W[n] for n in COUNTS}))

    # 図1：本数といちばん弱いねじ
    fig, ax = plt.subplots(figsize=(8, 4.2)); m = [W[n].mean() for n in COUNTS]
    ax.plot(COUNTS, calm, "s--", color=GRAY, lw=1.8, ms=6, label="ぶれのない場（計算の決まりどおり）")
    ax.plot(COUNTS, m, "o-", color=ORANGE, lw=2.2, ms=8, label="ぶれ10%の場（20,000組の平均）")
    for n, p, q in zip(COUNTS, m, calm):
        ax.text(n, p - 6.5, f"{p:.1f}%", ha="center", fontsize=10); ax.text(n, q + 3, f"{q:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(COUNTS); ax.set_xticklabels([f"{n}本" for n in COUNTS]); ax.set_xlim(2.8, 17.2); ax.set_ylim(0, 108)
    ax.set_xlabel("ねじの本数"); ax.set_ylabel("いちばん弱いねじの力（目標を100とした%）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("本数を増やすといちばん弱いねじは下がるが、下がり方は小さくなっていく")
    save(fig, "a3230_weakest_by_bolts.png", SRC + "。2周・順に締める・隣から抜ける割合は何本でも15%")

    # 図2：抜ける割合の合計（式）
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = [out["formula"]["total_drop_pct"][str(n)] for n in COUNTS]
    ax.bar(range(4), v, color=GRAY, width=.55, label="式の値")
    for i, q in enumerate(v):
        ax.text(i, q + 1.2, f"{round_half_up(q, 2):.2f}%", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}本" for n in COUNTS]); ax.set_ylim(0, 78); ax.set_xlabel("ねじの本数")
    ax.set_ylabel("1本を締めて増えた力に対する、\nほかのねじ全部から抜ける力（%）", fontsize=10, linespacing=1.6); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1本を締めるごとに抜ける合計は、本数とともに増えて頭打ちになる")
    save(fig, "a3230_total_drop.png", "出典：作成者が置いた抜け方の決まり（隣から15%、1つ離れるごとに半分）から計算")

    # 図3：抜け方の増やし方を変える
    fig, ax = plt.subplots(figsize=(8, 4.2)); u = [T[n].mean() for n in COUNTS]
    ax.plot(COUNTS, m, "o-", color=ORANGE, lw=2.2, ms=8, label="隣は何本でも15%（主な置き方）")
    ax.plot(COUNTS, u, "D:", color=ORANGE, mfc="white", mew=1.8, lw=2, ms=7, label="抜ける合計をそろえ、円の上の近さで分ける")
    for n, p, q in zip(COUNTS, m, u):
        if n == 8:
            ax.text(n + .1, p + 4, f"{p:.1f}%（同じ）", ha="left", fontsize=10); continue
        ax.text(n, p + (3 if p > q else -7), f"{p:.1f}%", ha="center", fontsize=10); ax.text(n, q + (3 if q > p else -7), f"{q:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(COUNTS); ax.set_xticklabels([f"{n}本" for n in COUNTS]); ax.set_xlim(2.8, 17.2); ax.set_ylim(0, 108)
    ax.set_xlabel("ねじの本数"); ax.set_ylabel("いちばん弱いねじの力の平均（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("本数が増えたときの抜け方の置き方で、下がり方は18.8から7.0ポイントに変わる")
    save(fig, "a3230_two_drop_rules.png", SRC + "。2周・順に締める・ぶれ10%")
    finish(out, "a3230_main.json", t0)


if __name__ == "__main__":
    main()
