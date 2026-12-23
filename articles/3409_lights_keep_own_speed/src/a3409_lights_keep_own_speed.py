"""3409 強さ1で落ち着いた100個のうち、全体の速さに入れず自分の速さで光り続ける灯りは何%なのか？（点滅のそろい）

共通の場（場の種3405）の100個・1,000回をそのまま使い、30〜60秒に進んだ角度が、同じ回の100個の真ん中の値から
1回り以上離れた灯りを数える。場面の種は使わない。
"""
import json
from math import erf
from common import *

SRC = "出典：作成者が置いた架空の灯りの場（乱数の種 %s）"
REMAKES = (340501, 340502, 340503, 340504, 340505)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def spreadout(v):
    """1回ごとの振れ：標準偏差と、5%・50%・95%の点"""
    return {"sd": float(np.std(v, ddof=1)), "q05": float(q_inv(v, .05)), "q50": float(q_inv(v, .5)), "q95": float(q_inv(v, .95))}


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


SRC = SRC % "3405"


def off(z, a, K=1.0, spread=SPREAD, turns=1.0, seconds=60, frm=30):
    """返り値：回ごとの割合（%）、灯りごとの印［灯り×回］、そろい具合［回］"""
    o = shine(spread * z, a, K, mark=frm, seconds=seconds)
    m = off_beat(o["mark"], o["end"], turns)
    return 100 * m.mean(0), m, settled(o["level"])


def rule(K, level, spread=SPREAD):
    """とても多い灯りの式：平均の速さから「強さ×そろい具合」以上離れた灯りの割合（%）"""
    return float(100 * (1 - erf(K * level / spread / 2 ** .5)))


def row(name, v, lv, **more):
    return {"name": name, **more, **band(v), **spreadout(v), "level": float(lv.mean())}


def main():
    out = start_results(); z, a = make_field()
    v, m, lv = off(z, a)
    out["main"] = {**row("強さ1", v, lv), "min": float(v.min()), "max": float(v.max()), "runs_zero_pct": float(100 * (v == 0).mean()),
                   "rule_pct": rule(1, level_by_rule(1.0)), "rule_with_counted_level_pct": rule(1, lv.mean()), "rule_edge_in_sd": level_by_rule(1.0) / SPREAD}
    # 場の作り直し
    rem = []
    for s in REMAKES:
        zz, aa = make_field(s); x, _, l = off(zz, aa); rem.append(row(str(s), x, l))
    out["remake"] = {"min": min(r["mean"] for r in rem), "max": max(r["mean"] for r in rem)}
    # 強さ
    ks = []
    for K in (.6, .8, .9, 1., 1.1, 1.2, 1.5, 2.):
        x, _, l = (v, m, lv) if K == 1 else off(z, a, K)
        ks.append(row("強さ%g" % K, x, l, strength=K, rule_level=level_by_rule(K), rule_pct=rule(K, level_by_rule(K))))
    # 自分の速さが端に近いか
    def bins(edges, x):
        return [{"from_sd": float(p), "to_sd": float(q), "lights": int(((x >= p) & (x < q)).sum()), "off_pct": float(100 * m[(x >= p) & (x < q)].mean()),
                 "off_lights": int(m[(x >= p) & (x < q)].sum())} for p, q in zip(edges[:-1], edges[1:])]
    away = bins((0, .5, 1, 1.25, 1.5, 2, 9), np.abs(z)); side = bins(np.arange(-3.5, 3.51, .25), z)
    out["sides"] = {"slow_share_of_off_pct": float(100 * (z[m] < 0).mean()), "fast_share_of_off_pct": float(100 * (z[m] >= 0).mean())}
    # そろい具合の低い回と高い回
    q1, q3 = np.quantile(lv, [.25, .75])
    out["by_level"] = {"low_quarter": band(v[lv <= q1]), "high_quarter": band(v[lv >= q3]), "low_edge": float(q1), "high_edge": float(q3)}
    # 置き方を替える
    var = [row("主", v, lv)]
    for t in (.5, 2.):
        x, _, l = off(z, a, turns=t); var.append(row("線を%g回りにする" % t, x, l))
    x, _, l = off(z, a, spread=.3); var.append(row("速さのばらつき0.3", x, l))
    for s, n in (("flat", "速さの形：均しい"), ("camps", "速さの形：速い組と遅い組"), ("tails", "速さの形：散らばりの大きい灯りがまざる")):
        x, _, l = off(make_field(shape=s)[0], a); var.append(row(n, x, l))
    x, _, l = off(z, a, seconds=120, frm=60); var.append(row("120秒（後ろ60秒で1回り）", x, l))
    x, _, l = off(z[:50], a[:50]); var.append(row("50個", x, l))
    z4, a4 = make_field(lights=400); x, _, l = off(z4, a4); var.append(row("400個", x, l))
    out["by_strength"], out["variants"] = ks, var

    json.dump(out, open(RES / "a3409_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_strength.csv", ks); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", rem); wcsv(RES / "by_own_speed.csv", away)
    wcsv(DATA / "by_own_speed_sides.csv", side)
    wcsv(DATA / "runs.csv", [{"run": i + 1, "off_pct": float(v[i]), "level": float(lv[i])} for i in range(RUNS)])

    # 図1：自分の速さと、入れたか
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); c = np.array([(r["from_sd"] + r["to_sd"]) / 2 * SPREAD for r in side])
    on = np.array([r["lights"] - r["off_lights"] for r in side]) / RUNS; of = np.array([r["off_lights"] for r in side]) / RUNS
    ax.bar(c, on, .11, color=BLUE, label="全体の速さに入った灯り"); ax.bar(c, of, .11, bottom=on, color="white", edgecolor=BLUE, linewidth=1.3, label="自分の速さのままの灯り")
    e = level_by_rule(1.0)
    for i, s in enumerate((-1, 1)):
        ax.axvline(s * e, color=INK, ls=":", lw=1.2, label="式の境（とても多い灯り）" if i == 0 else None)
    ax.set_xlabel("自分の速さ（平均との差。ラジアン／秒）"); ax.set_ylabel("100個のうちの個数（1,000回の平均）"); ax.set_ylim(0, 13)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("強さ1では、速い端と遅い端の灯りが自分の速さのまま残る")
    save(fig, "a3409_own_speed.png", SRC + "。100個・全部が見える・強さ1")

    # 図2：合わせる強さ
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = np.arange(len(ks))
    m = [r["mean"] for r in ks]
    ax.bar(x, m, .6, yerr=[[r["mean"] - r["low"] for r in ks], [r["high"] - r["mean"] for r in ks]], color="white", edgecolor=BLUE, linewidth=1.5,
           error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, label="数えた値（1,000回の平均）")
    for i, r in zip(x, ks):              # 式の点と重ならないよう、近ければ式の点の右上に書く
        near = r["rule_pct"] - r["high"] < 12
        ax.text(i + (.08 if near else 0), max(r["high"], r["rule_pct"] if near else 0) + (2.6 if near else 1.5), "%.2f%%" % round_half_up(r["mean"], 2),
                ha="left" if near else "center", fontsize=9)
    ax.plot(x, [r["rule_pct"] for r in ks], "o--", color=GRAY, ms=5, lw=1.3, label="式（とても多い灯り）")
    ax.set_xticks(x); ax.set_xticklabels(["%g" % r["strength"] for r in ks]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("合わせる強さ"); ax.set_ylabel("自分の速さのままの灯り（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("強さを1から少し動かすだけで、残る灯りの割合は大きく変わる")
    save(fig, "a3409_by_strength.png", SRC + "。100個・全部が見える・速さのばらつき0.5")

    # 図3：1回ごとの振れ
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); ax.hist(v, bins=np.arange(-.5, 80, 2), color="white", edgecolor=BLUE, linewidth=1.2)
    ax.axvline(v.mean(), color=INK, ls=":", lw=1.4); ax.text(v.mean() + 1, ax.get_ylim()[1] * .95, "平均 %.2f%%" % round_half_up(v.mean(), 2), fontsize=10)
    ax.set_xlabel("自分の速さのままの灯り（%）"); ax.set_ylabel("回の数（1,000回のうち）"); ax.set_xlim(-1, 80)
    ax.set_title("同じ強さ1でも、展示を作り直すたびに割合は大きく振れる")
    save(fig, "a3409_per_run.png", SRC + "。100個・全部が見える・強さ1")
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
