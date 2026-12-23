"""3227 締めている途中の力の片寄りのいちばん大きい値は、順に締めるのと向かい合わせに締めるのとで何倍違うか（ねじ締めの順番）

片寄り＝ねじのある向きに力の長さの矢印を置いて全部足した大きさ。1本だけを目標の力で締めたときが1。
ぶれのない場の倍は計算の決まりどおり。ぶれを入れた20,000組で数え直す。場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, turn_one, tighten, side_pull, spread, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, BOLTS, BOLTS_MAX, NOISE, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3227
REMAKE = (322501, 322502, 322503, 322504, 322505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
CALM = np.zeros((1, 4, BOLTS_MAX))                      # ぶれのない1組
ONE = (1.0,)


def show(v, nd=2):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def band(v, k=1.0):
    """組ごとの値の［平均, 幅の下, 幅の上］。k は掛ける数（割合を%にするとき100）"""
    return [k * x for x in mean_band(v)]


def swing(v):
    """1組ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3225）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def options():
    """確かめの置き方：名前、締めるときに変える所、ぶれを均しくばらつかせるか"""
    return [("主な置き方", {}, False), ("ぶれ5%", dict(noise=.05), False), ("ぶれ20%", dict(noise=.2), False),
            ("均しくばらつくぶれ", {}, True), ("隣から抜ける割合10%", dict(c=drop_table(drop=.10)), False),
            ("隣から抜ける割合20%", dict(c=drop_table(drop=.20)), False), ("離れるごとに0.7倍", dict(c=drop_table(far=.7)), False),
            ("離れるごとに0.3倍", dict(c=drop_table(far=.3)), False), ("ねじごとに抜ける割合が違う", dict(c=mixed_drop()), False),
            ("強すぎるねじはゆるめて合わせる", dict(loosen=True), False), ("0で止めない", dict(floor=False), False)]


def bars_h(ax, names, vals, color, nd=2, edge=None, unit=""):
    """横の棒と幅の線、数字"""
    y = np.arange(len(names))[::-1]; top = max(abs(v[2]) for v in vals)
    for yy, v in zip(y, vals):
        ax.barh(yy, v[0], color=color, edgecolor=edge, height=.62)
        ax.plot(v[1:], [yy, yy], color=INK, lw=1.2)
        ax.text(max(v[2], 0) + top * .015, yy, show(v[0], nd) + unit, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)


def pull_steps(z, order, noise=NOISE):
    """1周の、1本締めるごとの片寄り［締めた本数×組］"""
    F = np.zeros((len(z), BOLTS)); c = drop_table(); rows = []
    for i in order:
        turn_one(F, i, 1 + noise * z[:, 0, i], c); rows.append(side_pull(F))
    return np.array(rows)


def both(z, aims=ONE, n=BOLTS, **k):
    """順と向かい合わせの、途中の片寄りのいちばん大きい値と、平均どうしの比"""
    p, q = tighten(z, around(n), aims, n=n, **k)[2], tighten(z, across(n), aims, n=n, **k)[2]
    return {"around": band(p), "across": band(q), "ratio": list(ratio_band(p, q))}, p, q


def calm_pair(aims=ONE, n=BOLTS, **k):
    """ぶれのない場の、順・向かい合わせ・比（式どおり）"""
    p, q = (float(tighten(CALM, o(n), aims, n=n, **k)[2][0]) for o in (around, across))
    return {"around": p, "across": q, "ratio": p / q}


def main():
    out = {"field_check": check_field()}; z = make_noise(laps=4)
    out["calm"] = {"main": calm_pair(), "steps_around": [float(v) for v in pull_steps(CALM, around())[:, 0]], "steps_across": [float(v) for v in pull_steps(CALM, across())[:, 0]],
                   "bolts": {str(n): calm_pair(n=n) for n in (4, 8, 12, 16)}, "drop": {str(d): calm_pair(c=drop_table(drop=d)) for d in (0.0, .10, .15, .20)},
                   "aims": {"half_full": calm_pair((.5, 1)), "four_steps": calm_pair((.25, .5, .75, 1))},
                   "spread_lap1": {k: float(spread(tighten(CALM, o, ONE)[0][0])[0]) for k, o in (("around", around()), ("across", across()))}}
    m, p, q = both(z); A, B = pull_steps(z, around()), pull_steps(z, across())
    out["main"] = {**m, "around_swing": swing(p), "across_swing": swing(q), "around_larger_pct": band(p > q, 100), "ratio_each_set_swing": swing(p / q),
                   "around_min": float(p.min()), "across_max": float(q.max()),
                   "max_step_pct_around": [float(100 * np.mean(A.argmax(0) == i)) for i in range(BOLTS)], "max_step_pct_across": [float(100 * np.mean(B.argmax(0) == i)) for i in range(BOLTS)],
                   "steps_around": [band(v) for v in A], "steps_across": [band(v) for v in B], "steps_around_swing": [swing(v) for v in A], "steps_across_swing": [swing(v) for v in B],
                   "end_around": band(A[-1]), "end_across": band(B[-1]), "end_ratio": list(ratio_band(A[-1], B[-1])), "end_around_larger_pct": band(A[-1] > B[-1], 100)}
    out["cases"] = [{"case": name, **both(make_noise(laps=1, flat=True) if even else z, **k)[0]} for name, k, even in options()]
    out["cases"] += [{"case": f"ねじ{n}本", **both(z, n=n)[0]} for n in (4, 12, 16)]
    out["cases"] += [{"case": "半分→全部の2周", **both(z, (.5, 1))[0]}, {"case": "4分の1ずつの4周", **both(z, (.25, .5, .75, 1))[0]}]
    out["remake"] = [{"seed": s, **{k: v[0] for k, v in both(make_noise(s, 1))[0].items()}} for s in REMAKE]
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("around", "across", "ratio")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("around", r["around"]), **flat3("across", r["across"]), **flat3("ratio", r["ratio"])} for r in out["cases"]])
    c, M = out["calm"], out["main"]
    write_csv(DATA / "pull_steps.csv", [{"turned": i + 1, "around_calm": c["steps_around"][i], **flat3("around", M["steps_around"][i]), "across_calm": c["steps_across"][i], **flat3("across", M["steps_across"][i]),
                                         "around_max_here_pct": M["max_step_pct_around"][i], "across_max_here_pct": M["max_step_pct_across"][i]} for i in range(BOLTS)])
    bins = np.arange(.7, 2.901, .05); H, K = np.histogram(p, bins)[0], np.histogram(q, bins)[0]
    write_csv(DATA / "max_pull_sets.csv", [{"from": float(bins[i]), "to": float(bins[i + 1]), "around_sets": int(H[i]), "across_sets": int(K[i])} for i in range(len(H))])

    # 図1：1本締めるごとの片寄り
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); x = np.arange(1, 9)
    for dx, k, col, lab in ((-.06, "around", ORANGE, "順に締める"), (.06, "across", BLUE, "向かい合わせに締める")):
        v = [r[0] for r in M["steps_" + k]]; ax.plot(x + dx, v, color=col, marker="o", ms=6, lw=2, label=lab + "（ぶれ10%の平均）")
        for i, w in enumerate(M[f"steps_{k}_swing"]):
            ax.plot([x[i] + dx] * 2, w, color=INK, lw=1, label="1組ごとの振れ（10%点〜90%点）" if k == "across" and i == 0 else None)
    for k in ("around", "across"):
        ax.plot(x, c["steps_" + k], color=GRAY, marker="s", ms=4, lw=1.2, ls="--", label="ぶれなし（計算の決まりどおり）" if k == "around" else None, zorder=5)
    ax.axhline(1, color=INK, lw=.9, ls=":"); ax.set_ylim(0, 3.1); ax.set_xticks(x); ax.set_xlabel("1周の中で、何本目まで締めたか"); ax.set_ylabel("力の片寄り（1本だけ締めたとき＝1）")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center"); ax.set_title("順では4本目まで片寄りが増え、向かい合わせでは1本おきに小さくなる", fontsize=12)
    save(fig, f"a{NO}_pull_steps.png", SRC + "8本、1周、20,000組")

    # 図2：組ごとの、いちばん大きい片寄り
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); mid = (bins[:-1] + bins[1:]) / 2
    ax.bar(mid, H, width=.05, color=ORANGE, label="順に締める"); ax.bar(mid, K, width=.05, color=BLUE, label="向かい合わせに締める"); top = max(H.max(), K.max())
    for v, key in ((c["main"]["around"], "around"), (c["main"]["across"], "across")):
        ax.plot([v, v], [0, top * 1.08], color=GRAY, lw=1.6, label="ぶれのない場の値" if key == "around" else None)
        ax.text(v - .02 if key == "across" else v + .02, top * 1.1, show(v, 4), ha="center", fontsize=9)
    ax.set_ylim(0, top * 1.22); ax.set_xlabel("1周の途中の、片寄りのいちばん大きい値（1本だけ締めたとき＝1）"); ax.set_ylabel("組の数（20,000組のうち）"); ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("ぶれを入れても、2つの締め方の山は重ならない（8本）", fontsize=12)
    save(fig, f"a{NO}_max_pull_sets.png", SRC + "8本、1周、ぶれ10%")

    # 図3：本数と段の分け方
    pick = [("ねじ4本", "4本"), ("主な置き方", "8本"), ("ねじ12本", "12本"), ("ねじ16本", "16本"), ("半分→全部の2周", "8本\n半分→全部"), ("4分の1ずつの4周", "8本\n4分の1ずつ")]; T = {r["case"]: r for r in out["cases"]}
    fig, ax = plt.subplots(figsize=(9, 4.5)); xs = [0, 1, 2, 3, 4.5, 5.5]
    for dx, k, col, lab in ((-.2, "around", ORANGE, "順に締める"), (.2, "across", BLUE, "向かい合わせに締める")):
        for i, (key, _) in enumerate(pick):
            v = T[key][k]; ax.bar(xs[i] + dx, v[0], width=.38, color=col, label=lab if i == 0 else None); ax.plot([xs[i] + dx] * 2, v[1:], color=INK, lw=1.2); ax.text(xs[i] + dx, v[2] + .07, show(v[0]), ha="center", fontsize=9, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    ax.axhline(1, color=INK, lw=.9, ls=":"); ax.set_xticks(xs); ax.set_xticklabels([b for _, b in pick], fontsize=9.5); ax.set_ylim(0, 4.6); ax.set_ylabel("途中の片寄りのいちばん大きい値")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("本数が増えると、順の片寄りが大きく増える（左の4つは全部の力で1周）", fontsize=12)
    save(fig, f"a{NO}_bolts_and_steps.png", SRC + "ぶれ10%、20,000組の平均。1本だけ締めたとき＝1")


if __name__ == "__main__":
    main()
