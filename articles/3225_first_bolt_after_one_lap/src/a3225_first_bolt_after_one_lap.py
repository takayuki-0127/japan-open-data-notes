"""3225 ぶれを入れない場で8本を1本ずつ順に1周だけ締めると、最初に締めたねじの力は目標の何%まで抜けているか（ねじ締めの順番）

ぶれのない場の値は式で決まる。ぶれを入れた20,000組では、1番のねじが本当にいちばん弱いかどうかを数える。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, turn_one, tighten, weakest, mean_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, BOLTS, BOLTS_MAX, DROP, FAR, NOISE, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3225
REMAKE = (322501, 322502, 322503, 322504, 322505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
CALM = np.zeros((1, 5, BOLTS_MAX))                      # ぶれのない1組（5周分）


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


def first_steps(z, order, noise=NOISE):
    """1本締めるごとの1番の力［締めた本数×組］（%）"""
    F = np.zeros((len(z), BOLTS)); c = drop_table(); rows = []
    for i in order:
        turn_one(F, i, 1 + noise * z[:, 0, i], c); rows.append(100 * F[:, 0])
    return np.array(rows)


def look(F):
    """1番の力と、どのねじがいちばん弱いか"""
    a, w, who = 100 * F[:, 0], weakest(F), F.argmin(1); other = who != 0
    return {"first": band(a), "first_swing": swing(a), "weakest": band(w), "weakest_swing": swing(w), "first_is_weakest_pct": band(who == 0, 100),
            "who_pct": [band(who == i, 100) for i in range(F.shape[1])], "first_minus_weakest": band(a - w),
            "gap_when_other": band((a - w)[other]), "gap_when_other_swing": swing((a - w)[other]), "sets_other": int(other.sum())}


def main():
    out = {"field_check": check_field()}; one = (1.0,)
    calm1 = lambda order=None, **k: float(100 * tighten(CALM, order, one, **k)[0][0][0, 0])
    out["calm"] = {"steps": [float(v) for v in first_steps(CALM, around())[:, 0]], "lap1_bolts": [float(100 * v) for v in tighten(CALM, None, one)[0][0][0]],
                   "drop_total_pct": float(100 * drop_table()[0].sum()), "across": calm1(across()),
                   "bolts": {str(n): {"first": calm1(around(n), n=n), "drop_total_pct": float(100 * drop_table(n)[0].sum())} for n in (4, 8, 12, 16)},
                   "drop": {str(d): calm1(c=drop_table(drop=d)) for d in (.05, .10, .15, .20, .25)},
                   "far": {str(f): calm1(c=drop_table(far=f)) for f in (.3, .5, .7, 1.0)},
                   "laps": [float(100 * F[0, 0]) for F in tighten(CALM, None, (1.0,) * 5)[0]]}
    z = make_noise(laps=1); F, G = tighten(z, around(), one)[0][0], tighten(z, across(), one)[0][0]
    out["around"], out["across"] = look(F), look(G)
    out["first_between_orders"] = {"max_gap_points": float(100 * np.abs(F[:, 0] - G[:, 0]).max()), "sets_hit_zero": int((first_steps(z, around()) <= 0).any(0).sum())}
    out["first_sd"] = {"counted": float(100 * F[:, 0].std(ddof=1)), "formula": float(100 * NOISE * np.sqrt(1 + (drop_table()[:, 0] ** 2).sum()))}
    S = first_steps(z, around()); out["steps"] = [{"turned": k + 1, "calm": out["calm"]["steps"][k], "mean": band(S[k]), "swing": swing(S[k])} for k in range(BOLTS)]
    out["cases"] = []
    for name, k, even in options():
        H = tighten(make_noise(laps=1, flat=True) if even else z, None, one, **k)[0][0]
        r = look(H); out["cases"].append({"case": name, **{q: r[q] for q in ("first", "weakest", "first_is_weakest_pct")}})
    for n in (4, 12, 16):
        r = look(tighten(z, around(n), one, n=n)[0][0]); out["cases"].append({"case": f"ねじ{n}本", **{q: r[q] for q in ("first", "weakest", "first_is_weakest_pct")}})
    out["remake"] = []
    for s in REMAKE:
        y = make_noise(s, 1); a, b = look(tighten(y, None, one)[0][0]), look(tighten(y, across(), one)[0][0])
        out["remake"].append({"seed": s, "first": a["first"][0], "weakest": a["weakest"][0], "first_is_weakest_pct": a["first_is_weakest_pct"][0], "across_first_is_weakest_pct": b["first_is_weakest_pct"][0]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("first", r["first"]), **flat3("weakest", r["weakest"]), **flat3("first_is_weakest_pct", r["first_is_weakest_pct"])} for r in out["cases"]])
    write_csv(DATA / "first_bolt_steps.csv", [{"turned": r["turned"], "calm": r["calm"], **flat3("mean", r["mean"]), "q10": r["swing"][0], "q90": r["swing"][1]} for r in out["steps"]])
    write_csv(DATA / "who_is_weakest.csv", [{"bolt": i + 1, **flat3("around_pct", out["around"]["who_pct"][i]), **flat3("across_pct", out["across"]["who_pct"][i])} for i in range(BOLTS)])

    # 図1：1本締めるごとの1番の力
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(1, 9); c = out["calm"]["steps"]
    ax.plot(x - .08, c, color=GRAY, marker="s", ms=7, lw=1.8, label="ぶれなし（式どおり）")
    ax.plot(x + .08, [r["mean"][0] for r in out["steps"]], color=ORANGE, marker="o", ms=7, lw=0, label="ぶれ10%の平均（20,000組）")
    for i, r in enumerate(out["steps"]):
        ax.plot([x[i] + .08] * 2, r["swing"], color=INK, lw=1.1, label="1組ごとの振れ（10%点〜90%点）" if i == 0 else None)
        ax.text(x[i] - .16, c[i] - 1.5, show(c[i], 3).rstrip("0").rstrip("."), ha="right", va="top", fontsize=8.5)
    ax.axhline(100, color=INK, lw=.9, ls=":"); ax.set_ylim(0, 122); ax.set_xlim(.3, 8.6)
    ax.set_xticks(x); ax.set_xticklabels(["1番を\n締めた"] + [f"{i}番まで" for i in range(2, 9)], fontsize=9)
    ax.set_ylabel("1番のねじの力（目標を100とした%）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("最初に締めたねじの力は、最後の隣を締めたところでまた大きく抜ける", fontsize=12)
    save(fig, f"a{NO}_first_bolt_steps.png", SRC + "8本を1番から順に1周だけ締めた場")

    # 図2：いちばん弱いねじは何番か
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for dx, k, col, lab in ((-.2, "around", ORANGE, "順に締める"), (.2, "across", BLUE, "向かい合わせに締める")):
        for i, v in enumerate(out[k]["who_pct"]):
            ax.bar(x[i] + dx, v[0], width=.38, color=col, label=lab if i == 0 else None)
            ax.plot([x[i] + dx] * 2, v[1:], color=INK, lw=1.2); ax.text(x[i] + dx, v[2] + 1, show(v[0], 1), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}番" for i in x]); ax.set_ylim(0, 90); ax.set_ylabel("いちばん弱いねじだった組の割合（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("1周のあと、いちばん弱いのは1番とは限らない（ぶれ10%）", fontsize=12)
    save(fig, f"a{NO}_who_is_weakest.png", SRC + "20,000組。細い線は平均の確かさの幅")

    # 図3：置き方を変えたときの、1番がいちばん弱い組の割合
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bars_h(ax, [r["case"] for r in out["cases"]], [r["first_is_weakest_pct"] for r in out["cases"]], ORANGE, 1, unit="%")
    ax.set_xlim(0, 112); ax.set_xlabel("1番がいちばん弱い組の割合（%）。順に1周"); ax.set_title("1番がいちばん弱い組の割合は、置き方で変わる", fontsize=12)
    ax.bar(0, 0, color=ORANGE, label="順に締める"); ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, .80))
    save(fig, f"a{NO}_cases.png", SRC + "20,000組。棒の先の細い線は平均の確かさの幅")


if __name__ == "__main__":
    main()
