"""3228 残った力の平均が目標の9割ある2周の締めで、8割に届かないねじが1本でもある組は20,000組の何%で、3周にすると何%か（ねじ締めの順番）

場面の乱数は使わない（共通の場の乱数だけ）。4周目は確かめに足した。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, weakest, has_weak, mean_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, BOLTS, WEAK, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3228
REMAKE = (322501, 322502, 322503, 322504, 322505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
FULL4 = (1.0,) * 4                                      # 全部の力で4周
LINES = (.70, .75, .80, .85, .90)                      # 「弱いねじ」の線を置く所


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


def look(F):
    """平均の力、いちばん弱いねじ、8割に届かないねじのある組と本数"""
    m, w, k = 100 * F.mean(1), weakest(F), (F < WEAK).sum(1); hit = has_weak(F)
    return {"mean": band(m), "mean_swing": swing(m), "weakest": band(w), "weakest_swing": swing(w), "has_weak_pct": band(hit, 100), "weak_bolts": band(k),
            "weak_bolts_pct": [float(100 * np.mean(k == i)) for i in range(BOLTS + 1)], "mean90_sets_pct": band(m >= 90, 100),
            "has_weak_pct_in_mean90": band(hit[m >= 90], 100) if (m >= 90).sum() > 1 else None}


def main():
    out = {"field_check": check_field()}; z = make_noise(laps=4); F = tighten(z, None, FULL4)[0]
    out["main"] = [{"lap": r + 1, **look(f)} for r, f in enumerate(F)]
    out["drop_2_to_3"] = band(has_weak(F[2]) - has_weak(F[1]), 100)
    a, b = has_weak(F[1]), has_weak(F[2])
    out["both_laps_pct"] = {"weak2_weak3": band(a * b, 100), "weak2_ok3": band(a * (1 - b), 100), "ok2_weak3": band((1 - a) * b, 100), "ok2_ok3": band((1 - a) * (1 - b), 100)}
    out["lines"] = [{"line_pct": round(100 * v), "lap2": band(has_weak(F[1], v), 100), "lap3": band(has_weak(F[2], v), 100)} for v in LINES]
    out["cases"] = []
    for name, k, even in options():
        H = tighten(make_noise(laps=3, flat=True) if even else z, None, FULL4[:3], **k)[0]
        out["cases"].append({"case": name, "mean2": band(100 * H[1].mean(1)), "mean3": band(100 * H[2].mean(1)), "lap2": band(has_weak(H[1]), 100), "lap3": band(has_weak(H[2]), 100)})
    H = tighten(z, across(), FULL4[:3])[0]; out["cases"].append({"case": "向かい合わせに締める", "mean2": band(100 * H[1].mean(1)), "mean3": band(100 * H[2].mean(1)), "lap2": band(has_weak(H[1]), 100), "lap3": band(has_weak(H[2]), 100)})
    out["remake"] = []
    for s in REMAKE:
        H = tighten(make_noise(s), None, FULL4[:3])[0]; out["remake"].append({"seed": s, "lap2": float(100 * has_weak(H[1]).mean()), "lap3": float(100 * has_weak(H[2]).mean())})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("lap2", "lap3")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("mean2", r["mean2"]), **flat3("mean3", r["mean3"]), **flat3("lap2", r["lap2"]), **flat3("lap3", r["lap3"])} for r in out["cases"]])
    write_csv(DATA / "by_lap.csv", [{"lap": r["lap"], **flat3("mean", r["mean"]), **flat3("weakest", r["weakest"]), **flat3("has_weak_pct", r["has_weak_pct"])} for r in out["main"]])
    write_csv(DATA / "weak_bolts.csv", [{"weak_bolts": i, "lap2_pct": out["main"][1]["weak_bolts_pct"][i], "lap3_pct": out["main"][2]["weak_bolts_pct"][i]} for i in range(BOLTS + 1)])
    write_csv(DATA / "lines.csv", [{"line_pct": r["line_pct"], **flat3("lap2", r["lap2"]), **flat3("lap3", r["lap3"])} for r in out["lines"]])

    # 図1：平均の力と、8割に届かないねじのある組
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); x = np.arange(4); M = out["main"]
    for ax, k, yl, tt, y in ((axes[0], "mean", "力（目標を100とした%）", "残った力の平均", 100), (axes[1], "has_weak_pct", "組の割合（%）", "8割に届かないねじが1本でもある組", None)):
        for i, r in enumerate(M):
            ax.bar(i, r[k][0], width=.58, color=ORANGE, label="順に締める" if i == 0 else None); ax.plot([i] * 2, r[k][1:], color=INK, lw=1.2); ax.text(i, r[k][2] + 1.5, (show(r[k][0]) if r[k][0] != 100 else "100") + "%", ha="center", fontsize=9.5, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        if y:
            ax.axhline(y, color=INK, lw=.9, ls=":"); ax.text(3.42, y + 11, "点線は目標", ha="right", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{i}周" for i in (1, 2, 3, 4)]); ax.set_ylim(0, 118); ax.set_ylabel(yl); ax.set_title(tt, fontsize=11)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("平均が9割ある2周のあとも、弱いねじの残る組が多い（順に締める）", y=1.02, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_mean_and_weak_sets.png", SRC + "8本、ぶれ10%、20,000組。細い線は平均の確かさの幅")

    # 図2：弱いねじの本数の分かれ方
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True); lab = ["0本", "1本", "2本", "3本", "4本以上"]
    for ax, r in zip(axes, M[1:3]):
        v = r["weak_bolts_pct"]; v = v[:4] + [sum(v[4:])]
        ax.bar(range(5), v, width=.62, color=ORANGE, label="順に締める"); ax.legend(frameon=False, fontsize=9)
        for i, t in enumerate(v):
            ax.text(i, t + 1.2, show(t, 2), ha="center", fontsize=9.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_ylim(0, 90); ax.set_title(f"{r['lap']}周のあと", fontsize=11); ax.set_xlabel("1組の8本のうち、8割に届かないねじの本数")
    axes[0].set_ylabel("組の割合（%）"); fig.suptitle("2周では1〜2本が弱い組が多く、3周ではほとんどが0本か1本", y=1.02, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_weak_bolts.png", SRC + "順に締める、ぶれ10%、20,000組")

    # 図3：線の置き方
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); xs = [r["line_pct"] for r in out["lines"]]
    for k, ls, mk, face, name, dy in (("lap2", "-", "o", ORANGE, "2周のあと", -8), ("lap3", "--", "s", "white", "3周のあと", 3.5)):
        v = [r[k][0] for r in out["lines"]]; ax.plot(xs, v, color=ORANGE, ls=ls, marker=mk, mfc=face, mec=ORANGE, ms=8, lw=2, label=name)
        for a, t in zip(xs, v):
            ax.text(a + (.35 if k == "lap2" else -.35), t + (dy if a < 90 or k == "lap3" else 3), show(t, 1 if a < 90 or k == "lap3" else 2), ha="left" if k == "lap2" else "right", fontsize=9)
    ax.axvline(80, color=INK, lw=.9, ls=":"); ax.set_xticks(xs); ax.set_xticklabels([f"{v}%" for v in xs]); ax.set_xlim(68, 92.5); ax.set_ylim(0, 114)
    ax.set_xlabel("「弱いねじ」の線（目標を100とした力。主な線は点線の80%）"); ax.set_ylabel("線に届かないねじのある組（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("線を5ポイント動かすと、組の割合は大きく動く", fontsize=12)
    save(fig, f"a{NO}_lines.png", SRC + "8本を順に締める、ぶれ10%、20,000組")


if __name__ == "__main__":
    main()
