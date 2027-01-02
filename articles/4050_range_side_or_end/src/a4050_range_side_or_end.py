"""長さ30kmの列に並ぶ20の山を、横から見る時と端の方から見る時の、見える頂の数を比べる。

倍率は平均どうしの比。端から見える頂が0の列があるので、列ごとの比の平均は出さない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 4050
SEEDS = [ART * 100 + j for j in range(1, 6)]
SRC = f"出典：作成者が置いた架空の原と山（記事{ART}、乱数の種 4041）"
MIDS, WIDES = (400.0, 700.0, 1000.0), (2.0, 2.5, 3.5)        # 高さの真ん中の値と、広がり（どちらも変えて並べる）


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return round_half_up(x, 4)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1, path


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def mean_ci(v):
    """平均と、その幅（1.96×標準誤差。原を1つの単位にする）"""
    v = np.asarray(v, float)
    return {"value": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def ratio(a, b, k=1.0):
    """平均どうしの比（k倍）と、その幅"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = a.sum() / b.sum(); e = a - q * b
    return {"value": float(k * q), "ci": float(k * 1.96 * np.sqrt((e ** 2).sum()) / b.sum())}


def span(vals):
    return [float(min(vals)), float(max(vals))]


def fix(v, nd=1):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


RUNS, REDO, VARS = 2000, 500, 400                            # 主な値、作り直し1通り、決まりを変えた確かめ
LINE_N, CENTRE = 20, 25_000.0
TURNS = (90, 75, 60, 45, 30, 15, 0)                          # 列と見る向きのなす角（90が横、0が端）


def count(p, h, w, step=STEP, sh="round"):
    return look((0, 0), stand(p, h, w, shape=sh), p, h, w, sh, step)[0]


def gather(runs, step=STEP, **k):
    """列ごとの、横から見える頂・端から見える頂・埋もれない頂の数"""
    out = []; sh = k.get("shape", "round")
    for r in range(runs):
        a, b, h, w = make_range(r, **k)
        out.append((count(a, h, w, step, sh).sum(), count(b, h, w, step, sh).sum(), (~buried(a, h, w, sh)).sum()))
    return np.array(out, float)


def row(name, C, **more):
    q = ratio(C[:, 0], C[:, 1])
    return {**more, "setting": name, "ranges": len(C), "seen_from_side": C[:, 0].mean(), "side_half_width": mean_ci(C[:, 0])["ci"], "seen_from_end": C[:, 1].mean(), "end_half_width": mean_ci(C[:, 1])["ci"],
            "times": q["value"], "times_half_width": q["ci"], "not_buried": C[:, 2].mean(), "end_more_pct": 100 * (C[:, 1] > C[:, 0]).mean(), "same_pct": 100 * (C[:, 1] == C[:, 0]).mean()}


def turned(a, deg):
    """横から見る置き方 a を、列の真ん中のまわりに回す。90で a のまま、0で端から見る置き方（左右を裏返した形）"""
    e, s = a[:, 0] - CENTRE, a[:, 1]; c, n = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.c_[CENTRE + s * c + e * n, s * n - e * c]


def main():
    out = {"field_check": checked()}
    C = gather(RUNS); m = row("もと", C); out["main"] = {k: v for k, v in m.items() if k != "setting"}
    out["main"].update({"seen_from_side_of_not_buried_pct": 100 * C[:, 0].sum() / C[:, 2].sum(), "seen_from_end_of_not_buried_pct": 100 * C[:, 1].sum() / C[:, 2].sum(),
                        "not_buried_half_width": mean_ci(C[:, 2])["ci"], "end_zero_ranges": int((C[:, 1] == 0).sum()), "end_more_ranges": int((C[:, 1] > C[:, 0]).sum()), "same_ranges": int((C[:, 1] == C[:, 0]).sum()),
                        "side_q10_q50_q90": [q_inv(C[:, 0], q) for q in (0.1, 0.5, 0.9)], "end_q10_q50_q90": [q_inv(C[:, 1], q) for q in (0.1, 0.5, 0.9)]})
    redo = [row(str(s), gather(REDO, seed=s)) for s in SEEDS]
    out["remake"] = {"seeds": SEEDS, "ranges_each": REDO, **{k: [e[k] for e in redo] for k in ("seen_from_side", "seen_from_end", "times")}}
    out["remake_range"] = {k: span(out["remake"][k]) for k in ("seen_from_side", "seen_from_end", "times")}

    shape = [row(nm, gather(VARS, **k)) for nm, k in (("横へのずれ500m", dict(side=500.0)), ("横へのずれ3km", dict(side=3000.0)), ("横へのずれ6km", dict(side=6000.0)), ("横へのずれ8.7km", dict(side=8700.0)),
             ("列の長さ20km", dict(length=2e4)), ("列の長さ40km", dict(length=4e4)), ("列の真ん中まで40km", dict(centre=4e4)), ("山10", dict(n=10)), ("山40", dict(n=40)),
             ("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)), ("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")), ("頂は丸く裾がとても長い", dict(shape="tail")))]
    write_csv(RES / "range_shape.csv", [{k: v for k, v in m.items()}] + shape)
    grid = [row(f"高さ{int(a)}m・広がり{b}倍", gather(VARS, mid=a, wide=b), middle_height_m=int(a), width_times=b) for a in MIDS for b in WIDES]
    write_csv(RES / "height_and_width.csv", grid)
    steps = [row(f"見る線の刻み{s:g}m", gather(200, step=s)) for s in (300.0, 150.0, 75.0, 37.5)]; write_csv(RES / "steps.csv", steps)

    seen = {d: [] for d in TURNS}
    for r in range(1000):
        a, b, h, w = make_range(r)
        for d in TURNS:
            seen[d].append(count(turned(a, d), h, w).sum())
    turn = [{"angle_deg": d, "ranges": 1000, "seen": np.mean(seen[d]), "seen_half_width": mean_ci(seen[d])["ci"], "side_over_this": np.sum(seen[90]) / np.sum(seen[d])} for d in TURNS]
    out["turn_ends_equal_to_side_and_end"] = bool((np.array(seen[90]) == C[:1000, 0]).all() and (np.array(seen[0]) == C[:1000, 1]).all())
    write_csv(RES / "by_turn.csv", turn); out["range_shape"], out["height_and_width"], out["steps"], out["by_turn"] = shape, grid, steps, turn
    write_csv(DATA / "seen_per_range.csv", [{"range": r, "seen_from_side": int(c[0]), "seen_from_end": int(c[1]), "not_buried": int(c[2])} for r, c in enumerate(C)])

    # 図1：上から見た列
    pick = int(abs(C[:100] - C.mean(0)).sum(1).argmin()); a, b, h, w = make_range(pick); bur = buried(a, h, w); out["figure_range"] = pick
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 8.4), gridspec_kw={"height_ratios": [36, 16]})
    for ax, p, tt, yl in ((axes[0], a, "列を横から見る", 18), (axes[1], b, "列を端の方から見る", 8)):
        s = count(p, h, w); u = p / 1000
        for i in np.flatnonzero(s):
            ax.plot([0, u[i, 0]], [0, u[i, 1]], color=LIGHT, lw=0.9, zorder=1)
        for sel, col, mk, lab in ((s, BLUE, "o", "見える頂"), (~s & ~bur, GRAY, "o", "ほかの山に隠れた頂"), (bur, BROWN, "x", "埋もれた山")):
            ax.scatter(u[sel, 0], u[sel, 1], s=20 + h[sel] / 12 if mk == "o" else 40, color=col, marker=mk, label=lab, zorder=2)
        ax.scatter(0, 0, color=INK, marker="s", s=45, zorder=3); ax.text(0, yl * 0.12, "立つ所", ha="center", fontsize=9); ax.set_xlim(-2, 43); ax.set_ylim(-yl, yl); ax.set_aspect("equal")
        ax.set_title(f"{tt}：見える頂は{int(s.sum())}"); ax.set_ylabel("左右（km）")
    axes[1].set_xlabel("立つ所からの奥行き（km）"); axes[0].legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, f"a{ART}_range_map.png", SRC + f"。始めの100の列のうち、3つの数が平均にいちばん近い列（番号{pick}）。丸の大きさは山の高さ", y=0.03)

    # 図2：見る向きを少しずつ変える
    fig, ax = plt.subplots(figsize=(8, 4.4)); v = [e["seen"] for e in turn]
    ax.errorbar(range(7), v, [e["seen_half_width"] for e in turn], color=BLUE, marker="o", capsize=3)
    for i, u in enumerate(v):
        ax.text(i + 0.08, u + 0.35, fix(u), fontsize=9.5)
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{d}度" + ("\n（横から）" if d == 90 else "\n（端から）" if d == 0 else "") for d in TURNS]); ax.set_ylim(0, 10); ax.set_xlim(-0.3, 6.5)
    ax.set_xlabel("列と見る向きのなす角"); ax.set_ylabel("見える頂の数（20のうち）"); ax.set_title("見る向きを横から端へ変えていく（1,000の列の平均）"); save(fig, f"a{ART}_by_turn.png", SRC + "。縦の線は95%の幅", y=-0.04)

    # 図3：列の形を変える
    z = [m] + shape[:9]; fig, ax = plt.subplots(figsize=(9, 5.2)); y = np.arange(len(z))[::-1]
    ax.barh(y + 0.19, [e["seen_from_side"] for e in z], 0.36, color=BLUE, label="横から"); ax.barh(y - 0.19, [e["seen_from_end"] for e in z], 0.36, facecolor="white", edgecolor=BLUE, hatch="////", label="端から")
    for yy, e in zip(y, z):
        ax.text(max(e["seen_from_side"], e["seen_from_end"]) + 0.15, yy, fix(e["times"]) + "倍", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels(["主な場"] + [e["setting"] for e in shape[:9]]); ax.set_xlabel("見える頂の数（平均）"); ax.set_xlim(0, 13.5); ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.set_title(f"横から見える数は、端からの{fix(min(e['times'] for e in z))}〜{fix(max(e['times'] for e in z))}倍。列の細さと長さで動く"); save(fig, f"a{ART}_range_shape.png", SRC + "。主な場は2,000、ほかは400の列")
    write_json(out)


if __name__ == "__main__":
    main()
