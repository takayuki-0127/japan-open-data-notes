"""山の上に立った人から、ほかの頂がいくつ見えるかを、頂のまわりを歩く見方と、頂の1点から動かない見方で数える。

動かない見方では、自分の立つ山の丸い肩も、下の方に見える頂を隠す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 4051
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


RUNS, REDO_WALK, REDO_STILL, VARS = 1000, 500, 400, 400      # 主な値、作り直し1通り（歩く・動かない）、決まりを変えた確かめ
UP = 2.0                                                     # 頂から目までの高さ（m）
WHO = ("いちばん高い山", "真ん中の山", "いちばん低い山")
KEY = ("highest", "middle", "lowest")


def from_top(i, x, h, w, sh, up, own, step):
    """i 番目の山の頂から見る。見える（ほかの山の順）、見上げる角度、埋もれている"""
    m = np.arange(len(h)) != i
    s, a, _, b = look(x[i], h[i] + up, x[m], h[m], w[m], sh, step, wall=(x[i], h[i], w[i]) if own else None)
    return s, a, b


def gather(runs, own, up=UP, step=STEP, seed=FIELD_SEED, only=3, **k):
    """原ごとの、いちばん高い・真ん中・いちばん低い山の頂から見える数"""
    sh = k.get("shape", "round"); out = []
    for r in range(runs):
        x, h, w, _ = make_field(r, seed=seed, **k); q = np.flatnonzero(~buried(x, h, w, sh)); o = q[np.argsort(-h[q])]
        out.append([from_top(i, x, h, w, sh, up, own, step)[0].sum() for i in (o[0], o[len(o) // 2], o[-1])[:only]])
    return np.array(out, float)


def row(name, walk, still, **more):
    e = {**more, "setting": name, "fields": len(walk)}
    for tag, C in (("walk", walk), ("still", still)):
        for j, k in enumerate(KEY):
            e[f"{tag}_{k}"] = C[:, j].mean(); e[f"{tag}_{k}_half_width"] = mean_ci(C[:, j])["ci"]
    return e


def orders(C):
    return {"middle_more_than_highest_pct": 100 * (C[:, 1] > C[:, 0]).mean(), "lowest_more_than_highest_pct": 100 * (C[:, 2] > C[:, 0]).mean(), "lowest_more_than_highest_fields": int((C[:, 2] > C[:, 0]).sum()),
            "lowest_more_than_middle_pct": 100 * (C[:, 2] > C[:, 1]).mean()}


def why(runs=VARS):
    """ほかの頂が水平より下に見える割合と、足もとの丸い肩で見えなくなる角度の式との合い方（刻みは12.5m）"""
    down = [[], [], []]; same = tot = 0; limit = []; deeper = []; still = []; calc = []
    for r in range(runs):
        x, h, w, _ = make_field(r); q = np.flatnonzero(~buried(x, h, w)); o = q[np.argsort(-h[q])]
        for j, i in enumerate((o[0], o[len(o) // 2], o[-1])):
            s, a, b = from_top(i, x, h, w, "round", UP, False, STEP); down[j].append(100 * (a[~b] < 0).mean())
            if j == 0 and r < 100:
                s1, _, _ = from_top(i, x, h, w, "round", UP, False, 12.5); s2, _, _ = from_top(i, x, h, w, "round", UP, True, 12.5)
                th = np.rad2deg(2 * np.sqrt(UP * h[i] * LN2) / w[i]); f = s1 & (a > -th); same += int((f == s2)[~b].sum()); tot += int((~b).sum())
                limit.append(th); still.append(s2.sum()); calc.append(f.sum())
    return {"fields": runs, "looks_below_level_pct": {k: mean_ci(v) for k, v in zip(KEY, down)},
            "formula": {"fields": 100, "limit_deg_middle": q_inv(limit, 0.5), "counted_still": float(np.mean(still)), "formula_still": float(np.mean(calc)), "same_pct_of_peaks": 100 * same / tot}}


def main():
    out = {"field_check": checked()}
    W, S = gather(RUNS, False), gather(RUNS, True)
    out["main"] = {"walk": {k: mean_ci(W[:, j]) for j, k in enumerate(KEY)}, "still": {k: mean_ci(S[:, j]) for j, k in enumerate(KEY)}, "walk_orders": orders(W), "still_orders": orders(S)}
    out["main"]["lost_from_highest"] = mean_ci(W[:, 0] - S[:, 0]); out["main"]["kept_from_highest_pct"] = ratio(S[:, 0], W[:, 0], 100.0)
    rw, rs = [gather(REDO_WALK, False, seed=s) for s in SEEDS], [gather(REDO_STILL, True, seed=s) for s in SEEDS]
    out["remake"] = {"seeds": SEEDS, "fields_each_walk": REDO_WALK, "fields_each_still": REDO_STILL, "walk": {k: [c[:, j].mean() for c in rw] for j, k in enumerate(KEY)}, "still": {k: [c[:, j].mean() for c in rs] for j, k in enumerate(KEY)},
                     "still_middle_more_than_highest_pct": [orders(c)["middle_more_than_highest_pct"] for c in rs], "still_lowest_more_than_highest_pct": [orders(c)["lowest_more_than_highest_pct"] for c in rs],
                     "walk_lowest_more_than_highest_fields": [orders(c)["lowest_more_than_highest_fields"] for c in rw]}
    out["remake_range"] = {t: {k: span(out["remake"][t][k]) for k in KEY} for t in ("walk", "still")}

    both = lambda **k: (gather(VARS, False, **k), gather(VARS, True, **k)); at = (W[:VARS], S[:VARS])
    eyes = [row(f"目が頂の{int(u)}m上", *(at if u == UP else both(up=u)), eye_above_top_m=int(u)) for u in (2.0, 5.0, 10.0, 30.0, 100.0)]
    write_csv(RES / "eye_height.csv", eyes)
    grid = [row(f"高さ{int(a)}m・広がり{b}倍", *(at if (a, b) == (MID_H, WIDE) else both(mid=a, wide=b)), middle_height_m=int(a), width_times=b) for a in MIDS for b in WIDES]
    write_csv(RES / "height_and_width.csv", grid)
    shapes = [row(nm, *both(**k)) for nm, k in (("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")), ("頂は丸く裾がとても長い", dict(shape="tail")), ("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)))]
    write_csv(RES / "other_rules.csv", shapes)
    steps = []
    for s in (300.0, 150.0, 75.0, 50.0, 25.0, 12.5):
        c = S[:200, :1] if s == STEP else gather(200, True, step=s, only=1); a = W[:200, :1] if s == STEP else gather(200, False, step=s, only=1) if s >= 50 else None
        steps.append({"step_m": s, "fields": 200, "still_highest": c[:, 0].mean(), "still_highest_half_width": mean_ci(c[:, 0])["ci"], "walk_highest": "" if a is None else a[:, 0].mean()})
    write_csv(RES / "steps.csv", steps)
    out["eye_height"], out["height_and_width"], out["other_rules"], out["steps"], out["why"] = eyes, grid, shapes, steps, why()
    write_csv(DATA / "seen_per_field.csv", [{"field": r, **{f"walk_{k}": int(W[r, j]) for j, k in enumerate(KEY)}, **{f"still_{k}": int(S[r, j]) for j, k in enumerate(KEY)}} for r in range(RUNS)])

    # 図1：3つの山
    fig, ax = plt.subplots(figsize=(8, 4.6)); p = np.arange(3)
    for C, dx, col, lab in ((W, -0.19, BLUE, "頂のまわりを歩いて見わたす"), (S, 0.19, PURPLE, "頂の1点から動かない")):
        v = [mean_ci(C[:, j]) for j in range(3)]; ax.bar(p + dx, [e["value"] for e in v], 0.36, color=col, label=lab, yerr=[e["ci"] for e in v], error_kw=dict(ecolor=INK, capsize=3, lw=1))
        for q, e in zip(p + dx, v):
            ax.text(q, e["value"] + 1.3, fix(e["value"]), ha="center", fontsize=10)
    ax.set_xticks(p); ax.set_xticklabels(["いちばん高い山", "高さが真ん中の山", "いちばん低い山"]); ax.set_ylim(0, 60); ax.set_ylabel("見えるほかの頂の数（59のうち）"); ax.legend(fontsize=10, frameon=False, loc="upper right")
    ax.set_title(f"いちばん高い山から見える数は、歩くと{fix(W[:, 0].mean())}、動かないと{fix(S[:, 0].mean())}"); save(fig, f"a{ART}_three_mountains.png", SRC + "。1,000の原の平均。目は頂の2m上。縦の線は95%の幅")

    # 図2：目の高さ
    fig, ax = plt.subplots(figsize=(8, 4.6)); u = [e["eye_above_top_m"] for e in eyes]
    for j, (k, mk, ls) in enumerate(zip(KEY, ("o", "s", "^"), ("-", "--", ":"))):
        for t, col, lab in (("walk", BLUE, "歩く"), ("still", PURPLE, "動かない")):
            ax.errorbar(range(5), [e[f"{t}_{k}"] for e in eyes], [e[f"{t}_{k}_half_width"] for e in eyes], color=col, marker=mk, ls=ls, capsize=2, lw=1.6, mfc=col if j == 0 else "white", label=f"{WHO[j]}・{lab}")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{q}m" for q in u]); ax.set_ylim(0, 60); ax.set_xlabel("頂から目までの高さ"); ax.set_ylabel("見えるほかの頂の数（59のうち）"); ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="lower right")
    ax.set_title("目が高くなると、足もとの肩にさえぎられなくなる"); save(fig, f"a{ART}_eye_height.png", SRC + "。それぞれ400の原。縦の線は95%の幅")

    # 図3：足もとの肩（断面）
    H, wd = 1700.0, 4250.0; th = 2 * np.sqrt(UP * H * LN2) / wd; out["figure_section"] = {"height_m": H, "half_width_m": wd, "limit_deg": float(np.rad2deg(th))}
    s = np.linspace(0, 700, 400); g = H * fall(s ** 2, wd); fig, ax = plt.subplots(figsize=(8.5, 4.4)); ax.fill_between(s, g, H - 40, color=LIGHT); ax.plot(s, g, color=INK, lw=1)
    ax.plot([0], [H + UP], "o", color=INK, ms=6); ax.text(12, H + UP + 0.8, "目（頂の2m上）", fontsize=10); s1 = np.array([0, 700.0])
    ax.plot(s1, H + UP - s1 * np.tan(np.deg2rad(0.6)), color=BLUE, lw=1.8); ax.text(690, H + UP - 1.2, "水平より0.6度下の頂：見える", color=BLUE, ha="right", fontsize=10)
    q = np.tan(np.deg2rad(3.0)); hit = s[np.flatnonzero(g > H + UP - s * q)[0]]; ax.plot([0, hit], [H + UP, H + UP - hit * q], color=PURPLE, lw=1.8); s2 = np.array([hit, 550.0])
    ax.plot(s2, H + UP - s2 * q, color=PURPLE, lw=1.4, ls=":"); ax.text(20, H - 29, "水平より3度下の頂：動かないと、\n足もとの丸い肩にさえぎられる", color=INK, ha="left", fontsize=10)
    ax.set_xlim(-10, 700); ax.set_ylim(H - 34, H + 6); ax.set_xlabel("頂からの横の距離（m）"); ax.set_ylabel("高さ（m）"); ax.set_title("高さ1,700mの丸い山の頂のまわりを、横から見た断面")
    b = ax.get_position(); tall = (b.height * 4.4 / 40) / (b.width * 8.5 / 710)
    save(fig, f"a{ART}_shoulder_section.png", SRC + f"。縦は横の約{int(round_half_up(tall, 0))}倍に引きのばした")
    write_json(out)


if __name__ == "__main__":
    main()
