"""見えている2つの頂の組のうち、本当は低い山の方が高く見える組の割合を数える。

見える頂の全部の組を数える。割合は、原ごとの割合の平均と、組を合わせた割合の2通りを出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 4052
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


RUNS, REDO, VARS = 2000, 1000, 400                           # 主な値、作り直し1通り、決まりを変えた確かめ
NEARLY = 0.05                                                # 角度の差がごく小さい組の線（度）
FAR_BINS, LOW_BINS = (1.0, 1.25, 1.5, 2.0, 3.0, np.inf), (0.0, 0.5, 0.8, 1.0)      # 距離の比（遠い方÷近い方）と、高さの比（低い方÷高い方）の区切り


def pairs(r, seed=FIELD_SEED, up=EYE, sink=True, step=STEP, shoulder=False, **k):
    """1つの原の、見える頂の全部の組。逆か、角度の差、距離の比、高さの比、低い方が近いか、低い方が目より低いか"""
    sh = k.get("shape", "round"); x, h, w, _ = make_field(r, seed=seed, **k); eye = stand(x, h, w, up=up, shape=sh)
    seen, ang, D, _ = look((0, 0), eye, x, h, w, sh, step, sink, shoulder=shoulder); v = np.flatnonzero(seen); i, j = np.triu_indices(len(v), 1); i, j = v[i], v[j]
    i, j = np.where(h[i] < h[j], i, j), np.where(h[i] < h[j], j, i)                # i が低い方、j が高い方
    return ang[i] > ang[j], abs(ang[i] - ang[j]), np.maximum(D[i], D[j]) / np.minimum(D[i], D[j]), h[i] / h[j], D[i] < D[j], ang[j] < 0


def gather(runs, **k):
    return [pairs(r, **k) for r in range(runs)]


def rate(P, pick=None):
    """逆の割合。原ごとの割合の平均と、全部の原の組を合わせた割合（どちらも%）"""
    f = pick or (lambda p: np.ones(len(p[0]), bool)); m = [f(p) for p in P]
    bad = np.array([(p[0] & q).sum() for p, q in zip(P, m)], float); n = np.array([q.sum() for q in m], float); ok = n > 0
    return {"by_field": mean_ci(100 * bad[ok] / n[ok]), "pooled": ratio(bad, n, 100.0), "pairs": int(n.sum()), "reversed": int(bad.sum()), "fields_with_pairs": int(ok.sum())}


def row(name, P, **more):
    a = rate(P); b = rate(P, lambda p: p[1] >= NEARLY)
    return {**more, "setting": name, "fields": len(P), "by_field_pct": a["by_field"]["value"], "by_field_half_width": a["by_field"]["ci"], "pooled_pct": a["pooled"]["value"],
            "by_field_without_near_ties_pct": b["by_field"]["value"], "pooled_without_near_ties_pct": b["pooled"]["value"]}


def main():
    out = {"field_check": checked()}
    P = gather(RUNS); al = rate(P); out["main"] = {**al, "pairs_per_field": al["pairs"] / RUNS, "without_near_ties": rate(P, lambda p: p[1] >= NEARLY)}
    out["main"]["near_ties_pct"] = 100 * (1 - out["main"]["without_near_ties"]["pairs"] / al["pairs"])
    per = np.array([100 * p[0].mean() for p in P]); out["main"]["per_field_q10_q50_q90"] = [q_inv(per, q) for q in (0.1, 0.5, 0.9)]
    out["main"]["fields_over_half"] = int((per > 50).sum())
    redo = [gather(REDO, seed=s) for s in SEEDS]; rr = [rate(p) for p in redo]
    out["remake"] = {"seeds": SEEDS, "fields_each": REDO, "by_field": [a["by_field"]["value"] for a in rr], "pooled": [a["pooled"]["value"] for a in rr]}
    out["remake_range"] = {"by_field": span(out["remake"]["by_field"]), "pooled": span(out["remake"]["pooled"])}
    big = rate([p for q in redo for p in q]); out["more_fields"] = {"fields": REDO * 5, **big}; del redo

    out["lower_is_nearer"] = rate(P, lambda p: p[4]); out["lower_is_farther"] = rate(P, lambda p: ~p[4])
    out["lower_is_farther_higher_above_eye_level"] = rate(P, lambda p: ~p[4] & ~p[5])
    out["reversed_with_lower_nearer_pct"] = 100 * out["lower_is_nearer"]["reversed"] / al["reversed"]
    out["heights_within_20pct"] = rate(P, lambda p: p[3] >= 0.8)
    table = []
    names = ("半分未満", "半分以上0.8倍未満", "0.8倍以上")
    for lo, hi, nm in [(0.0, 1.01, "全部")] + [(LOW_BINS[q], LOW_BINS[q + 1] + (0.01 if q == 2 else 0), names[q]) for q in range(3)]:
        for a, b in zip(FAR_BINS[:-1], FAR_BINS[1:]):
            q = rate(P, lambda p: (p[3] >= lo) & (p[3] < hi) & (p[2] >= a) & (p[2] < b))
            table.append({"lower_over_higher": nm, "far_over_near_from": a, "far_over_near_to": "" if np.isinf(b) else b, "pairs": q["pairs"], "share_of_pairs_pct": 100 * q["pairs"] / al["pairs"],
                          "reversed_pooled_pct": q["pooled"]["value"], "reversed_half_width": q["pooled"]["ci"]})
    write_csv(RES / "by_distance_ratio.csv", table); out["by_distance_ratio"] = table
    write_csv(DATA / "pairs_per_field.csv", [{"field": r, "pairs": len(p[0]), "reversed": int(p[0].sum()), "reversed_pct": per[r]} for r, p in enumerate(P)])

    grid = [row(f"高さ{int(m)}m・広がり{w}倍", gather(VARS, mid=m, wide=w), middle_height_m=int(m), width_times=w) for m in MIDS for w in WIDES]
    write_csv(RES / "height_and_width.csv", grid)
    other = [row(name, gather(VARS, **k)) for name, k in (("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)), ("目の高さ20m", dict(up=20.0)), ("目の高さ300m", dict(up=300.0)),
             ("目の高さ1,000m", dict(up=1000.0)), ("山30", dict(n=30)), ("山120", dict(n=120)), ("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")),
             ("頂は丸く裾がとても長い", dict(shape="tail")), ("遠い所の沈みなし", dict(sink=False)))]
    write_csv(RES / "other_rules.csv", other)
    steps = [row(f"見る線の刻み{s:g}m", gather(200, step=s)) for s in (300.0, 150.0, 75.0, 37.5)]; write_csv(RES / "steps.csv", steps)
    out["height_and_width"], out["other_rules"], out["steps"] = grid, other, steps
    out["shoulder_as_peak"] = {"fields": REDO, "peak_only": rate(P[:REDO]), "shoulder": rate(gather(REDO, shoulder=True))}

    # 図1：1つの原の、本当の高さと見上げる角度
    cnt = np.array([len(p[0]) for p in P[:100]]); want = al["by_field"]["value"]
    pick = int((abs(per[:100] - want) + abs(cnt - al["pairs"] / RUNS) / 20).argmin()); out["figure_field"] = pick
    x, h, w, _ = make_field(pick); seen, ang, D, _ = look((0, 0), stand(x, h, w), x, h, w); v = np.flatnonzero(seen)
    out["figure_field_values"] = {"seen": len(v), "pairs": int(cnt[pick]), "reversed_pct": per[pick]}
    big = D[v] < 15_000; mid = (D[v] >= 15_000) & (D[v] < 35_000); hi, lk = v[h[v].argmax()], v[ang[v].argmax()]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for sel, mk, lab in ((big, "o", "15kmより近い頂"), (mid, "s", "15〜35kmの頂"), (D[v] >= 35_000, "^", "35kmより遠い頂")):
        ax.scatter(h[v][sel], ang[v][sel], s=42, color=BLUE, marker=mk, label=lab, zorder=2)
    ax.scatter(h[hi], ang[hi], s=170, facecolors="none", edgecolors=ORANGE, lw=2, label="見える中で、本当にいちばん高い山", zorder=3)
    ax.scatter(h[lk], ang[lk], s=300, facecolors="none", edgecolors=GREEN, lw=2, label="いちばん高く見える頂", zorder=3)
    ax.set_xlim(0, h[v].max() * 1.12); ax.set_xlabel("本当の高さ（m）"); ax.set_ylabel("見上げる角度（度）"); ax.axhline(0, color=GRAY, lw=0.8); ax.legend(fontsize=9, frameon=False, loc="upper left", labelspacing=0.9)
    ax.set_ylim(min(ang[v].min(), 0) - 0.2, ang[v].max() * 1.6); ax.set_title(f"見える{len(v)}の頂。低い山の方が高く見える組は{fix(per[pick])}%")
    save(fig, f"a{ART}_one_field.png", SRC + f"。始めの100の原のうち、逆の割合と組の数が平均にいちばん近い原（番号{pick}）")

    # 図2：距離の比と高さの比
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); lab = ["1〜1.25倍", "1.25〜1.5倍", "1.5〜2倍", "2〜3倍", "3倍以上"]
    for nm, tx, mk, ls, fc in (("全部", "全部の組", "o", "-", BLUE), ("0.8倍以上", "低い方が、高い方の0.8倍以上", "^", "--", "white"), ("半分以上0.8倍未満", "半分以上0.8倍未満", "s", "-.", "white"), ("半分未満", "半分未満", "v", ":", "white")):
        z = [e for e in table if e["lower_over_higher"] == nm]
        ax.errorbar(range(5), [e["reversed_pooled_pct"] for e in z], [e["reversed_half_width"] for e in z], color=BLUE, marker=mk, ls=ls, mfc=fc, capsize=3, label=tx, lw=2.2 if nm == "全部" else 1.4)
    ax.axhline(50, color=GRAY, lw=1); ax.text(4.35, 51, "半々", color=GRAY, fontsize=9, ha="right"); ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_ylim(0, 78)
    ax.set_xlabel("遠い方の山までの距離は、近い方の何倍か"); ax.set_ylabel("低い山の方が高く見える組（%）"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("距離の差が大きい組ほど、順が逆に見えやすい"); save(fig, f"a{ART}_by_distance_ratio.png", SRC + "。2,000の原の組を合わせた割合。縦の線は95%の幅")

    # 図3：高さと広がり
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for m, mk, ls in zip(MIDS, ("o", "s", "^"), (":", "-", "--")):
        z = [e for e in grid if e["middle_height_m"] == m]
        ax.errorbar(np.array(WIDES) + (m - 700) / 20000, [e["by_field_pct"] for e in z], [e["by_field_half_width"] for e in z], color=BLUE, marker=mk, ls=ls, capsize=3, mfc=BLUE if m == MID_H else "white", label=f"高さの真ん中の値{int(m):,}m")
    ax.set_xticks(WIDES); ax.set_ylim(0, 42); ax.set_xlabel("山の広がり（半値の幅÷高さ、倍）"); ax.set_ylabel("低い山の方が高く見える組（%）"); ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.set_title("山が高く広いほど、逆に見える組は増える"); save(fig, f"a{ART}_height_and_width.png", SRC + "。それぞれ400の原。縦の線は95%の幅")
    write_json(out)


if __name__ == "__main__":
    main()
