"""3773 真ん中の速さが同じ2m・4m・8m幅の川で、100m流れる間に一度でも岸で止まる葉は、何%ずつなのか？（流れる葉）

川幅だけを変えてでたらめな所から20,000枚ずつ放し、100m先に着くまでに一度でも止まった葉を数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, drift, follow, starts, band, by_length, speed_pct, mean_flow, field_check, rounded, FIELD_EXPECTED, LEAVES, DT, EDGE,
                    RES, DATA, save, GREEN, GRAY, INK, LIGHT)

SCENE = 3773
SRC = "出典：作成者が置いた架空のデータ（記事3773）。架空の小川の葉20,000枚ずつ、乱数の種 3773"
WIDTHS, GOAL = (2, 4, 8), 100
SOAK = 1e6                    # 帯に入ったらすぐ止まる割合。「帯に入った葉」を数えるのに使う
RULES = {"主な場": {}, "①ゆれ半分": dict(sway=.045), "②ゆれ2倍": dict(sway=.18), "③真ん中が平らな流れ": dict(shape=4),
         "④止まる割合2倍": dict(catch=.04), "⑤止まる時間2倍": dict(rest=120.), "⑥止まらない": dict(catch=0.)}


def note(b):
    """値・幅の下・幅の上をまとめて持つ"""
    return [float(v) for v in b]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def f1(x):
    """図の文字：四捨五入で小数1桁"""
    return f"{round_half_up(round(float(x), 9), 1):.1f}"


def remake(k):
    """作り直し k（1〜5）の種。0 は主な値の種"""
    return SCENE * 100 + k if k else SCENE


def flow_leaves(w, k=0, dt=DT, **kw):
    s = remake(k)
    return drift(starts("random", LEAVES, s, w), [s, w], (GOAL,), dt=dt, width=float(w), **kw)


def stopped(d):
    return note(band(lambda s: 100 * d["caught"][0, s].mean(), LEAVES))


def three_ways(t):
    """速さの読み方3通り（川の表の速さの平均の何%か）：100m÷時間の平均・1枚ごとの速さの平均・100m÷時間の真ん中の値"""
    mu = mean_flow()
    return {"by_mean_time": note(band(lambda s: speed_pct(t[s], GOAL), LEAVES)), "mean_of_each": note(band(lambda s: 100 * (GOAL / t[s]).mean() / mu, LEAVES)),
            "by_median_time": note(band(lambda s: 100 * GOAL / np.median(t[s]) / mu, LEAVES))}


def calc(w, **kw):
    kw = {k: v for k, v in kw.items() if k != "dt"}
    r = by_length("random", [GOAL], width=float(w), **kw)[0]
    return {"stopped_pct": 100 * (1 - r["never"]), "speed_pct": speed_pct(r["time"], GOAL, kw.get("shape", 2)), "rest_pct": 100 * r["rest"] / r["time"]}


def main():
    out = {"field_check": checked()}; n = LEAVES; keep = {}
    out["main"] = {}
    for w in WIDTHS:
        d = keep[w] = flow_leaves(w); t, r, c = d["time"][0], d["rest"][0], d["caught"][0]
        y0 = starts("random", n, SCENE, w); inside = w / 2 - np.abs(y0) < EDGE
        enter = flow_leaves(w, catch=SOAK, rest=1.)["caught"][0]
        out["main"][str(w)] = {
            "stopped_pct": stopped(d), "speed_pct": note(band(lambda s: speed_pct(t[s], GOAL), n)),
            "rest_pct": note(band(lambda s: 100 * r[s].sum() / t[s].sum(), n)), "mean_time": float(t.mean()), "calc": calc(w),
            "speed_pct_no_stop": float(speed_pct(flow_leaves(w, catch=0.)["time"][0], GOAL)),
            "start_in_band_pct": float(100 * inside.mean()), "stopped_from_band_pct": float(100 * c[inside].mean()),
            "stopped_from_outside_pct": float(100 * c[~inside].mean()),
            "enter_pct": note(band(lambda s: 100 * enter[s].mean(), n)), "enter_calc_pct": 100 * (1 - by_length("random", [GOAL], width=float(w), catch=SOAK)[0]["never"])}
    # ---- 速さの読み方3通り（主な場・止まらない場・作り直し） ----
    out["speed_ways"] = {str(w): three_ways(keep[w]["time"][0]) for w in WIDTHS}
    out["speed_ways_no_stop"] = {str(w): three_ways(flow_leaves(w, catch=0.)["time"][0]) for w in WIDTHS}
    out["speed_ways_remake"] = {str(k): {str(w): {q: v[0] for q, v in three_ways(flow_leaves(w, k)["time"][0]).items()} for w in WIDTHS} for k in range(1, 6)}
    s = {w: keep[w]["caught"][0] for w in WIDTHS}
    out["ratio"] = {f"{b}/{a}": note(band(lambda q: s[b][q].mean() / s[a][q].mean(), n)) for a, b in ((2, 4), (4, 8), (2, 8))}
    # ---- 帯を川幅の5%にそろえる ----
    out["edge_5pct"] = {str(w): {"edge_m": .05 * w, "stopped_pct": stopped(flow_leaves(w, edge=.05 * w)), "calc": calc(w, edge=.05 * w)} for w in WIDTHS}
    # ---- 作り直し・刻み・決まり ----
    pct = lambda d: float(100 * d["caught"][0].mean())
    out["remake"] = {str(k): {str(w): pct(flow_leaves(w, k)) for w in WIDTHS} for k in range(1, 6)}
    out["remake_edge_5pct"] = {str(k): {str(w): pct(flow_leaves(w, k, edge=.05 * w)) for w in WIDTHS} for k in range(1, 6)}
    out["step"] = {str(h): {str(w): pct(flow_leaves(w, dt=h)) for w in WIDTHS} for h in (.5, .25, .125)}
    out["rules"] = {name: {str(w): {"stopped_pct": pct(flow_leaves(w, **kw)), "calc_pct": calc(w, **kw)["stopped_pct"]} for w in WIDTHS} for name, kw in RULES.items()}
    dump(out, "a3773_main.json")
    M = out["main"]
    wcsv(RES / "by_width.csv", [{"width_m": w, **{k: M[str(w)][q][i] for k, q, i in (("stopped_pct", "stopped_pct", 0), ("stopped_band_low", "stopped_pct", 1),
         ("stopped_band_high", "stopped_pct", 2), ("speed_pct", "speed_pct", 0), ("rest_pct", "rest_pct", 0), ("enter_pct", "enter_pct", 0))},
         "stopped_calc_pct": M[str(w)]["calc"]["stopped_pct"], "stopped_edge_5pct": out["edge_5pct"][str(w)]["stopped_pct"][0]} for w in WIDTHS])
    wcsv(RES / "places.csv", [{"rule": k, **{f"width{w}m_pct": v[str(w)]["stopped_pct"] for w in WIDTHS}} for k, v in out["rules"].items()]
         + [{"rule": f"作り直し{k}", **{f"width{w}m_pct": v[str(w)] for w in WIDTHS}} for k, v in out["remake"].items()]
         + [{"rule": f"刻み{k}秒", **{f"width{w}m_pct": v[str(w)] for w in WIDTHS}} for k, v in out["step"].items()])
    wcsv(RES / "speed_ways.csv", [{"case": c, "width_m": w, "way": q, "speed_pct": out[key][str(w)][q][0], "speed_band_low": out[key][str(w)][q][1], "speed_band_high": out[key][str(w)][q][2]}
                                  for c, key in (("主な場", "speed_ways"), ("止まらない", "speed_ways_no_stop")) for w in WIDTHS for q in out[key][str(w)]])
    b = n // 20
    wcsv(DATA / "by_group.csv", [{"group": i + 1, **{f"width{w}m_stopped": int(s[w][i * b:(i + 1) * b].sum()) for w in WIDTHS},
                                  **{f"width{w}m_mean_time_s": float(keep[w]["time"][0, i * b:(i + 1) * b].mean()) for w in WIDTHS}} for i in range(20)])
    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(3)
    for j, (v, lab, kw) in enumerate((([M[str(w)]["stopped_pct"] for w in WIDTHS], "止まる帯はどの川も岸から20cm", dict(color=GREEN)),
                                      ([out["edge_5pct"][str(w)]["stopped_pct"] for w in WIDTHS], "止まる帯を川幅の5%にそろえる（10・20・40cm）", dict(color="white", edgecolor=GREEN, lw=1.8)))):
        ax.bar(x + (j - .5) * .38, [q[0] for q in v], width=.34, label=lab, **kw)
        for i, q in enumerate(v):
            ax.errorbar(i + (j - .5) * .38, q[0], yerr=err(q), color=INK, lw=1.1, capsize=3); ax.text(i + (j - .5) * .38, q[2] + 1, f"{f1(q[0])}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"川幅{w}m" for w in WIDTHS]); ax.set_ylim(0, 65); ax.set_ylabel("100mの間に一度でも止まった葉（%）")
    ax.set_title("広い川ほど止まる葉は少ない。帯を幅に合わせると差は縮む（この場）"); ax.legend(frameon=False, fontsize=10)
    save(fig, "a3773_stopped_by_width.png", SRC + "。細い縦線は平均の幅")
    # ---- 図2 ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.6, 4, 7]})
    for ax, w in zip(axes, WIDTHS):
        X, Y, H = follow(starts("random", 12, SCENE, w), [SCENE, w], 900, .25, width=float(w)); cnt = 0
        ax.axhspan(-w / 2, w / 2, color=LIGHT, alpha=.35, lw=0)
        for q in (-1, 1):
            ax.axhspan(min(q * w / 2, q * (w / 2 - EDGE)), max(q * w / 2, q * (w / 2 - EDGE)), facecolor="none", edgecolor=GRAY, hatch="////", lw=0)
        for i in range(12):
            go = X[:, i] <= GOAL; hit = go & H[:, i]; cnt += hit.any()
            ax.plot(X[go, i], Y[go, i], color=GREEN, lw=.7); ax.plot(X[0, i], Y[0, i], "o", color=GREEN, ms=4)
            first = hit & ~np.r_[False, hit[:-1]]; ax.plot(X[first, i], Y[first, i], "s", color=INK, ms=5)
        ax.set_ylim(-w / 2, w / 2); ax.set_xlim(0, GOAL); ax.set_ylabel("真ん中から（m）"); ax.set_title(f"川幅{w}m：見本の12枚のうち止まったのは{cnt}枚", fontsize=11.5)
    axes[2].set_xlabel("進んだ長さ（m）"); fig.tight_layout()
    save(fig, "a3773_sample_paths.png", SRC + "。見本は別に流した12枚（平均と同じ並びになる枚数を選んだ）。斜線は止まる帯、黒い四角は止まった所", y=-.01)
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True); names = list(RULES)
    for ax, w in zip(axes, WIDTHS):
        for i, k in enumerate(names):
            v = out["rules"][k][str(w)]["stopped_pct"]; ax.plot(v, i, "o", color=GREEN, ms=9 if i == 0 else 6); ax.text(v, i - .28, f"{f1(v)}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4))
        for k in out["remake"].values():
            ax.plot(k[str(w)], len(names), "o", color=GREEN, ms=4)
        ax.axvline(M[str(w)]["stopped_pct"][0], color=INK, lw=.8, ls=":"); ax.set_xlim(-4, 78); ax.set_title(f"川幅{w}m"); ax.set_xlabel("止まった葉（%）")
    axes[0].set_yticks(range(len(names) + 1)); axes[0].set_yticklabels(names + ["作り直し5通り"]); axes[0].set_ylim(len(names) + .5, -.7)
    fig.tight_layout(); save(fig, "a3773_places.png", SRC + "。決まりを1つだけ変えた値。点線は主な値")


if __name__ == "__main__":
    main()
