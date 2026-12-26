"""3776 真ん中から放した葉のうち、岸から50cm以内にいる葉は、1分後・5分後・20分後に何%ずつで、始めから均しく放した葉の割合に何分後に並ぶのか？（流れる葉）

葉を20分のあいだ外さずに追い、1分ごとに、左右どちらかの岸から50cm以内にいる葉（止まっている葉も入れる）を数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, follow, starts, band, by_time, field_check, rounded, FIELD_EXPECTED, LEAVES, WIDTH, EDGE, CATCH, REST, DT,
                    RES, DATA, save, BLUE, GREEN, GRAY, INK, LIGHT)

SCENE = 3776
SRC = "出典：作成者が置いた架空のデータ（記事3776）。架空の小川の葉20,000枚ずつ、乱数の種 3776"
NEAR, MINUTES, KINDS = .5, 20, {"center": "真ん中から放した葉", "random": "均しく放した葉"}
COLOR, LIMITS = {"center": BLUE, "random": GREEN}, (1, 2, 5)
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


def near_bank(k=0, n=LEAVES, first=1, **kw):
    """放し方ごとの、1分ごとに岸から50cm以内にいるか・止まっているか［分×葉］"""
    s = remake(k); r = {}
    for j, q in enumerate(KINDS):
        _, y, h = follow(starts(q, n, s), [s, first + j], 60 * MINUTES, 60, **kw); r[q] = (WIDTH / 2 - np.abs(y) < NEAR, h)
    return r


def first_time(gap, limit, unit=1.):
    """差が limit（ポイント）以内になる最初の時刻。無ければ None"""
    i = np.nonzero(np.asarray(gap) <= limit)[0]
    return float(i[0] * unit) if len(i) else None


def shares(z):
    s = {q: 100 * z[q][0].mean(1) for q in KINDS}; gap = s["random"] - s["center"]
    return {**{q: [float(v) for v in s[q]] for q in KINDS}, "gap": [float(v) for v in gap], "line_min": {str(x): first_time(gap, x) for x in LIMITS}}


def calc(minutes=30, **kw):
    kw = {k: v for k, v in kw.items() if k != "shape"}      # 時間で数える横の動きは、流れの形に関わらない
    c, r = (100 * by_time(q, 60 * minutes, NEAR, **kw) for q in KINDS); g = r - c
    return {"center": [float(v) for v in c[::60]], "random": [float(v) for v in r[::60]], "line_min": {str(x): first_time(g, x, 1 / 60) for x in LIMITS},
            "center_reach_25pct_min": first_time(-c, -25, 1 / 60), "sec": (c, r)}


def main():
    out = {"field_check": checked()}; n = LEAVES; z = near_bank(); s = shares(z); K = calc(); cs, rs = K.pop("sec")
    out["main"] = {q: {str(m): note(band(lambda a: 100 * z[q][0][m, a].mean(), n)) for m in (0, 1, 2, 5, 10, 20)} for q in KINDS}
    out["by_minute"] = s; out["calc"] = K
    out["held_pct"] = {q: {str(m): float(100 * z[q][1][m].mean()) for m in (0, 1, 5, 20)} for q in KINDS}
    c = CATCH * REST * 2 * EDGE / WIDTH; out["last_share_pct"] = 100 * (2 * NEAR / WIDTH + c) / (1 + c)
    out["calc_check"] = {"cells200": calc(cells=200)["line_min"], "dt0.125": calc(dt=.125)["line_min"]}
    # ---- 葉を5倍に ----
    out["leaves100k"] = {str(k): shares(near_bank(k, 5 * n, 3)) for k in range(4)}
    # ---- 作り直し・刻み・決まり ----
    out["remake"] = {str(k): shares(near_bank(k)) for k in range(1, 6)}
    out["step"] = {str(h): s if h == DT else shares(near_bank(dt=h)) for h in (.5, .25, .125, .0625)}
    out["rules"] = {}
    for name, kw in RULES.items():
        w = shares(near_bank(**kw)) if kw else s; v = calc(**kw); v.pop("sec")
        out["rules"][name] = {"leaves": {q: {str(m): w[q][m] for m in (1, 5, 20)} for q in KINDS}, "leaves_line_min": w["line_min"], "calc": {q: {str(m): v[q][m] for m in (1, 5, 20, 30)} for q in KINDS},
                              "calc_line_min": v["line_min"], "center_reach_25pct_min": v["center_reach_25pct_min"]}
    # ---- 数えた差と計算の差が、5〜20分後でいちばん離れた大きさ（主な種と作り直し1〜3） ----
    off = lambda v: float(max(abs(v["gap"][m] - (K["random"][m] - K["center"][m])) for m in range(5, MINUTES + 1)))
    out["farthest_from_calc"] = {"20000": max(off(v) for v in [s] + [out["remake"][str(k)] for k in (1, 2, 3)]), "100000": max(off(v) for v in out["leaves100k"].values())}
    dump(out, "a3776_main.json")
    wcsv(RES / "by_minute.csv", [{"minute": m, **{f"{q}_pct": s[q][m] for q in KINDS}, "gap_points": s["gap"][m], **{f"{q}_calc_pct": K[q][m] for q in KINDS}, "gap_calc_points": K["random"][m] - K["center"][m]} for m in range(MINUTES + 1)])
    wcsv(RES / "places.csv", [{"rule": k, **{f"center_{m}min_pct": v["leaves"]["center"][str(m)] for m in (1, 5, 20)}, "random_20min_pct": v["leaves"]["random"]["20"], "within2_calc_min": v["calc_line_min"]["2"]} for k, v in out["rules"].items()])
    wcsv(RES / "line_minutes.csv", [{"run": a, "leaves": b, **{f"within{x}_min": "20分で届かない" if v["line_min"][str(x)] is None else v["line_min"][str(x)] for x in LIMITS}}
                                    for a, b, v in [("主な場", n, s)] + [("作り直し" + k, n, v) for k, v in out["remake"].items()] + [(f"刻み{k}秒", n, v) for k, v in out["step"].items() if k != str(DT)]
                                    + [("5倍の葉" + ("" if k == "0" else "・作り直し" + k), 5 * n, v) for k, v in out["leaves100k"].items()]])
    wcsv(DATA / "count_by_minute.csv", [{"minute": m, **{f"{q}_near_bank": int(z[q][0][m].sum()) for q in KINDS}, **{f"{q}_held": int(z[q][1][m].sum()) for q in KINDS}} for m in range(MINUTES + 1)])
    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); t = np.arange(60 * MINUTES + 1) / 60
    for q, v in (("random", rs), ("center", cs)):
        ax.plot(t, v[:len(t)], ":", color=INK, lw=1.3, label="乱数を使わない計算" if q == "center" else None); ax.plot(range(MINUTES + 1), s[q], "o", color=COLOR[q], ms=6, label=KINDS[q] + "（数えた）")
    for m in (1, 5, 20):
        v = out["main"]["center"][str(m)][0]; ax.annotate(f"{m}分後 {f1(v)}%", (m, v), xytext={1: (1.4, v - .7), 5: (5.3, v - 2.4), 20: (20.2, v - 3)}[m], ha="left" if m < 20 else "right", fontsize=10, color=INK, bbox=dict(fc="white", ec="none", pad=.5), zorder=4)
    x = K["line_min"]["2"]; ax.axvline(x, color=GRAY, lw=1); ax.text(x + .15, 1, f"差が2ポイント以内になる\n約{x:.0f}分（計算）", fontsize=9.5)
    ax.set_xlim(-.4, 20.5); ax.set_xticks(range(0, 21, 2)); ax.set_ylim(0, 40); ax.set_xlabel("放してからの時間（分）"); ax.set_ylabel("岸から50cm以内にいる葉（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, .12)); ax.set_title("真ん中から放した葉は、この場では7分ほどで均しく放した葉に並ぶ")
    save(fig, "a3776_share_by_minute.png", SRC + "。葉は1分ごとに数えた")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, many, tt, n5 in ((axes[0], [s] + list(out["remake"].values()), "葉20,000枚ずつ", True), (axes[1], list(out["leaves100k"].values()), "葉100,000枚ずつ（5倍）", False)):
        for i, v in enumerate(many):
            ax.plot(range(MINUTES + 1), v["gap"], "-o", color=BLUE, lw=.7, ms=3, alpha=.75, label=("数えた差（主な種と作り直し5通り）" if n5 else "数えた差（主な種と作り直し3通り）") if i == 0 else None)
        ax.plot(t, (rs - cs)[:len(t)], ":", color=INK, lw=2, label="乱数を使わない計算"); ax.axhline(2, color=GRAY, lw=1); ax.text(20.3, 2.12, "2ポイント", ha="right", fontsize=9); ax.axhline(0, color=INK, lw=.7)
        a = sorted(v["line_min"]["2"] for v in many); ax.set_title(f"{tt}：2ポイント以内は{a[0]:.0f}〜{a[-1]:.0f}分" if a[0] != a[-1] else f"{tt}：2ポイント以内は{a[0]:.0f}分"); ax.set_xlim(3.8, 20.5); ax.set_ylim(-1.5, 9); ax.set_xticks(range(4, 21, 2)); ax.set_xlabel("放してからの時間（分）")
    axes[0].set_ylabel("均しく放した葉との差（ポイント）"); axes[0].legend(frameon=False, fontsize=9.5); axes[1].legend(frameon=False, fontsize=9.5); fig.tight_layout(); save(fig, "a3776_gap_wobble.png", SRC + "。4分より前は枠の外（差が大きい）")
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]}); names = list(RULES); ax = axes[0]
    for i, k in enumerate(names):
        for m, mk in ((1, "^"), (5, "s"), (20, "o")):
            v = out["rules"][k]["leaves"]["center"][str(m)]; ax.plot(v, i, mk, color=BLUE, ms=8 if i == 0 else 6, label=f"{m}分後" if i == 0 else None); near = out["rules"][k]["leaves"]["center"]["20"] - out["rules"][k]["leaves"]["center"]["5"] < 2; ax.text(v, i - .3, f1(v), ha="center" if m == 1 or not near else ("right" if m == 5 else "left"), fontsize=8.5)
        v = out["rules"][k]["calc_line_min"]["2"]; axes[1].plot(v, i, "o", color=INK, ms=9 if i == 0 else 6); axes[1].text(v, i - .3, f"{f1(v)}分", ha="center", fontsize=9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_ylim(len(names) - .5, -.8); ax.set_xlim(-2, 50); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_xlabel("真ん中から放した葉のうち、岸から50cm以内（%）"); ax.set_title("1分後・5分後・20分後の割合")
    axes[1].set_xlim(0, 30); axes[1].set_xlabel("差が2ポイント以内になる時刻（分、計算）"); axes[1].set_title("均しく放した葉に並ぶ時刻"); fig.tight_layout()
    save(fig, "a3776_places.png", SRC + "。決まりを1つだけ変えた値")


if __name__ == "__main__":
    main()
