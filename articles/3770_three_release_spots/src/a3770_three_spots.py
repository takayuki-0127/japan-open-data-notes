"""3770 川幅の4分の1・真ん中・4分の3の3か所から放すのと、3等分した帯の真ん中の3か所から放すのとで、20m流した速さの平均は、本当の平均より何%ずつずれるのか？（流れる葉）

所ごとに20,000枚。速さは、20m÷時間の平均・1枚ごとの速さの平均・20m÷時間の真ん中の値の3通りの読み方で出し、3か所で平均する。
乱数の種は 3770。長さを変えて流し直す葉は、別の番号（11〜15）の乱数。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

RULES = [("ゆれ半分（1秒0.045m）", {"sway": 0.045}), ("ゆれ2倍（1秒0.18m）", {"sway": 0.18}),
         ("真ん中が平らな流れ（4乗）", {"shape": 4}), ("止まる割合2倍（1秒0.04）", {"catch": 0.04}),
         ("止まる時間2倍（平均120秒）", {"rest": 120.0}), ("止まらない（割合0）", {"catch": 0.0})]
STEPS = (0.5, 0.125, 0.0625)
MU = mean_flow()


def clean(v):
    """json に書く前に、丸めの端だけを落とす（小数10桁）"""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 10) if isinstance(v, (float, np.floating)) else v


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in keys])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(keys)}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def bars(ax, x, vals, **kw):
    """棒と幅の線。vals は [値, 下, 上] の並び"""
    v = np.array(vals, float)
    b = ax.bar(x, v[:, 0], **kw)
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    return b


SRC = "出典：作成者が置いた架空の小川に流した葉（乱数の種 3770）"
SPOTS = (0.0, -1.0, 1.0, -4 / 3, 4 / 3)          # 乱数の種の番号 1〜5 の順
LAYOUTS = {"quarter": (-1.0, 0.0, 1.0), "band_mid": (-4 / 3, 0.0, 4 / 3)}
JP = {"quarter": "川幅の4分の1・真ん中・4分の3", "band_mid": "3等分した帯の真ん中"}
WAYS = {"by_time": "20m÷時間の平均", "by_leaf": "1枚ごとの速さの平均", "by_mid": "20m÷時間の真ん中の値", "pooled": "3か所の葉をまとめて、長さ÷時間の平均"}


def release(key=3770, first=1, marks=(10, 20, 40), **kw):
    return {y: drift(np.full(LEAVES, y), [key, j], marks, **kw)["time"] for j, y in enumerate(SPOTS, first)}


def off(t, i, L, ys, way, s, shape=SHAPE):
    """3か所の速さの平均が、本当の平均から何%ずれるか"""
    if way == "by_time":
        return np.mean([speed_pct(t[y][i, s], L, shape) for y in ys]) - 100
    if way == "by_leaf":
        return 100 * np.mean([(L / t[y][i, s]).mean() for y in ys]) / mean_flow(shape) - 100
    if way == "by_mid":
        return 100 * np.mean([L / np.median(t[y][i, s]) for y in ys]) / mean_flow(shape) - 100
    return speed_pct(np.concatenate([t[y][i, s] for y in ys]), L, shape) - 100


def table(t, marks, shape=SHAPE):
    return {f"{L}m": {k: {w: band(lambda s: off(t, i, L, ys, w, s, shape), LEAVES) for w in WAYS}
                      for k, ys in LAYOUTS.items()} for i, L in enumerate(marks)}


def flat(name, tab):
    return {"case": name, **{f"{k}_{w}_pct": tab[k][w][0] for w in WAYS for k in LAYOUTS}}


def draw(out):
    """図を描く（results に書いた値から）"""
    tab, cases = {"20m": out["main_20m"]}, out["cases"]
    lengths, more = [r["m"] for r in out["calc"]], [int(k[:-1]) for k in out["more_lengths"]]
    style = {"quarter": dict(color=PURPLE, edgecolor=PURPLE), "band_mid": dict(color="white", edgecolor=PURPLE)}
    # ---- 図1：3通りの読み方 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ways = ("by_time", "by_leaf", "by_mid")
    for d, k in ((-0.2, "quarter"), (0.2, "band_mid")):
        v = [tab["20m"][k][w] for w in ways]
        bars(ax, np.arange(3) + d, v, width=0.36, linewidth=2, label=JP[k], **style[k])
        for x, q in zip(np.arange(3) + d, v):
            up = q[0] > 0
            ax.text(x, q[2] + 0.4 if up else q[1] - 0.4, ("+" if up else "") + show(q[0]) + "%", ha="center", va="bottom" if up else "top", fontsize=10.5)
    ax.axhline(0, color=INK, lw=1.2); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["20m÷時間の平均を\n3か所で平均", "1枚ごとの速さの平均を\n3か所で平均", "20m÷時間の真ん中の値を\n3か所で平均"])
    ax.set_ylim(-14, 27); ax.set_xlim(-0.6, 2.6); ax.set_ylabel("本当の平均からのずれ（%）")
    ax.set_title("どちらの置き方が0に近いかは、速さの読み方で変わる（20m）", pad=10); ax.legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, "a3770_two_ways.png", SRC + "。細い線は、葉を20組に分けて出した幅。0は川の表の速さの平均", y=-0.03)

    # ---- 図2：長さ ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, w, tt in zip(axes, ways, ("長さ÷時間の平均", "1枚ごとの速さの平均", "長さ÷時間の真ん中の値")):
        for k in LAYOUTS:
            fc = PURPLE if k == "quarter" else "white"
            v = [out["more_lengths"][f"{L}m"][k][w][0] for L in more]
            ax.plot(more, v, "o" if k == "quarter" else "s", color=PURPLE, mfc=fc, mew=1.6, ms=7, label=JP[k], zorder=3)
            if w == "by_time":
                ax.plot(lengths, [r[k + "_by_time_pct"] for r in out["calc"]], ":", color=INK, lw=1.3,
                        label="乱数を使わない計算" if k == "band_mid" else None)
            else:
                ax.plot(more, v, "-", color=PURPLE, lw=1, alpha=0.6)
        ax.axhline(0, color=INK, lw=1.2); ax.set_xlabel("流す長さ（m）"); ax.set_title(tt, fontsize=12); ax.set_xlim(0, 104)
    axes[0].set_ylabel("本当の平均からのずれ（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("どの読み方でも、流す長さでずれは変わる（3か所の平均）", y=1.01, fontsize=13)
    save(fig, "a3770_by_length.png", SRC + "。点は葉20,000枚ずつ（図1とは別の乱数で流した）")

    # ---- 図3：決まりを1つ変える ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    yy = np.arange(len(cases))[::-1]
    for ax, w, tt in zip(axes, ways, ("20m÷時間の平均", "1枚ごとの速さの平均", "20m÷時間の真ん中の値")):
        for k in LAYOUTS:
            v = [c[f"{k}_{w}_pct"] for c in cases]
            ax.plot(v, yy, "o" if k == "quarter" else "s", color=PURPLE, mfc=PURPLE if k == "quarter" else "white", mew=1.6, ms=7, label=JP[k])
            for a, b in zip(v, yy):
                ax.text(a, b + 0.2, ("+" if a > 0 else "") + show(a, 1), ha="center", va="bottom", fontsize=9,
                        bbox=dict(fc="white", ec="none", pad=0.6))
        ax.axvline(0, color=INK, lw=1.2); ax.set_title(tt, fontsize=12); ax.set_xlabel("本当の平均からのずれ（%）")
        ax.set_xlim(-21, 25); ax.set_ylim(-0.6, len(cases) - 0.2)
    axes[0].set_yticks(yy); axes[0].set_yticklabels([c["case"] for c in cases], fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.07), fontsize=10)
    fig.suptitle("置いた決まりを1つ変えたときの、20mでのずれ（3か所の平均）", y=1.0, fontsize=13)
    save(fig, "a3770_rules.png", SRC, y=-0.09)


def main():
    t0 = time.time()
    out = {"field_check": check()}
    marks = (10, 20, 40); t = release(); tab = table(t, marks)
    out["main_20m"] = tab["20m"]
    out["by_spot_20m"] = [{"from_center_m": y, "by_time_pct": speed_pct(t[y][1], 20),
                           "by_leaf_pct": 100 * (20 / t[y][1]).mean() / MU, "by_mid_pct": 100 * 20 / np.median(t[y][1]) / MU, "flow_only_pct": 100 * float(flow(y)) / MU} for y in SPOTS]
    out["center_only_20m"] = {w: band(lambda s: off(t, 1, 20, (0.0,), w, s), LEAVES) for w in ("by_time", "by_leaf", "by_mid")}
    out["flow_only"] = {k: 100 * float(np.mean(flow(np.array(ys)))) / MU - 100 for k, ys in LAYOUTS.items()}

    # ---- 1枚ずつ3か所から放した3枚で、川の速さを見たとき ----
    out["three_leaves"] = {}
    for k, ys in LAYOUTS.items():
        q = np.array([t[y][1] for y in ys]); a, b = (20 / q).mean(axis=0) / MU, 20 / q.mean(axis=0) / MU
        out["three_leaves"][k] = {"by_leaf_faster_pct": 100 * (a > 1).mean(), "by_time_faster_pct": 100 * (b > 1).mean()}

    # ---- 長さを変える（計算と、別の乱数で流した葉） ----
    lengths = (1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100); out["calc"] = []
    spot = {y: by_length(y, lengths) for y in SPOTS}
    for i, L in enumerate(lengths):
        r = {"m": L}
        for k, ys in LAYOUTS.items():
            v = np.array([spot[y][i]["time"] for y in ys])
            r[k + "_by_time_pct"] = 100 * np.mean(L / v) / MU - 100
            r[k + "_pooled_pct"] = 100 * L / v.mean() / MU - 100
        out["calc"].append(r)
    more = (5, 10, 20, 40, 60, 100); out["more_lengths"] = table(release(first=11, marks=more), more)

    # ---- 決まりを1つ変える・作り直し・刻み ----
    def run(name, key=3770, **kw):
        return flat(name, table(release(key, **kw), marks, kw.get("shape", SHAPE))["20m"])
    cases = [flat("主な場", tab["20m"])] + [run(k, **kw) for k, kw in RULES]
    remake = [run(f"作り直し{i}", 377000 + i) for i in range(1, 6)]
    steps = [run(f"刻み{d}秒", dt=d) for d in STEPS]
    out["cases"], out["remake"], out["steps"] = cases, remake, steps
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "case"}

    with open(RES / "a3770_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", cases + remake + steps)
    write_csv(RES / "calc_by_length.csv", out["calc"])
    write_csv(RES / "leaves_by_length.csv", [{"m": int(L[:-1]), "layout": JP[k], "way": WAYS[w].replace("20m÷", "長さ÷"),
              "off_pct": v[0], "off_pct_low": v[1], "off_pct_high": v[2]}
              for L, a in out["more_lengths"].items() for k, b in a.items() for w, v in b.items()])
    write_csv(DATA / "times_20m.csv", [{"leaf": j + 1, **{f"from_center_{n}_s": float(t[y][1, j]) for y, n in
              zip(SPOTS, ("0m", "minus1m", "plus1m", "minus1.333m", "plus1.333m"))}} for j in range(LEAVES)])

    draw(clean(out))
    print("秒", round(time.time() - t0, 1), "確かめの値", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
