"""3819 ゆれる棒のいちばん速い瞬間の速さは、1回りの平均の速さの何倍なのか？（四つの棒の仕掛け）

回す棒を0.5度ずつ進め、ゆれる棒の速さ（向きは付けない）のいちばん大きい値÷1回りの平均を数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, round_half_up, q_inv, tight, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS,
                    RES, DATA, save, STEPS, swing, go_back_ratio, turn, speed, by_batch, median_band, share_band,
                    BLUE, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3819）。架空の四つの棒の仕掛け20,000組、乱数の種 3813"
CHANGES = {"10〜20cmの棒だけ": dict(low=10., high=20.), "2〜20cmの棒": dict(low=2., high=20.), "短い棒ほど出やすい": dict(how="short"),
           "1cmおきの長さだけ": dict(how="whole"), "きつい所のない組だけ": dict(only=True), "8〜12cmの棒だけ": dict(low=8., high=12.)}


def place(seed=FIELD_SEED, only=False, **kw):
    """決まりを1つ変えた場の組。400,000組から選び直す（先頭の200,000組は主な場と同じ乱数）"""
    q = field(seed, draws=DRAWS * 2, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def med(x):
    return float(q_inv(x, 0.5))


def pct(h):
    return float(np.mean(h) * 100)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def fastest(q, steps=STEPS):
    """いちばん速い瞬間÷1回りの平均、その瞬間は近い側へ動いているか（1か0）"""
    def f(p):
        v = speed(p, *turn(p, steps)); i = np.abs(v).argmax(1); w = v[np.arange(len(p)), i]
        return np.abs(w) / (2 * swing(p) / 360), (w > 0).astype(float)
    x, up = by_batch(f, q); return x, up > 0


def to_near(q):
    """遠い側の端から近い側の端まで動く間に、回す棒が進む角度（度。残りの360度までが戻り）。式で出る"""
    a, b, c, d = q.T
    g = lambda r: np.degrees(np.arccos((d * d + r * r - c * c) / (2 * d * r)))
    return 180 + g(b - a) - g(b + a)


def summary(q, steps=STEPS):
    x = fastest(q, steps)[0]
    return {"median": med(x), "p10": float(q_inv(x, .1)), "p90": float(q_inv(x, .9)), "sets": len(q)}


def order(x):
    return np.argsort(np.argsort(x))


def main():
    out = {"field_check": checked()}
    q = field(); x, up = fastest(q); r = go_back_ratio(q); t = tight(q); go = to_near(q); short_up = go < 180
    out["main"] = {**summary(q), "band": median_band(x), "min": float(x.min()), "upto2": pct(x <= 2), "over5": pct(x > 5), "over5_band": share_band(x > 5), "below_wave_sets": int((x < np.pi / 2).sum()),
                   "tight_median": med(x[t]), "loose_median": med(x[~t]), "wave": float(np.pi / 2)}
    # ---- 行きと帰りの時間との違い ----
    m = (r > 1.45) & (r < 1.55); n = r <= 1.1
    out["go_back"] = {"order_corr": float(np.corrcoef(order(x), order(r))[0, 1]), "same_time_sets": int(n.sum()), "same_time_median": med(x[n]), "r15_sets": int(m.sum()), "r15_median": med(x[m]), "r15_p10": float(q_inv(x[m], .1)), "r15_p90": float(q_inv(x[m], .9))}
    # ---- いちばん速い瞬間は、短い方の片道にあるか ----
    hit = up == short_up; part = np.where(up, go, 360 - go); own = x * part / 180
    out["which_way"] = {"in_short": pct(hit), "in_short_band": share_band(hit), "in_long_sets": int((~hit).sum()), "in_long_ratio_max": float(r[~hit].max()), "in_long_ratio_median": med(r[~hit]),
                        "in_short_when_over11": pct(hit[r > 1.1]), "in_short_when_over15": pct(hit[r > 1.5]), "long_when_over15_sets": int((~hit & (r > 1.5)).sum()), "own_mean_median": med(own), "formula_gap": float(np.abs(np.maximum(go, 360 - go) / np.minimum(go, 360 - go) - r).max())}
    out["steps"] = {str(s): summary(q, s) for s in (360, 720, 1440, 2880)}
    y = fastest(q, 2880)[0]; out["steps_gap"] = {"over1pct_sets": int((np.abs(y / x - 1) > .01).sum()), "max_pct": float(np.abs(y / x - 1).max() * 100)}
    out["remake"] = {str(k): summary(field(FIELD_SEED * 100 + k)) for k in range(1, 6)}
    out["places"] = {k: summary(place(**kw)) for k, kw in CHANGES.items()}
    out["figure_set"] = {"bars": q[1].tolist(), "peak": float(x[1]), "go_back": float(r[1])}
    dump(out, "a3819_main.json")
    wcsv(RES / "places.csv", [{"rule": k, **v} for k, v in [("主な場", summary(q))] + list(out["places"].items()) + [("作り直し" + k, v) for k, v in out["remake"].items()]])
    wcsv(RES / "steps.csv", [{"steps_per_turn": int(k), **v} for k, v in out["steps"].items()])
    h, edge = np.histogram(x, bins=np.arange(1.4, 10.01, .2))
    wcsv(DATA / "peak_counts.csv", [{"peak_from": float(a), "peak_to": float(a + .2), "sets": int(k)} for a, k in zip(edge, h)] + [{"peak_from": float(edge[-1]), "peak_to": float(x.max()), "sets": int((x > edge[-1]).sum())}])
    # ---- 図1 ----
    p = q[1:2]; v = np.abs(speed(p, *turn(p, 2880)))[0] / (2 * swing(p)[0] / 360); tm = np.arange(2880) / 28.8
    k = int(np.argmin(v)); v = np.roll(v, -k); fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(tm, v, color=BLUE, lw=2.4, label="ゆれる棒の速さ（2組目）"); ax.plot(tm, np.pi / 2 * np.abs(np.sin(tm / 100 * 2 * np.pi)), color=INK, ls=":", lw=1.6, label="なめらかな波の往復（式）"); ax.axhline(1, color=GRAY, lw=1.2, label="1回りの平均")
    i = int(v.argmax()); ax.plot(tm[i], v[i], "o", color=BLUE, ms=8); ax.text(tm[i] + 2, v[i], f"いちばん速い瞬間 {show(v[i])}倍", va="center", fontsize=10.5)
    ax.set_xlim(0, 100); ax.set_ylim(0, v.max() * 1.25); ax.set_xlabel("回す棒を1回りさせる時間（%。片方の端から）"); ax.set_ylabel("速さ（平均の何倍か。向きは付けない）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("回す棒が同じ速さでも、ゆれる棒は速くなったり止まったりする"); save(fig, "a3819_one_turn.png", SRC + "。2組目を描いた（行きと帰りの差が見える組を選んだ）")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5)); ax = axes[0]; ax.bar(edge[:-1] + .1, h, width=.185, color=LIGHT, label="仕掛けの数")
    ax.axvline(np.pi / 2, color=INK, ls=":", lw=1.5, label="なめらかな波 1.57倍（式）"); ax.axvline(med(x), color=BLUE, lw=2, label=f"真ん中の値 {show(med(x))}倍"); ax.set_xlim(1.2, 10); ax.legend(frameon=False, fontsize=9.5)
    ax.text(9.95, h.max() * .13, f"10倍より大きい組が\nほかに{int((x > edge[-1]).sum()):,}組", ha="right", fontsize=9.5); ax.set_xlabel("いちばん速い瞬間÷平均（倍）"); ax.set_ylabel("仕掛けの数（20,000組のうち）"); ax.set_title("この場の20,000組の散らばり")
    ax = axes[1]; ax.plot(r[:3000], x[:3000], ".", color=LIGHT, ms=4, label="仕掛け1組（先頭の3,000組）"); cut = [1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5]
    mm = [med(x[(r > a) & (r <= b)]) for a, b in zip(cut, cut[1:])]; ax.plot([(a + b) / 2 for a, b in zip(cut, cut[1:])], mm, "o-", color=BLUE, label="区切りごとの真ん中の値（全部の組）")
    ax.set_xlim(1, 5); ax.set_ylim(0, 14); ax.set_xlabel("行きと帰りの時間の、長い方÷短い方（倍）"); ax.set_ylabel("いちばん速い瞬間÷平均（倍）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5); ax.set_title("時間の比が同じでも、速さの比は散らばる")
    fig.tight_layout(); save(fig, "a3819_spread.png", SRC + "。右の図は、横5倍・縦14倍までを描いた")
    # ---- 図3 ----
    rows = [("主な場（5〜20cm）", out["main"], BLUE)] + [(k, v, GRAY) for k, v in out["places"].items()]
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for i, (k, v, c) in enumerate(rows):
        ax.barh(i, v["median"], color=c, height=.6); ax.text(v["median"] + .1, i, show(v["median"]) + "倍", va="center", fontsize=10)
    for v in out["remake"].values(): ax.plot(v["median"], 0, "o", color="white", mec=INK, ms=4, zorder=5)
    ax.axvline(np.pi / 2, color=INK, ls=":", lw=1.4); ax.set_yticks(range(len(rows))); ax.set_yticklabels([k[0] for k in rows]); ax.invert_yaxis(); ax.set_xlim(0, 9); ax.set_xlabel("いちばん速い瞬間÷平均の、真ん中の値（倍）")
    ax.set_title("長さの近い棒だけで作ると、いちばん速い瞬間はずっと速くなる"); save(fig, "a3819_places.png", SRC + "。白い丸は場を作り直した5通り。点線は、なめらかな波の1.57倍（式）")


if __name__ == "__main__":
    main()
