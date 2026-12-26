"""3814 回す棒を1割・2割長くすると、1回りできなくなる仕掛けは何%ずつで、回れる仕掛けのゆれ幅は何倍ずつに広がるのか？（四つの棒の仕掛け）

1回りできて反対側がゆれる20,000組の、回す棒だけを長くして数える。角度の刻みは使わない（ゆれ幅は式で出る）。
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_bars, some_bar_turns, hand_bar_turns, swings, field, swing, ends, turn, tight, share_band, median_band, median_ratio_band, q_inv,
                    field_check, rounded, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS, LOW, HIGH, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

NO = 3814
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の四つの棒の仕掛け、乱数の種 {FIELD_SEED}"
PLACES = {"長さ10〜20cm": dict(low=10., high=20.), "長さ2〜20cm": dict(low=2., high=20.), "短い棒ほど出やすい": dict(how="short"),
          "1cmおきの長さだけ": dict(how="whole"), "きつい角度のない組だけ": dict(only=True), "長さ8〜12cm": dict(low=8., high=12.)}


def med(x):
    return float(q_inv(x, .5)) if len(x) else float("nan")


def pc(h):
    return 100 * float(np.mean(h)) if len(h) else float("nan")


def nd(x, n=2):
    """図の字：四捨五入"""
    return f"{Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)}"


def sets_of(k=0, only=False, **kw):
    """主に見る組。k=0 は主な場、1〜5 は作り直し。only＝きつい角度（30度より小さいか150度より大きい所）のない組だけ"""
    more = bool(kw) or only
    q = field(FIELD_SEED * 100 + k if k else FIELD_SEED, draws=DRAWS * 2 if more else DRAWS, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def span(rows, key):
    v = [r[key] for r in rows]
    return [min(v), max(v)]


def pins(q1, deg):
    """1組の、回す棒が deg 度のときの4つのピンの位置（台の左、回す棒の先、ゆれる棒の先、台の右）"""
    t, link, out = turn(q1[None, :], 720); i = int(round(deg * 2)) % 720; a, b, c, d = q1
    return np.array([[0, 0], [a * np.cos(t[i]), a * np.sin(t[i])], [d + c * np.cos(out[0, i]), c * np.sin(out[0, i])], [d, 0]])


def draw_set(ax, q1, deg, alpha=1.0, lw=6, names=False):
    p = pins(q1, deg)
    for i, (c, n) in enumerate(((ORANGE, "回す棒"), (GREEN, "つなぐ棒"), (BLUE, "ゆれる棒"), (BROWN, "台の棒"))):
        e = p[[i, (i + 1) % 4]]; ax.plot(e[:, 0], e[:, 1], color=c, lw=lw, alpha=alpha, solid_capstyle="round", label=n if names else None, zorder=2)
    ax.plot(p[:, 0], p[:, 1], "o", color="white", mec=INK, ms=6, alpha=alpha, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")


UPS = (1.05, 1.1, 1.2, 1.3)


def longer(q, up):
    """回す棒を up 倍にする。返り値：手で1回りできるか、反対側がゆれるか、（ゆれる組の）前と後のゆれ幅"""
    p = q * [up, 1, 1, 1]; ok = swings(p)
    return hand_bar_turns(p), ok, swing(q[ok]), swing(p[ok])


def short(q):
    r = {}
    for up in (1.1, 1.2):
        h, ok, s0, s1 = longer(q, up); r[f"stop{round(up * 100 - 100)}"] = pc(~h); r[f"ratio{round(up * 100 - 100)}"] = med(s1 / s0)
    return r


def many():
    """別の種（99）で2,000,000回引いた、10倍あまりの組"""
    q = draw_bars(99, 2_000_000); return q[swings(q)]


def main():
    out = {"field_check": checked()}; q = sets_of(); s = swing(q); out["start_median_swing"] = med(s); out["ups"] = {}
    for up in UPS:
        h, ok, s0, s1 = longer(q, up); x = s1 / s0
        out["ups"][str(round(up * 100 - 100))] = {"stop": share_band(~h), "both_turn": share_band(h & ~ok), "still_swings": int(ok.sum()), "ratio": median_band(x), "ratio_min": float(x.min()),
            "ratio_max": float(x.max()), "ratio_q10": float(q_inv(x, .1)), "ratio_q90": float(q_inv(x, .9)), "added_deg": median_band(s1 - s0), "over_length_pct": pc(x > up),
            "naive_ratio": med(s1) / med(s), "start_swing_left": med(s0), "start_swing_stopped": med(s[~h]), "end_swing_left": med(s1)}
    big = many(); calm = big[~tight(big)]; out["other_seed"] = {"sets": len(big), "calm_sets": len(calm), "calm_stop10": int((~longer(calm, 1.1)[0]).sum()), "calm_stop20": int((~longer(calm, 1.2)[0]).sum())}
    for up in (1.1, 1.2):
        h, ok, s0, s1 = longer(big, up); out["other_seed"].update({f"stop{round(up * 100 - 100)}": pc(~h), f"ratio_min{round(up * 100 - 100)}": float((s1 / s0).min()), f"not_over_length{round(up * 100 - 100)}": int((s1 / s0 <= up).sum()), f"still_swings{round(up * 100 - 100)}": int(ok.sum())})
    out["calm_sets"] = len(sets_of(only=True))
    # 始めのゆれ幅で分けた、回れなくなる割合
    cut = (0, 40, 60, 80, 100, 120, 180); h1, h2 = longer(q, 1.1)[0], longer(q, 1.2)[0]
    out["by_start_swing"] = [{"from_deg": a, "to_deg": b, "sets": int(((s >= a) & (s < b)).sum()), "stop10": pc(~h1[(s >= a) & (s < b)]), "stop20": pc(~h2[(s >= a) & (s < b)])} for a, b in zip(cut, cut[1:])]
    out["places"] = {"主な場（5〜20cm）": short(q), **{n: short(sets_of(**kw)) for n, kw in PLACES.items()}}
    out["remake"] = [short(sets_of(k)) for k in range(1, 6)]; out["remake_range"] = {n: span(out["remake"], n) for n in out["remake"][0]}
    dump(out)
    wcsv(RES / "places.csv", [{"rule": n, **x} for n, x in out["places"].items()] + [{"rule": f"作り直し{i + 1}", **x} for i, x in enumerate(out["remake"])])
    wcsv(RES / "by_start_swing.csv", out["by_start_swing"])
    rows = []
    for i in range(1000):
        r = {"no": i + 1, "swing_before_deg": float(s[i])}
        for up in (1.1, 1.2):
            p = q[i:i + 1] * [up, 1, 1, 1]; n = round(up * 100 - 100); r[f"state_{n}pct_longer"] = "ゆれる" if swings(p)[0] else "反対側も1回り" if hand_bar_turns(p)[0] else "回れない"
            r[f"swing_{n}pct_longer_deg"] = float(swing(p)[0]) if swings(p)[0] else ""
        rows.append(r)
    wcsv(DATA / "first_1000_sets.csv", rows)

    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4)); xs = [5, 10, 20, 30]; U = [out["ups"][str(x)] for x in xs]
    ax = axes[0]
    for x, u in zip(xs, U):
        ax.bar(x, u["stop"][0], width=3.4, color=PURPLE); ax.errorbar(x, u["stop"][0], yerr=err(u["stop"]), color=INK, lw=1.2, capsize=3); ax.text(x, u["stop"][0] + 1.4, f"{nd(u['stop'][0])}%", ha="center")
    ax.set_xticks(xs); ax.set_ylim(0, 54); ax.set_xlabel("回す棒を長くした割合（%）"); ax.set_ylabel("20,000組のうち（%）"); ax.set_title("1回りできなくなる組", fontsize=12)
    ax = axes[1]
    ax.fill_between([0] + xs, [1] + [u["ratio_q10"] for u in U], [1] + [u["ratio_q90"] for u in U], color=LIGHT, alpha=.6, label="10%点〜90%点"); ax.plot([0] + xs, [1] + [u["ratio"][0] for u in U], "o-", color=PURPLE, lw=2, label="同じ組の前後の比（真ん中の値）")
    ax.plot([0, 30], [1, 1.3], color=INK, ls=":", lw=1.3, label="棒の長さの倍率"); ax.plot([0] + xs, [1] + [u["naive_ratio"] for u in U], "o--", mfc="white", color=GRAY, label="残った組の真ん中÷始めの全部の真ん中")
    for x, u in zip(xs, U):
        ax.text(x - .6, u["ratio"][0] + .025, f"{nd(u['ratio'][0], 3)}", ha="right", fontsize=10); ax.text(x + .4, u["naive_ratio"] - .042, f"{nd(u['naive_ratio'], 3)}", fontsize=9.5, color="#6b6a65")
    ax.set_xticks([0] + xs); ax.set_ylim(.97, 1.62); ax.set_xlabel("回す棒を長くした割合（%）"); ax.set_ylabel("ゆれ幅の倍率（回れて反対側がゆれる組）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("回れる組のゆれ幅", fontsize=12)
    fig.suptitle("回す棒を長くすると、止まる組が増え、回れる組は大きくゆれる（この場）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_longer.png", SRC + "。細い縦線は割合の幅")

    # ---- 図2 ----
    g1 = swings(q * [1.1, 1, 1, 1]); fig, ax = plt.subplots(figsize=(8.6, 4.5)); bins = np.arange(0, 181, 5)
    u = out["ups"]["10"]; ax.hist(s[g1], bins, color=LIGHT, label="1割長くしても回れて、反対側がゆれる組"); ax.hist(s[~h1], bins, color=PURPLE, alpha=.75, label="1割長くすると回れない組")
    for v, c_, dy in ((u["start_swing_left"], BLUE, 1), (u["start_swing_stopped"], PURPLE, .8)):
        ax.axvline(v, color=c_, ls="--", lw=1.4); ax.text(v + 1.5, 1750 * dy, f"真ん中{nd(v, 1)}度", fontsize=10)
    ax.set_xlim(0, 180); ax.set_ylim(0, 1900); ax.set_xlabel("長くする前のゆれ幅（度）"); ax.set_ylabel("組の数（5度ごと）"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=10); ax.set_title("回れなくなるのは、もとから大きくゆれる組に多い（この場）"); save(fig, f"a{NO}_who_stops.png", SRC + f"。反対側も1回りするようになった{int((h1 & ~g1).sum())}組は入れていない", y=-.08)

    # ---- 図3 ----
    names = list(out["places"]); fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, key, t, nd_ in ((axes[0], "stop", "1回りできなくなる組（%）", 2), (axes[1], "ratio", "回れる組のゆれ幅の倍率（真ん中の値）", 3)):
        for i, n in enumerate(names):
            for j, w in ((10, True), (20, False)):
                v = out["places"][n][f"{key}{j}"]; c_ = PURPLE if i == 0 else GRAY; ax.plot(v, i, "o", mfc=c_ if w else "white", mec=c_, mew=2, ms=8); ax.text(v, i - .25, nd(v, nd_), ha="center", fontsize=9)
        ax.set_title(t, fontsize=12)
    axes[0].plot([], [], "o", color=PURPLE, label="1割長く"); axes[0].plot([], [], "o", mfc="white", mec=PURPLE, mew=2, label="2割長く"); axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .22))
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].set_ylim(len(names) - .5, -.7); axes[0].set_xlim(-4, 100); axes[1].set_xlim(1, 1.4)
    fig.suptitle("止まる割合は、棒の長さの範囲で大きく変わる", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_places.png", SRC + "。灰色は決まりを1つ変えた場（きつい角度のない組は" + f"{out['calm_sets']:,}組で0組。別の種の68,231組では8組あり、ちょうど0ではない）")


if __name__ == "__main__":
    main()
