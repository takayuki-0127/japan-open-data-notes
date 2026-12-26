"""3823 ゆれる棒の動きで2つ目の仕掛けを動かすと、止まらずに動く組は何%で、2つ目のゆれ幅は1つ目の何倍、2往復する組は何%か（四つの棒の仕掛け）

2つ目の仕掛けの4本もでたらめな長さ。2つ目の回す棒を、1つ目のゆれる棒にでたらめな角度で固く付ける。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, tight, turn, ends, swing, swings, hand_bar_turns, some_bar_turns, second_bars, second_move, share_band, median_band, field_check, rounded, round_half_up, q_inv,
                    FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS, RES, DATA, save, BLUE, ORANGE, GREEN, BROWN, GRAY, INK, LIGHT, PURPLE)

SRC = "出典：作成者が置いた架空のデータ（記事3823）。4本の棒の仕掛け20,000組、乱数の種 3813。2つ目の仕掛けの種 3823"
SEED = 3823

def med(x):
    return float(q_inv(x, 0.5)) if len(x) else float("nan")


def pc(h):
    return float(np.mean(h) * 100)


def tens(x):
    """10%点と90%点"""
    return [float(q_inv(x, .1)), float(q_inv(x, .9))]


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        w.writerows([[f"{round_half_up(r[k], 6):.6f}" if isinstance(r[k], float) else r[k] for k in ks] for r in rows])


PLACES = {"10〜20cmから選ぶ": dict(low=10., high=20.), "2〜20cmから選ぶ": dict(low=2., high=20.), "8〜12cmから選ぶ": dict(low=8., high=12.),
          "短い棒ほど出やすい": dict(how="short"), "1cmおきの長さだけ": dict(how="whole"), "きつい所のない組だけ": dict(only=True)}


def place(only=False, **kw):
    """決まりを1つ変えた組20,000（400,000組から選び直す）"""
    q = field(draws=DRAWS * 2, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def scene(q, seed, points=361, crossed=False, **kw):
    q2, fix = second_bars(len(q), seed, **{k: v for k, v in kw.items() if k in ("low", "high")})
    ok, s2, n = second_move(q, q2, fix, points, crossed); x = s2[ok] / swing(q[ok]); n = n[ok]
    r = {"sets": len(q), "moves": share_band(ok), "moving_sets": int(ok.sum()), "ratio": median_band(x), "ratio_10_90": tens(x), "over1": share_band(x > 1), "once": pc(n == 0), "twice": share_band(n == 1), "more": pc(n >= 2), "more_sets": int((n >= 2).sum()),
         "ratio_once": med(x[n == 0]), "ratio_twice": med(x[n == 1])}
    return r, q2, fix, ok, s2


def reaches(q2, x0, x1):
    """刻みを使わず、2つ目の回す棒が x0〜x1（ラジアン）を動く間ずっと棒が届くか。2点の離れがいちばん長い・短い所だけを見る"""
    a, b, c, d = q2.T; w = 2 * np.pi; top = np.floor(x1 / w) >= np.ceil(x0 / w); low = np.floor((x1 - np.pi) / w) >= np.ceil((x0 - np.pi) / w)
    hi = np.where(top, 1, np.maximum(np.cos(x0), np.cos(x1))); lo = np.where(low, -1, np.minimum(np.cos(x0), np.cos(x1)))
    return (np.sqrt(a * a + d * d - 2 * a * d * lo) < b + c) & (np.sqrt(np.maximum(a * a + d * d - 2 * a * d * hi, 0)) > np.abs(b - c))


def trips(q, q2, fix, i, points=721):
    """1回りに2往復する組 i の、小さいほうの往復の幅÷大きいほうの往復の幅"""
    lo, hi = ends(q[i]); z = []
    for j, u, v in zip(i, lo, hi):
        p = second_line(q2[j], np.radians(np.linspace(u, v, points) + fix[j])); s = np.diff(p); k = int(np.flatnonzero(s[1:] * s[:-1] < 0)[0]) + 1
        w = abs(p[k] - p[0]), abs(p[k] - p[-1]); z.append(min(w) / max(w))
    return np.array(z)


def main():
    out = {"field_check": checked()}; q = field(); r, q2, fix, ok, s2 = scene(q, SEED); out["main"] = r; s = swing(q); x = s2 / s
    r.update({"first_swing_moving": med(s[ok]), "first_swing_stopped": med(s[~ok]), "second_swing_med": med(s2[ok]), "over2": pc(x[ok] > 2), "under_half": pc(x[ok] < .5)})
    lo, hi = (np.radians(v) for v in ends(q)); f = np.radians(fix)
    out["no_steps"] = {"moves": pc(reaches(q2, lo + f, hi + f)), "different_sets": int((reaches(q2, lo + f, hi + f) != ok).sum())}
    two = np.flatnonzero(ok & (second_move(q, q2, fix)[2] == 1)); tr = trips(q, q2, fix, two)
    out["two_trips"] = {"small_over_large_med": med(tr), "under_1pct": pc(tr < .01), "under_10pct": pc(tr < .1), "over_half": pc(tr >= .5), "both_over_10pct_share_of_moving": float((tr >= .1).sum() / ok.sum() * 100)}
    example = int(two[(tr >= .5) & (x[two] < 1)][0])
    # ---- 付ける角度 ----
    an = {}
    for step in (5, 1):
        n = np.zeros(len(q), int)
        for g in range(0, 360, step):
            n += reaches(q2, lo + np.radians(g), hi + np.radians(g))
        an[f"{step}度おき"] = {"any": share_band(n > 0), "all": share_band(n == 360 // step), "mean": float(n.mean() / (360 // step) * 100)}
        if step == 5: count = n
    turns = hand_bar_turns(q2); an["second_hand_turns"] = {"pct": pc(turns), "all_angles_among_them": pc(count[turns] == 72), "all_angles_without": pc((count == 72) & ~turns), "moves_among_the_rest": pc(ok[~turns])}
    i = np.flatnonzero(count == 72)[:1000]; z = np.array([second_move(q[i], q2[i], np.full(len(i), float(g)))[1] / s[i] for g in range(0, 360, 10)])
    an["same_bars_other_angles"] = {"sets": len(i), "largest_over_smallest": median_band(z.max(0) / z.min(0)), "smallest_med": med(z.min(0)), "largest_med": med(z.max(0)), "both_sides_of_1": share_band((z.max(0) > 1) & (z.min(0) < 1))}
    out["angle"] = an
    out["second_turns"] = {n: {"sets": int((ok & m).sum()), "ratio": med(x[ok & m]), "over1": pc(x[ok & m] > 1)} for n, m in (("2つ目の回す棒が1回りできる組", turns), ("できない組", ~turns))}
    out["crossed"] = scene(q, SEED, crossed=True)[0]
    out["steps"] = {str(p - 1): scene(q, SEED, p)[0] for p in (181, 361, 721, 1441, 2881)}
    out["remake"] = {str(k): scene(field(FIELD_SEED * 100 + k), SEED * 100 + k)[0] for k in range(1, 6)}
    out["places"] = {n: scene(place(**kw), SEED, **kw)[0] for n, kw in PLACES.items()}
    dump(out, "a3823_main.json")
    row = lambda n, v: {"rule": n, "sets": v["sets"], "moves_pct": v["moves"][0], "ratio_median": v["ratio"][0], "ratio_10pct": v["ratio_10_90"][0], "ratio_90pct": v["ratio_10_90"][1], "over1_pct": v["over1"][0], "twice_pct": v["twice"][0], "more_pct": v["more"]}
    wcsv(RES / "places.csv", [row("主な場", r)] + [row(n, v) for n, v in out["places"].items()] + [row("2つ目を交わった形に組む", out["crossed"])] + [row(f"作り直し{k}", v) for k, v in out["remake"].items()] + [row(f"片道{k}分割", v) for k, v in out["steps"].items()])
    n = second_move(q, q2, fix)[2]
    wcsv(DATA / "per_set.csv", [{"set": j + 1, **{f"first_{c}": float(q[j, k]) for k, c in enumerate("abcd")}, **{f"second_{c}": float(q2[j, k]) for k, c in enumerate("abcd")}, "fix_deg": float(fix[j]), "first_swing_deg": float(s[j]), "moves": int(ok[j]), "second_swing_deg": float(s2[j]) if ok[j] else "", "turn_backs": int(n[j]) if ok[j] else ""} for j in range(SETS)])
    figures(out, q, q2, fix, ok, s2, n, x, example)


def second_line(b, x):
    """2つ目のゆれる棒の角度（ラジアン）。b は4本、x は2つ目の回す棒の角度"""
    a, b2, c, d = b; ex, ey = a * np.cos(x) - d, a * np.sin(x); r = np.hypot(ex, ey)
    return np.unwrap(np.arctan2(ey, ex)) - np.arccos(np.clip((r * r + c * c - b2 * b2) / (2 * r * c), -1, 1))


def figures(out, q, q2, fix, ok, s2, n, x, j):
    # ---- 図1：1組目の動き、2往復の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True); deg = np.arange(0, 721) / 2
    for ax, i, w in ((axes[0], 0, "1往復"), (axes[1], j, "2往復")):
        o = turn(q[i:i + 1])[2][0]; o = np.r_[o, o[0]]; p = np.degrees(second_line(q2[i], o + np.radians(fix[i]))); u = np.degrees(o)
        ax.plot(deg, u - u.min(), color=BLUE, lw=2.2, label="1つ目のゆれる棒"); ax.plot(deg, p - p.min(), color=PURPLE, lw=2.2, label="2つ目のゆれる棒")
        ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 60)); ax.set_xlabel("手で回す棒の角度（度）"); ax.set_title(f"{i + 1}組目：2つ目は{w}、ゆれ幅は{round_half_up(x[i], 2):.2f}倍", fontsize=12)
    axes[0].set_ylim(0, 135); axes[0].set_ylabel("いちばん小さい所からの角度（度）"); axes[0].legend(frameon=False, loc="upper right"); fig.tight_layout()
    save(fig, "a3823_two_moves.png", SRC + "。左は1組目（全体と同じく縮む組）、右は2往復で縮む組のうち、小さいほうの往復が大きいほうの半分以上ある最初の組")
    # ---- 図2：倍率の分布 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); b = np.arange(0, 3.2, .1); y = np.minimum(x, 3.05); a0, a1 = y[ok & (n == 0)], y[ok & (n == 1)]
    h = ax.hist([a1, a0], bins=b, stacked=True, color=[PURPLE, LIGHT], edgecolor="white", label=["1回りに2往復する組", "1往復の組"])[0][-1]; v = out["main"]["ratio"][0]
    ax.axvline(1, ymax=.9, color=INK, ls=":", lw=1.3); ax.text(1.03, h.max() * .97, "1倍（1つ目と同じ）", fontsize=10); ax.axvline(v, color=BLUE, lw=2); ax.text(v + .03, h.max() * 1.05, f"真ん中の値 {round_half_up(v, 2):.2f}倍", color=BLUE)
    ax.set_xlim(0, 3.15); ax.set_ylim(0, h.max() * 1.14); ax.set_xticks([0, .5, 1, 1.5, 2, 2.5, 3.05]); ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", "2.5", "3倍超"]); ax.set_xlabel("2つ目のゆれ幅÷1つ目のゆれ幅（倍）"); ax.set_ylabel("止まらずに動く仕掛けの数（組）"); ax.legend(frameon=False, loc="center right"); ax.set_title("多くは縮むが、広がる組もある（5〜20cmから選ぶこの場）"); save(fig, "a3823_ratio_spread.png", SRC + "。3往復以上のごくわずかな組は入れていない")
    # ---- 図3：置き方 ----
    rows = [("主な場（5〜20cm）", out["main"], BLUE)] + [(n_, d, GRAY) for n_, d in out["places"].items()] + [("2つ目を交わった形に組む", out["crossed"], GRAY)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, k, t, top, nd, unit in ((axes[0], "moves", "止まらずに動く（%）", 70, 1, "%"), (axes[1], "ratio", "ゆれ幅は何倍か（真ん中の値）", 1.1, 2, "倍"), (axes[2], "twice", "1回りに2往復する（%）", 45, 1, "%")):
        for i, (n_, d, c) in enumerate(rows):
            v = d[k]; ax.plot(v[1:], [i, i], color=INK, lw=1); ax.plot(v[0], i, "o", ms=9, color=c); ax.text(v[0], i - .27, f"{round_half_up(v[0], nd):.{nd}f}{unit}", ha="center", fontsize=9.5)
        ax.set_xlim(0, top); ax.set_title(t, fontsize=12)
    axes[1].axvline(1, color=INK, ls=":", lw=1.2); axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows]); axes[0].set_ylim(len(rows) - .5, -.7)
    fig.tight_layout(); save(fig, "a3823_places.png", SRC + "。細い横線は幅。倍率と往復は、止まらずに動く組だけで数えた")


if __name__ == "__main__":
    main()
