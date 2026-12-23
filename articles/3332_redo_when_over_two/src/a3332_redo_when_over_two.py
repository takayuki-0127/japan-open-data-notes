"""3332 かたよりが2を超える組を付け直す決まりにすると、付け直しになる組は、でたらめに付けるのと似た2枚を向かい合わせにするのとで、それぞれ20,000組の何%なのか？（羽根の並べ順）

共通の場（場の種3321）を使う。でたらめの割合は式で決まる。似た2枚の割合は数えて出す。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321）"
REMAKES = (332101, 332102, 332103, 332104, 332105)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ends(v): return [float(x) for x in np.quantile(v, (.1, .5, .9))]


def bars(ax, x, bands, **k):
    """平均の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)
LINE = 2.0
LINES = (.5, 1., 1.5, 2., 3., 4., 5.)


def alike(W, size=2, seed=FIELD_SEED): return offset(alike_groups(W, size, seed))


def over(v, line=LINE): return mean_band(100. * (v > line))


def both(W, seed=FIELD_SEED, line=LINE): return {"mixed": over(offset(W), line), "alike": over(alike(W, 2, seed), line)}


def again(A, seed=FIELD_SEED):
    """線を超えた組を、同じ24枚のまま1回だけ付け直す。似た2枚は場所と側を決め直し（乱数の種は seed+7）、でたらめは並べ直す"""
    a, b = offset(A), alike(A, 2, seed); c = alike(A, 2, seed + 7); d = offset(np.take_along_axis(A, np.argsort(np.random.default_rng([seed, 1]).random(A.shape), 1), 1)); t, u = b > LINE, a > LINE
    D = np.sort(A, 1).reshape(len(A), -1, 2); g = (D[:, :, 1] - D[:, :, 0]).max(1)
    return {"alike_sets": int(t.sum()), "alike_again": over(c[t]), "alike_again_when_first_ok": over(c[~t]), "mixed_sets": int(u.sum()), "mixed_again": over(d[u]),
            "largest_gap_over": float(g[t].mean()), "largest_gap_ok": float(g[~t].mean())}


MANY = {"first": range(332201, 333201), "second": range(600001, 601001)}   # でたらめの割合を式と照らすための、羽根だけの作り直し（1,000通りを2組）


def against_formula(A):
    """でたらめの割合が式から外れるのが偶然の範囲かを、2通りで確かめる。
    1) 1組ずつ・1枚ずつ足す素朴な数え方と、線を超える組の数を比べる　2) 羽根の種を1,000通りに替えて数え直すことを、別の種で2回"""
    c = [(math.cos(2 * math.pi * k / BLADES), math.sin(2 * math.pi * k / BLADES)) for k in range(BLADES)]
    plain = np.array([math.hypot(math.fsum(w * x for w, (x, _) in zip(r, c)), math.fsum(w * y for w, (_, y) in zip(r, c))) for r in A.tolist()]); a = offset(A)
    out = {"plain_count_equal": {str(L): [int((plain > L).sum()), int((a > L).sum())] for L in LINES}, "seeds": {k: [v[0], v[-1], len(v)] for k, v in MANY.items()}}
    first = np.array([(a > L).mean() for L in LINES]) * 100; f = np.array([over_formula(L) for L in LINES]); both_sets = []
    def look(R):
        out_of = np.abs(R - f) > 1.96 * np.sqrt(R * (100 - R) / (SETS - 1))
        return {"by_line": {str(L): {"formula": float(f[i]), "mean_of_seeds": mean_band(R[:, i]), "seeds_with_formula_outside_pct": float(100 * out_of[:, i].mean()),
                                     "seeds_as_far_as_main_pct": float(100 * (np.abs(R[:, i] - f[i]) >= abs(first[i] - f[i])).mean())} for i, L in enumerate(LINES)},
                "seeds_with_any_line_outside_pct": float(100 * out_of.any(1).mean())}
    for k, seeds in MANY.items():
        R = np.array([[100. * (v > L).mean() for L in LINES] for v in (offset(make_blades(q)[:, :BLADES]) for q in seeds)]); both_sets.append(R); out[k] = look(R)
    out["both"] = look(np.vstack(both_sets))
    return out


def main():
    out = checked(); W = make_blades(); A = W[:, :BLADES]; a, b = offset(A), alike(A)
    out["main"] = {**both(A), "mixed_formula": over_formula(LINE), "mixed_10_50_90": ends(a), "alike_10_50_90": ends(b)}; out["again"] = again(A)
    out["by_line"] = {str(L): {**both(A, line=L), "mixed_formula": over_formula(L)} for L in LINES}
    out["by_blades"] = {str(n): {**both(W[:, :n]), "mixed_formula": over_formula(LINE, n)} for n in (6, 12, 24, 48)}
    out["by_shape"] = {s: both(make_blades(shape=s)[:, :BLADES]) for s in ("flat", "tail")}
    out["by_spread"] = {str(d): {**both(MEAN + (A - MEAN) * d), "mixed_formula": over_formula(LINE, BLADES, d)} for d in (.5, 2.)}
    H = {"重い順・同じ側": offset(heavy_first(A)), "3枚組": alike(A, 3), "4枚組": alike(A, 4)}; out["by_way"] = {k: {"over": over(v), "mean": float(v.mean()), "10_50_90": ends(v)} for k, v in {"似た2枚": b, **H, "でたらめ": a}.items()}
    out["heavy_first_minus_alike_points"] = mean_band(100. * (H["重い順・同じ側"] > LINE) - 100. * (b > LINE))
    out["remake"] = []
    for s in REMAKES:
        V = make_blades(s); C = V[:, :BLADES]; out["remake"].append({"seed": s, **both(C, s), "again": again(C, s), "heavy_first": over(offset(heavy_first(C))), "by_blades": {str(n): both(V[:, :n], s) for n in (6, 48)}})
    out["against_formula"] = against_formula(A)
    dump(out, "a3332_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": k, "mixed_pct": v["mixed"][0], "mixed_formula_pct": v.get("mixed_formula", ""), "alike_pct": v["alike"][0], "alike_low": v["alike"][1], "alike_high": v["alike"][2]}
                               for nm, key in (("線", "by_line"), ("羽根の枚数", "by_blades"), ("羽根の散らばり", "by_spread"), ("重さの形", "by_shape")) for k, v in out[key].items()])
    e = np.arange(0, 17.01, .25); h, g = np.histogram(a, e)[0], np.histogram(b, e)[0]; write(DATA / "histogram.csv", [{"from": float(x), "to": float(x + .25), "mixed_sets": int(p), "alike_sets": int(q)} for x, p, q in zip(e, h, g)])

    # 図1：散らばり方
    fig, axs = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True); m = out["main"]
    for ax, v, c, nm, k in ((axs[0], h, ORANGE, "でたらめに付ける", "mixed"), (axs[1], g, BLUE, "似た2枚を向かい合わせ", "alike")):
        ax.bar(e[:-1] + .125, v, width=.23, color=c); ax.axvline(LINE, color=INK, ls=":"); ax.set_ylabel("組の数"); ax.set_ylim(0, v.max() * 1.12); ax.text(.97, .85, f"{nm}：2を超える組は{m[k][0]:.1f}%", transform=ax.transAxes, ha="right", fontsize=11)
    axs[1].set(xlabel="かたより", xlim=(0, 13)); axs[0].set_title("同じ羽根・同じ線2でも、付け方で超える組の数が大きく違う"); save(fig, "a3332_histogram.png", SRC + "。24枚、20,000組。点線は作成者が置いた線2。上下で縦の目盛りが違う。13より大きい組は図の外", y=.02)

    # 図2：線の置き方
    z = out["by_line"]; x = np.arange(len(z)); fig, ax = plt.subplots(figsize=(9, 4.7))
    bars(ax, x - .2, [v["mixed"] for v in z.values()], width=.38, color=ORANGE, label="でたらめ（数えた値）"); bars(ax, x + .2, [v["alike"] for v in z.values()], width=.38, color=BLUE, label="似た2枚を向かい合わせ（数えた値）")
    ax.plot(x - .2, [v["mixed_formula"] for v in z.values()], "D", color=GRAY, mec=INK, ms=6, label="でたらめ（式の値）", zorder=5)
    for i, v in zip(x, z.values()): label(ax, i - .2, v["mixed"][2] + 2.2, f"{v['mixed'][0]:.1f}"); label(ax, i + .2, v["alike"][2] + 1, "0" if v["alike"][0] == 0 else f"{v['alike'][0]:.1f}" if v["alike"][0] >= .1 else f"{v['alike'][0]:.3f}")
    ax.set_xticks(x, [k.removesuffix(".0") for k in z]); ax.set(xlabel="線（これを超えたら付け直す）", ylabel="線を超える組の割合（%）", ylim=(0, 112)); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("線を1から3へ動かすと、似た2枚の割合は36%から0.2%へ変わる")
    save(fig, "a3332_by_line.png", SRC + "。24枚、20,000組")

    # 図3：付け直した後と、枚数
    r = out["again"]; fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); x = np.arange(2)
    bars(axs[0], x - .2, [m["mixed"], m["alike"]], width=.38, color=[ORANGE, BLUE]); bars(axs[0], x + .2, [r["mixed_again"], r["alike_again"]], width=.38, color="white", edgecolor=[ORANGE, BLUE], hatch="///")
    for i, (p, q) in enumerate(((m["mixed"], r["mixed_again"]), (m["alike"], r["alike_again"]))): label(axs[0], i - .2, p[2] + 1, f"{p[0]:.1f}"); label(axs[0], i + .2, q[2] + 1, f"{q[0]:.1f}")
    axs[0].legend(handles=[Patch(fc=GRAY, label="はじめに2を超える割合"), Patch(fc="white", ec=GRAY, hatch="///", label="超えた組を1回付け直して、また超える割合")], frameon=False, fontsize=9, loc="upper right"); axs[0].set_xticks(x, ["でたらめ", "似た2枚を\n向かい合わせ"]); axs[0].set_title("同じ羽根のまま付け直す", fontsize=11.5)
    z = out["by_blades"]; x = np.arange(4)
    for d, k, c in ((-.2, "mixed", ORANGE), (.2, "alike", BLUE)):
        bars(axs[1], x + d, [v[k] for v in z.values()], width=.38, color=c, label={"mixed": "でたらめ", "alike": "似た2枚を向かい合わせ"}[k])
        for i, v in enumerate(z.values()): label(axs[1], i + d, v[k][2] + 1, f"{v[k][0]:.1f}")
    axs[1].legend(frameon=False, fontsize=9, loc="upper left"); axs[1].set_xticks(x, [k + "枚" for k in z]); axs[1].set_title("羽根の枚数", fontsize=11.5)
    for ax in axs: ax.set_ylim(0, 118); ax.set_ylabel("2を超える組の割合（%）")
    save(fig, "a3332_again_and_blades.png", SRC + "。左は24枚。どちらも線は2")


if __name__ == "__main__":
    main()
