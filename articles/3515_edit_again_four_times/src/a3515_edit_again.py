"""3515 直した写真をさらに直すことを4回くり返すと、線8個で元の写真と同じとみなせる割合は、1回ごとに何%ずつに下がるのか？（同じ写真探し）

共通の場（場の種3513）のもとの写真だけを使う。直しの乱数は［3515, 場の種, 回］。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の写真の集まり（乱数の種 3513・3515）"
REMAKES = (351301, 351302, 351303, 351304, 351305)      # 場を作り直すときの種
ALL = PHOTOS * (PHOTOS - 1) // 2                         # 別の写真の組の総数


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b): return [100 * v for v in b]


def span(v): return [float(np.min(v)), float(np.max(v))]


def band3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def arms(b): return [[b[0] - b[1]], [b[2] - b[0]]]


def edit_again(seed=FIELD_SEED, times=8, power=.3, power_sd=POWER_SD, keep=False):
    """中くらいの直しを times 回くり返す。1回直すごとに元の数の大きさを1に戻し、何回目の直しも効き方が同じになるようにする。
    keep：効き方が写真ごとに決まっていて毎回同じ。返り値：元との違い・1つ前の版との違い［回×何回目×写真］"""
    first, step = [], []
    for r in range(RUNS):
        X, _ = make_photos(r, seed); A = pack(X); R = np.random.default_rng([3515, seed, r]); V, last, o, b = X, A, [], []; z = R.standard_normal(len(X))
        for k in range(times):
            z = z if keep or k == 0 else R.standard_normal(len(X)); s = power * np.exp(power_sd * z)
            V = (V + s[:, None].astype(np.float32) * R.standard_normal(V.shape, dtype=np.float32)) / np.sqrt(1 + s * s).astype(np.float32)[:, None]
            now = pack(V); o.append(differ(now, A)); b.append(differ(now, last)); last = now
        first.append(o); step.append(b)
    return np.array(first), np.array(step)


def by_rule(k, line, power=.3, power_sd=POWER_SD, keep=False, cuts=1200):
    """（式）k 回直したあと、元との違いが line 個以内になる割合。
    1回の直しで元の数の近さは 1÷√(1＋ずれの2乗) 倍になり、近さ c の2つの印が違う割合は arccos(c)÷π。効き方は細かく区切って足し合わせる"""
    from math import comb
    z = (np.arange(cuts) + .5) / cuts * 12 - 6; w = np.exp(-z * z / 2); w /= w.sum(); loss = np.log1p((power * np.exp(power_sd * z)) ** 2) / 2      # 1回分の近さの減り（対数）
    if keep:
        total, weight = k * loss, w
    else:                                                    # 減りを細かい升目に入れ、k 回分を足し合わせた分布を作る
        d = .0005; one = np.bincount((loss / d + .5).astype(int), weights=w); weight = np.array([1.])
        for _ in range(k): weight = np.convolve(weight, one)
        total = d * np.arange(len(weight))
    p = np.arccos(np.exp(-total)) / np.pi
    return float(sum((weight * comb(BITS, q) * p ** q * (1 - p) ** (BITS - q)).sum() for q in range(line + 1)))


def main():
    out = checked(); O, B = edit_again(); share = lambda D, k, L=8: pct(mean_band((D[:, k] <= L).mean(1))); kept = (B <= 8).cumprod(axis=1)
    out["by_times"] = {str(k + 1): {"same_as_first_pct": share(O, k), "rule_pct": 100 * by_rule(k + 1, 8), "same_as_last_pct": share(B, k), "chain_unbroken_pct": pct(mean_band(kept[:, k].mean(1))), "line12_same_as_first_pct": share(O, k, 12), "mean_differ": mean_band(O[:, k].mean(1)), "mean_differ_last": mean_band(B[:, k].mean(1))} for k in range(8)}
    M = [out["by_times"][str(k)] for k in range(1, 9)]
    out["main"] = [r["same_as_first_pct"] for r in M[:4]]
    out["kept_from_time_before"] = {f"{k + 1}_{k + 2}": ratio_band((O[:, k + 1] <= 8).mean(1), (O[:, k] <= 8).mean(1)) for k in range(3)}
    out["first_share_multiplied_4_times_pct"] = 100 * (M[0]["same_as_first_pct"][0] / 100) ** 4
    out["chain_over_direct_4"] = ratio_band(kept[:, 3].mean(1), (O[:, 3] <= 8).mean(1))
    # 1つ前とは4回ともつながるのに、元とは線の外にある写真
    out["chained_but_far_from_first_4_pct"] = pct(mean_band(((kept[:, 3] == 1) & (O[:, 3] > 8)).mean(1)))
    out["back_inside_4_after_out_1_pct"] = pct(mean_band(((O[:, 0] > 8) & (O[:, 3] <= 8)).mean(1)))
    out["by_place"] = {}
    for k, kw in (("weak_02", dict(power=.2)), ("strong_05", dict(power=.5)), ("same_effect", dict(power_sd=0)), ("effect_fixed_per_photo", dict(keep=True))):
        o, b = edit_again(times=4, **kw); out["by_place"][k] = {"same_as_first_pct": [share(o, q) for q in range(4)], "rule_pct": [100 * by_rule(q + 1, 8, **kw) for q in range(4)], "same_as_last_4_pct": share(b, 3), "chain_unbroken_4_pct": pct(mean_band((b <= 8).all(axis=1).mean(1)))}
    out["remake"] = {}
    for s in REMAKES:
        o, b = edit_again(s, 4); out["remake"][str(s)] = {**{f"time_{q + 1}": 100 * float((o[:, q] <= 8).mean()) for q in range(4)}, "same_as_last_4": 100 * float((b[:, 3] <= 8).mean()), "chain_unbroken_4": 100 * float((b <= 8).all(axis=1).mean())}
    out["remake_range"] = {k: span([v[k] for v in out["remake"].values()]) for k in next(iter(out["remake"].values()))}
    dump(out, "a3515_main.json")
    write(RES / "by_times.csv", [{"times": k + 1, **band3("same_as_first_pct", r["same_as_first_pct"]), "rule_pct": r["rule_pct"], **band3("same_as_last_pct", r["same_as_last_pct"]), **band3("chain_unbroken_pct", r["chain_unbroken_pct"]), **band3("line12_same_as_first_pct", r["line12_same_as_first_pct"]), "mean_differ": r["mean_differ"][0]} for k, r in enumerate(M)])
    write(RES / "by_place.csv", [{"place": n, "times": q + 1, **band3("same_as_first_pct", r["same_as_first_pct"][q]), "rule_pct": r["rule_pct"][q]} for n, r in out["by_place"].items() for q in range(4)])
    write(DATA / "runs_by_times.csv", [{"run": r + 1, "times": k + 1, "same_as_first_pct": 100 * float((O[r, k] <= 8).mean()), "same_as_last_pct": 100 * float((B[r, k] <= 8).mean()), "chain_unbroken_pct": 100 * float(kept[r, k].mean()), "mean_differ": float(O[r, k].mean())} for r in range(RUNS) for k in range(8)])

    # 図1：元と比べるか、1つ前と比べるか
    x = np.arange(1, 9); fig, ax = plt.subplots(figsize=(9.5, 5.2)); g = lambda k: [r[k][0] for r in M]
    ax.plot(x, g("same_as_last_pct"), "--s", color=BLUE, lw=2, ms=7, label="1つ前の版と比べる"); ax.plot(x, g("same_as_first_pct"), "-o", color=BLUE, lw=2.4, ms=8, label="元の写真と比べる", clip_on=False)
    ax.plot(x, [r["rule_pct"] for r in M], "x", color=GRAY, ms=13, mew=2, label="元の写真と比べたときの式の値", zorder=1, clip_on=False)
    for k in range(4): ax.text(x[k] + .13, g("same_as_first_pct")[k] + 1.5, t(g("same_as_first_pct")[k]) + "%", fontsize=11, va="bottom")
    ax.set(xlim=(.7, 8.4), ylim=(0, 100), xlabel="直した回数", ylabel="線8個で同じとみなせる割合（%）"); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .55)); ax.set_title("元の写真とは離れていくが、1つ前の版とは毎回同じくらい近い")
    save(fig, "a3515_by_times.png", SRC + "。中くらいの直し（0.3）、4,000枚・20回の平均")

    # 図2：違いの数の分布
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 4), sharey=True); e = np.arange(0, 33); rows = []
    for k, ax in enumerate(axs):
        h = 100 * np.bincount(O[:, k].ravel(), minlength=65)[:33] / O[:, k].size; ax.bar(e[:9], h[:9], color=BLUE, width=.85, label="同じとみなせる"); ax.bar(e[9:], h[9:], color=ORANGE, width=.85, label="見逃す"); ax.axvline(8.5, color=INK, lw=1.2, ls=":")
        ax.set(xlim=(-.7, 26.7), xlabel="元の写真との違い（個）", title=f"{k + 1}回直したあと"); ax.set_xticks([0, 8, 16, 24]); rows += [{"times": k + 1, "differ": int(q), "pct": float(h[q])} for q in e]
    axs[0].set_ylabel("写真の割合（%）"); axs[3].legend(frameon=False, loc="upper right", fontsize=10); fig.suptitle("直すたびに山が右へ動き、線8個の外へ出ていく", y=1.0, fontsize=13); fig.tight_layout(); write(DATA / "differ_by_times.csv", rows)
    save(fig, "a3515_differ_moves.png", SRC + "。20回分を合わせた割合。点線は線8個（ちょうど8個は同じとみなす）")

    # 図3：直しの置き方ごと
    P = out["by_place"]; fig, ax = plt.subplots(figsize=(9.5, 5.2)); x = np.arange(1, 5)
    for nm, y, ls, mk in (("弱い直し（0.2）", P["weak_02"]["same_as_first_pct"], "--", "^"), ("中くらい・効き方が写真ごとに毎回同じ", P["effect_fixed_per_photo"]["same_as_first_pct"], "-.", "D"), ("主な場：中くらいの直し（0.3）", out["main"], "-", "o"), ("強い直し（0.5）", P["strong_05"]["same_as_first_pct"], ":", "s")):
        ax.plot(x, [v[0] for v in y], ls=ls, marker=mk, color=BLUE, lw=2.6 if ls == "-" else 1.8, ms=8, label=nm, clip_on=False); ax.text(4.1, max(y[3][0], 3), t(y[3][0]) + "%", va="center", fontsize=11)
    ax.set(xlim=(.8, 4.6), ylim=(0, 100), xlabel="直した回数", ylabel="元の写真と同じとみなせる割合（%、線8個）"); ax.set_xticks(x); ax.legend(frameon=False, loc="upper right"); ax.set_title("下がる速さは、置いた直しの強さと効き方でほぼ決まる")
    save(fig, "a3515_by_place.png", SRC + "。4,000枚・20回の平均")


if __name__ == "__main__":
    main()
