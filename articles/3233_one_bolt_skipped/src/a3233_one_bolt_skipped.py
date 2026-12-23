"""3233 3周目でねじを1本だけ締め忘れると、いちばん弱いねじの力は何ポイント下がり、8割に届かない組は何倍になるのか？（ねじ締めの順番）

共通の場（場の種3225）の8本・20,000組を、1番から順に3周締める。忘れるねじは組ごとにでたらめな1本（種3233）。
忘れた場と忘れない場は、同じ組・同じぶれで比べ、組ごとに引いてから平均する。
"""
import json
import numpy as np
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, weakest, spread, has_weak, mean_band,
                    ratio_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, SETS, BOLTS, BOLTS_MAX, RES, DATA,
                    save, plt, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の部品とねじ（記事3233。乱数の種 3225、忘れるねじは 3233）"
CALM = np.zeros((1, 3, BOLTS_MAX))


def band(x, k=1.0):
    return [k * v for v in mean_band(x)]


def forgotten(seed=FIELD_SEED):
    """組ごとの、締め忘れるねじの番号（0から）"""
    return np.random.default_rng(3233 if seed == FIELD_SEED else [3233, seed]).integers(0, BOLTS, SETS)


def pair(z, sk, lap=2, order=None, **k):
    """忘れない場と忘れた場の、3周のあとの力"""
    return tighten(z, order, **k)[0][-1], tighten(z, order, skip=(lap, sk), **k)[0][-1]


def compare(F, G):
    a, b = has_weak(F), has_weak(G)
    return {"weakest_none": band(weakest(F)), "weakest_skip": band(weakest(G)), "change": band(weakest(G) - weakest(F)),
            "below80_none_pct": band(a, 100), "below80_skip_pct": band(b, 100), "times": list(ratio_band(b, a)),
            "below80_change_pt": band(b - a, 100)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def flat(name, d):
    out = {"case": name}
    for k, v in d.items():
        out[k], out[k + "_low"], out[k + "_high"] = v
    return out


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z, sk, r = make_noise(), forgotten(), np.arange(SETS)
    F, G = pair(z, sk); d = weakest(G) - weakest(F)
    out["main"] = compare(F, G)
    out["main"].update(spread_none=band(spread(F)), spread_skip=band(spread(G)),
                       mean_force_none=band(100 * F.mean(1)), mean_force_skip=band(100 * G.mean(1)))
    others = np.arange(BOLTS)[None, :] != sk[:, None]
    lower = ((G - F < -1e-12) & others).any(1)
    kinds = {"weaker": d < -1e-9, "same": np.abs(d) <= 1e-9, "stronger": d > 1e-9}
    out["who"] = {k: {"share_pct": band(m, 100), "change_mean": band(d[m])} for k, m in kinds.items()}
    out["who"]["skipped_is_weakest_pct"] = band(G.argmin(1) == sk, 100)
    out["who"]["skipped_force_none"] = band(100 * F[r, sk]); out["who"]["skipped_force_skip"] = band(100 * G[r, sk])
    out["who"]["sets_with_other_bolt_lower"] = int(lower.sum())
    out["who"]["change_q10_q50_q90"] = [float(np.quantile(d, q, method="inverted_cdf")) for q in (.1, .5, .9)]
    two = weakest(tighten(z, None, (1, 1))[0][-1])
    out["against_two_laps"] = {"two_laps": band(two), "skip_minus_two": band(weakest(G) - two)}

    # ---- どのねじを忘れるか ----
    calm0 = weakest(tighten(CALM)[0][-1])[0]; rows = []
    for i in range(BOLTS):
        g = tighten(z, skip=(2, np.full(SETS, i)))[0][-1]
        c = weakest(tighten(CALM, skip=(2, np.array([i])))[0][-1])[0]
        rows.append(flat(f"{i + 1}番", {"change": band(weakest(g) - weakest(F)), "below80_skip_pct": band(has_weak(g), 100)}))
        rows[-1]["calm_change"] = float(c - calm0)
    out["by_bolt"] = rows; out["calm_weakest_none"] = float(calm0); wcsv(DATA / "by_bolt.csv", rows)
    # ---- どの周で忘れるか ----
    out["by_lap"] = {f"{q + 1}周目": compare(F, pair(z, sk, q)[1]) for q in range(3)}

    # ---- 置き方を変える ----
    cases = [("主な場", {}, False), ("ぶれ5%", dict(noise=.05), False), ("ぶれ20%", dict(noise=.2), False),
             ("均しくばらつくぶれ", {}, True), ("抜け10%", dict(c=drop_table(drop=.10)), False),
             ("抜け20%", dict(c=drop_table(drop=.20)), False), ("離れるごとに0.7倍", dict(c=drop_table(far=.7)), False),
             ("離れるごとに0.3倍", dict(c=drop_table(far=.3)), False), ("ねじごとに違う抜け", dict(c=mixed_drop()), False),
             ("強すぎるねじはゆるめて合わせる", dict(loosen=True), False), ("0で止めない", dict(floor=False), False),
             ("向かい合わせに締める", dict(order=across()), False)]
    zf = make_noise(flat=True)
    out["cases"] = [flat(nm, compare(*pair(zf if fl else z, sk, **k))) for nm, k, fl in cases]
    wcsv(RES / "cases.csv", out["cases"])
    out["remake"] = [flat(str(s), compare(*pair(make_noise(s), forgotten(s)))) for s in range(322501, 322506)]
    with open(RES / "a3233_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1 ----
    m = out["main"]; fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3))
    for a, ks, yl, tt, top in ((ax[0], ("weakest_none", "weakest_skip"), "いちばん弱いねじの力（目標を100とした%）", "弱いねじの力の平均", 112),
                               (ax[1], ("below80_none_pct", "below80_skip_pct"), "8割に届かないねじのある組（%）", "8割に届かない組の割合", 62)):
        for x, k in enumerate(ks):
            v, lo, hi = m[k]
            a.bar(x, v, .55, color=ORANGE if x == 0 else "white", edgecolor=ORANGE, hatch=None if x == 0 else "///",
                  label=("忘れない3周", "3周目で1本忘れる")[x])
            a.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3)
            a.text(x, v + top * .025, lab(v) + "%", ha="center", fontsize=10)
        a.set_xticks([0, 1]); a.set_xticklabels(["忘れない", "1本忘れる"]); a.set_ylim(0, top); a.set_ylabel(yl, fontsize=9.5); a.set_title(tt, fontsize=12)
    ax[0].axhline(100, color=INK, ls=":", lw=1); ax[0].text(.5, 101, "目標", fontsize=8.5, ha="center")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("3周目で1本忘れたとき（8本・順に締める・20,000組）", y=1.01); fig.tight_layout()
    save(fig, "a3233_skip_or_not.png", SRC + "。細い線は平均の95%の幅")

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); x = np.arange(BOLTS)
    v = np.array([q["change"] for q in rows]); lo = np.array([q["change_low"] for q in rows]); hi = np.array([q["change_high"] for q in rows])
    ax.bar(x, v, .6, color="white", edgecolor=INK, label="ぶれのある場（20,000組の平均）")
    ax.errorbar(x, v, [v - lo, hi - v], fmt="none", color=INK, lw=1, capsize=3)
    ax.plot(x, [q["calm_change"] for q in rows], "D", color=GRAY, ms=7, mec=INK, mew=.5, label="ぶれのない場")
    for i, q in enumerate(rows):
        ax.text(i, .3, lab(v[i]), ha="center", va="bottom", fontsize=9.5)
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(x); ax.set_xticklabels([f"{i + 1}番" for i in x])
    ax.set_ylim(min(v.min(), min(q["calm_change"] for q in rows)) - 1.5, 2); ax.set_xlabel("3周目で忘れたねじ（1番から順に締める）")
    ax.set_ylabel("いちばん弱いねじの力の変わり（ポイント）", fontsize=9.5); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("置いた抜け方では、先に締めるねじを忘れた方が大きく下がる", fontsize=12)
    save(fig, "a3233_which_bolt.png", SRC + "。棒の上の数字はぶれのある場の値")

    # ---- 図3 ----
    pick = ["ぶれ5%", "抜け10%", "主な場", "向かい合わせに締める", "ぶれ20%", "抜け20%"]
    q = [next(c for c in out["cases"] if c["case"] == p) for p in pick]
    fig, ax = plt.subplots(figsize=(9, 4.5)); x = np.arange(len(q))
    for off, k, fc, ht, lb in ((-.19, "below80_none_pct", ORANGE, None, "忘れない3周"), (.19, "below80_skip_pct", "white", "///", "3周目で1本忘れる")):
        for j, c in enumerate(q):
            across_ = c["case"].startswith("向かい"); col = BLUE if across_ else ORANGE
            ax.bar(j + off, c[k], .36, color=col if ht is None else "white", edgecolor=col, hatch=ht, label=lb + ("（向かい合わせに締める）" if across_ else "（順に締める）") if j == 0 or across_ else None)
            ax.errorbar(j + off, c[k], [[c[k] - c[k + "_low"]], [c[k + "_high"] - c[k]]], color=INK, lw=1, capsize=2)
            ax.text(j + off, c[k] + 1.8, lab(c[k], 1), ha="center", fontsize=8.5)
    for j, c in enumerate(q):
        ax.text(j, 108, lab(c['times']) + "倍", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([p.replace("に締める", "") for p in pick], fontsize=9.5); ax.set_ylim(0, 140)
    ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("8割に届かないねじのある組（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("何倍かは、もとの割合の大きさで大きく変わる", fontsize=12)
    save(fig, "a3233_times_by_case.png", SRC + "。8本・3周・20,000組")


if __name__ == "__main__":
    main()
