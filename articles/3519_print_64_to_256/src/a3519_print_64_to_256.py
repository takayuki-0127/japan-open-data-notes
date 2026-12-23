"""3519 印を64個から256個に増やし、違いの割合が同じ4分の1の線で比べると、別の写真をまとめる組は何分の1になり、拾える割合は動くのか？（同じ写真探し）

共通の場（場の種3513）と同じ置き方で、印を64個・128個・256個にして数える。印は1個ずつ別の元の数から作る。
線は違いの割合でそろえる（4分の1＝64個の印なら16個、256個の印なら64個）。
場面の乱数［3519, 場の種, 回］は、256個のうち4個ずつが似る場の確かめだけで使う。
"""
import json
from math import comb
from common import *

REMAKE = [351301, 351302, 351303, 351304, 351305]      # 写真の集まりを作り直す種
SRC = "出典：作成者が置いた架空の写真の印（乱数の種 3513）"
ALL = PHOTOS * (PHOTOS - 1) // 2                       # 別の写真の組の総数


def pct(t):
    return tuple(100 * i for i in t)


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ並んだ値は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def remake_range(main, rows):
    """作り直し5通りの最小・最大と、主の値がその中にあるか"""
    out = {}
    for k in main:
        lo, hi = min(r[k] for r in rows), max(r[k] for r in rows)
        out[k] = {"main": main[k], "min": lo, "max": hi, "main_inside": bool(lo <= main[k] <= hi)}
    return out


def lab(v, nd):
    """図の数字：計算の端数を落としてから四捨五入し、桁をそろえる"""
    return f"{round_half_up(round(float(v), 10), nd):,.{nd}f}"


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]
PARTS = {"4分の1": (1, 4), "16分の3": (3, 16), "8分の1": (1, 8)}      # 線（印の数に対する違いの割合）
EN = {"4分の1": "quarter", "16分の3": "three16", "8分の1": "eighth"}
LEVELS = ("all", "weak", "middle", "strong")


def measure(seed=FIELD_SEED, bits=BITS, tie=0., near=NEAR):
    """線（3通り）ごとの、別の写真の組［回×3］と拾える割合［回×3×（全部・弱い・中くらい・強い）］。
    tie：256個のうち4個ずつが、元の数のこの割合を分け合う（もとになる64個は、64個の印の場と同じ数）"""
    pairs, found = [], []
    for r in range(RUNS):
        X, _ = make_photos(r, seed, bits=bits, near=near); Y, src, lv, s = make_edits(X, r, seed)
        if tie:
            Q, _ = make_photos(r, seed, near=near); W, src, lv, s = make_edits(Q, r, seed); s = s[:, None].astype(np.float32)
            u, v = np.float32(np.sqrt(tie)), np.float32(np.sqrt(1 - tie)); X = v * X + u * np.repeat(Q, 4, axis=1)
            own = np.random.default_rng([3519, seed, r]).standard_normal((len(src), bits), dtype=np.float32)
            Y = X[src] + s * (u * np.repeat((W - Q[src]) / s, 4, axis=1) + v * own)
        A = pack(X); h = pair_counts(A).cumsum(); d = differ(pack(Y), A[src]); q = [bits * a // b for a, b in PARTS.values()]
        pairs.append(h[q]); found.append([[(d[m] <= k).mean() for m in (lv >= 0, lv == 0, lv == 1, lv == 2)] for k in q])
    return np.array(pairs, float), np.array(found)


def few(a, b):
    """何分の1か（a÷b）。b が0組なら空"""
    return ratio_band(a, b) if b.sum() else None


def top100(t):
    """%に直し、100%を超える幅は100%で止める"""
    return tuple(min(v, 100.) for v in pct(t))


def far_end(part, power, sd=POWER_SD):
    """（式）印を限りなく増やしたとき、違いの割合が part 以内に入る直した写真の割合。
    違いの割合は atan(ずれの大きさ)/π に近づくので、ずれが tan(π×part) 以下のものだけが残る"""
    from math import erf, log, pi, sqrt, tan
    return .5 * (1 + erf(log(tan(pi * part) / power) / sd / sqrt(2)))


def chance_exact(line, bits):
    """（式）関わりのない2枚の違いが線以内になる割合（整数のまま足す）"""
    return sum(comb(bits, k) for k in range(line + 1)) / 2 ** bits


def main():
    out = start(); names = list(PARTS); D = {b: measure(bits=b) for b in (64, 128, 256)}; (a, fa), (b, fb) = D[64], D[256]
    rows = []
    for k, n in enumerate(names):
        rows.append({"line": n, **{f"pairs_{q}": mean_band(D[q][0][:, k]) for q in D}, "one_of_64_to_128": few(a[:, k], D[128][0][:, k]) or "", "one_of_64_to_256": few(a[:, k], b[:, k]) or "",
                     **{f"found_{q}": pct(mean_band(D[q][1][:, k, 0])) for q in D}, "found_gap_256_64_pt": pct(gap_band(fb[:, k, 0], fa[:, k, 0]))})
    out["main"] = {EN[r["line"]]: r for r in rows}
    wcsv(RES / "by_line.csv", [{k: v for k, v in r.items() if not k.startswith("one_of")} for r in rows])
    lev = [{"line": n, "level": e, "found_64": top100(mean_band(fa[:, k, j])), "found_256": top100(mean_band(fb[:, k, j])), "gap_pt": pct(gap_band(fb[:, k, j], fa[:, k, j])),
            "far_end_formula": 100 * (far_end(PARTS[n][0] / PARTS[n][1], POWERS[j - 1]) if j else float(np.mean([far_end(PARTS[n][0] / PARTS[n][1], p) for p in POWERS])))}
           for k, n in enumerate(names) for j, e in enumerate(LEVELS)]
    out["by_level"] = lev; wcsv(RES / "found_by_level.csv", lev)
    out["formula_unrelated_pairs"] = {str(q): chance_exact(q // 4, q) * ALL for q in (64, 128, 256)}
    out["runs_min_max"] = {"pairs_64": [float(a[:, 0].min()), float(a[:, 0].max())], "pairs_256": [float(b[:, 0].min()), float(b[:, 0].max())]}
    var = [{"setting": "主な場（似た構図の近さ0.2〜0.6）", "pairs_64": mean_band(a[:, 0]), "pairs_256": mean_band(b[:, 0]), "one_of": few(a[:, 0], b[:, 0]), "found_256": pct(mean_band(fb[:, 0, 0])), "eighth_gap_pt": pct(gap_band(fb[:, 2, 0], fa[:, 2, 0]))}]
    for n, near in (("似た構図の近さ0.2〜0.5", (.2, .5)), ("似た構図の近さ0.2〜0.7", (.2, .7))):
        (u, fu), (v, fv) = measure(near=near), measure(bits=256, near=near)
        var.append({"setting": n, "pairs_64": mean_band(u[:, 0]), "pairs_256": mean_band(v[:, 0]), "one_of": few(u[:, 0], v[:, 0]), "found_256": pct(mean_band(fv[:, 0, 0])), "eighth_gap_pt": pct(gap_band(fv[:, 2, 0], fu[:, 2, 0]))})
    for n, t in (("256個のうち4個ずつが半分似る", .5), ("256個のうち4個ずつがほぼ同じ（0.9）", .9)):
        v, fv = measure(bits=256, tie=t)
        var.append({"setting": n, "pairs_64": mean_band(a[:, 0]), "pairs_256": mean_band(v[:, 0]), "one_of": few(a[:, 0], v[:, 0]), "found_256": pct(mean_band(fv[:, 0, 0])), "eighth_gap_pt": pct(gap_band(fv[:, 2, 0], fa[:, 2, 0]))})
    out["variants"] = var; wcsv(RES / "variants.csv", var)

    def one(p, fp, q, fq):
        return {"pairs_64": float(p[:, 0].mean()), "pairs_256": float(q[:, 0].mean()), "one_of": float(p[:, 0].mean() / q[:, 0].mean()), "found_64": float(100 * fp[:, 0, 0].mean()), "found_256": float(100 * fq[:, 0, 0].mean()),
                "found_gap_pt": float(100 * (fq - fp)[:, 0, 0].mean()), "eighth_found_64": float(100 * fp[:, 2, 0].mean()), "eighth_found_256": float(100 * fq[:, 2, 0].mean()), "eighth_gap_pt": float(100 * (fq - fp)[:, 2, 0].mean()), "eighth_gap_strong_pt": float(100 * (fq - fp)[:, 2, 3].mean())}
    rem = [{"seed": s, **one(*measure(s), *measure(s, 256))} for s in REMAKE]; wcsv(RES / "remake.csv", rem)
    out["remake"] = remake_range(one(a, fa, b, fb), [{k: v for k, v in r.items() if k != "seed"} for r in rem])
    wcsv(DATA / "runs.csv", [{"run": r + 1, "pairs_64": int(a[r, 0]), "pairs_256": int(b[r, 0]), "found_64": float(100 * fa[r, 0, 0]), "found_256": float(100 * fb[r, 0, 0]), "eighth_found_64": float(100 * fa[r, 2, 0]), "eighth_found_256": float(100 * fb[r, 2, 0])} for r in range(RUNS)])
    finish(out, "a3519_main.json")
    full = lambda c: [plt.Rectangle((0, 0), 1, 1, fc=c, ec=c), plt.Rectangle((0, 0), 1, 1, fc="white", ec=c, hatch="///")]

    # 図1：4分の1の線での、別の写真の組と拾える割合
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4)); m = rows[0]
    for ax, key, col, nd, unit, top in ((axes[0], "pairs", ORANGE, 2, "組", 2050), (axes[1], "found", BLUE, 2, "%", 118)):
        for i, q in enumerate((64, 256)):
            v = m[f"{key}_{q}"]; ax.bar(i, v[0], width=.55, color=col if q == 64 else "white", edgecolor=col, hatch=None if q == 64 else "///"); ax.errorbar(i, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
            ax.text(i, v[2] + top * .015, f"{lab(v[0], nd)}{unit}", ha="center", fontsize=10)
        ax.set_xticks([0, 1], ["印64個\n（線16個以内）", "印256個\n（線64個以内）"]); ax.set_ylim(0, top); ax.legend(full(col), ["印64個", "印256個"], frameon=False, fontsize=9, loc="upper right" if key == "pairs" else "upper center", ncol=1 if key == "pairs" else 2)
    axes[0].set_ylabel("別の写真の組（1回の平均）"); axes[1].set_ylabel("拾える割合（%）"); axes[1].set_yticks(range(0, 101, 20)); axes[0].set_title(f"別の写真の組：{lab(m['one_of_64_to_256'][0], 1)}分の1", fontsize=12); axes[1].set_title(f"拾える割合：+{lab(m['found_gap_256_64_pt'][0], 2)}ポイント", fontsize=12)
    fig.suptitle("印を4倍にし、線を違い4分の1でそろえた場合", y=1.0); fig.tight_layout()
    save(fig, "a3519_quarter_line.png", SRC + "。黒い細い線は、回ごとの振れから出した95%の幅")

    # 図2：8分の1の線での、強さごとの拾える割合
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); e8 = [r for r in lev if r["line"] == "8分の1"]
    for i, r in enumerate(e8):
        for dx, q in ((-.2, 64), (.2, 256)):
            v = r[f"found_{q}"]; ax.bar(i + dx, v[0], width=.36, color=BLUE if q == 64 else "white", edgecolor=BLUE, hatch=None if q == 64 else "///"); ax.errorbar(i + dx, v[0], yerr=err(v), color=INK, lw=1, capsize=2.5); ax.text(i + dx, v[2] + 1, lab(v[0], 1), ha="center", fontsize=9)
        g = r["gap_pt"][0]; ax.text(i, max(r["found_64"][2], r["found_256"][2]) + 7.5, f"{'+' if g > 0 else '−'}{lab(abs(g), 1)}ポイント", ha="center", fontsize=9.5)
    ax.set_xticks(range(4), ["3段の全部", "弱い直し", "中くらいの直し", "強い直し"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("拾える割合（%）")
    ax.legend(full(BLUE), ["印64個（線8個以内）", "印256個（線32個以内）"], frameon=False, fontsize=9.5, loc="upper right", ncol=2); ax.set_title("狭い線（違い8分の1）では、印を増やすと強い直しを拾えなくなる")
    save(fig, "a3519_eighth_line.png", SRC + "。黒い細い線は、回ごとの振れから出した95%の幅")

    # 図3：置き方で変わる「何分の1」
    pts = [(r["setting"], r["one_of"], True if i == 0 else False) for i, r in enumerate(var)] + [("印を128個までにする", rows[0]["one_of_64_to_128"], False)]
    fig, ax = plt.subplots(figsize=(9, 4.4)); y = np.arange(len(pts))[::-1]
    for yi, (n, v, big) in zip(y, pts):
        ax.plot([v[1], v[2]], [yi, yi], color=INK, lw=1, zorder=1); ax.plot(v[0], yi, "o", ms=9, mfc=ORANGE if big else "white", mec=ORANGE, mew=1.8); ax.text(v[2] * 1.12, yi, f"{lab(v[0], 1)}分の1", va="center", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); ax.set_ylim(-.7, len(pts) - .3); ax.set_yticks(y, [p[0] for p in pts], fontsize=9.5)
    ax.set_xlabel("別の写真の組が何分の1になるか（右ほど大きく減る。目盛りは10倍ごと）")
    ax.legend([plt.Line2D([], [], marker="o", ls="", ms=9, mfc=c, mec=ORANGE, mew=1.8) for c in (ORANGE, "white")], ["主な場", "置き方を変えた場"], frameon=False, fontsize=9, loc="upper right"); ax.set_title("減り方は、似た構図の近さで約3分の1から約280分の1まで動く")
    save(fig, "a3519_by_setting.png", SRC + "。4個ずつ似る場は種 3519。黒い細い線は95%の幅")


if __name__ == "__main__":
    main()
