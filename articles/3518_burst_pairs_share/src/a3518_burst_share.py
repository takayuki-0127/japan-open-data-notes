"""3518 1割の写真に続けて撮ったよく似た1枚があると、線12個でまちがってまとめる組のうち、続けて撮った写真の組は何%を占めるのか？（同じ写真探し）

共通の場（場の種3513）の4,000枚からでたらめに400枚を選び、それぞれによく似た1枚を足して4,400枚で数える。
続けて撮った2枚も「別の写真」と数える。場面の乱数は［3518, 場の種, 回］。
"""
import json
from common import *

REMAKE = [351301, 351302, 351303, 351304, 351305]      # 写真の集まりを作り直す種
SRC = "出典：作成者が置いた架空の写真の印（乱数の種 3513）"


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
TOPS = 17
VARIANTS = [("続けて撮る写真が2%", dict(rate=.02)), ("続けて撮る写真が5%", dict(rate=.05)), ("続けて撮る写真が3割", dict(rate=.3)),
            ("続けて撮った2枚の近さ0.7〜0.85", dict(close=(.7, .85))), ("続けて撮った2枚の近さ0.95〜0.99", dict(close=(.95, .99))),
            ("続けて撮った2枚の近さを構図と同じ数え方に", dict(as_group=True)),
            ("似た構図の近さ0.2〜0.5", dict(near=(.2, .5))), ("似た構図の近さ0.2〜0.7", dict(near=(.2, .7))), ("似た構図なし", dict(share=0))]


def burst(seed=FIELD_SEED, rate=.1, close=(.85, .97), as_group=False, **kw):
    """続けて撮った写真を足す。元の数は √近さ×もとの写真＋√(1−近さ)×新しい数。as_group：似た構図の近さと同じ数え方（近さ×もとの写真＋√(1−近さの2乗)×新しい数）にする。
    返り値：続けて撮った組・そのほかの別の写真の組［回×2×線］、もとの4,000枚どうしの組［回×線］"""
    out, old = [], []
    for r in range(RUNS):
        X, _ = make_photos(r, seed, **kw); R = np.random.default_rng([3518, seed, r]); m = int(PHOTOS * rate); w = R.permutation(PHOTOS)[:m]
        a = (close[0] + (close[1] - close[0]) * R.random(m)).astype(np.float32)[:, None]
        if as_group: a = a * a
        near = np.sqrt(a) * X[w] + np.sqrt(1 - a) * R.standard_normal((m, BITS), dtype=np.float32)
        A, B = pack(X), pack(near); d = differ(A[w], B); h = pair_counts(np.concatenate([A, B])).cumsum()[:TOPS]
        t = np.bincount(d, minlength=65).cumsum()[:TOPS]; out.append([t, h - t]); old.append(pair_counts(A).cumsum()[:TOPS])
    return np.array(out), np.array(old)


def formula_in(line, close=(.85, .97)):
    """（式）続けて撮った2枚の違いが線以内になる割合。元の数の近さが a なら、√a の相関で印の1個ずつが acos(√a)/π の割合で違う"""
    a = close[0] + (close[1] - close[0]) * (np.arange(2000) + .5) / 2000
    return float(np.mean([chance(line, BITS, float(p)) for p in np.arccos(np.sqrt(a)) / np.pi]))


def share(B, q):
    """続けて撮った組が占める割合と幅（100%を超える幅は100%で止める）"""
    return tuple(min(v, 100.) for v in pct(ratio_band(B[:, 0, q], B.sum(1)[:, q])))


def floor0(t):
    """0より小さい幅は0で止める"""
    return tuple(max(v, 0.) for v in t)


def main():
    out = start(); B, old = burst(); T = B.sum(1)
    lines = [{"line": q, "burst_pairs": mean_band(B[:, 0, q]), "other_pairs": floor0(mean_band(B[:, 1, q])), "all_pairs": mean_band(T[:, q]), "share_pct": share(B, q),
              "burst_in_line_pct": float(100 * B[:, 0, q].mean() / 400), "burst_in_line_formula_pct": 100 * formula_in(q), "old_pairs": float(old[:, q].mean())} for q in range(4, TOPS)]
    each = 100 * B[:, 0, 12] / T[:, 12]; m = lines[8]
    out["main"] = {**m, "share_each_run_min_max": [float(each.min()), float(each.max())], "other_pairs_each_run_min_max": [int(B[:, 1, 12].min()), int(B[:, 1, 12].max())], "burst_pairs_each_run_min_max": [int(B[:, 0, 12].min()), int(B[:, 0, 12].max())]}
    out["lines"] = lines; wcsv(RES / "share_by_line.csv", lines)
    var = []
    for n, kw in [("主な場", {})] + VARIANTS:
        K = burst(**kw)[0] if kw else B; var.append({"setting": n, "burst_pairs_12": float(K[:, 0, 12].mean()), "other_pairs_12": float(K[:, 1, 12].mean()), **{f"share_{q}": share(K, q) for q in (8, 12, 16)}})
    out["variants"] = var; wcsv(RES / "variants.csv", var)
    one = lambda K: {**{f"share_{q}": float(100 * K[:, 0, q].mean() / K.sum(1)[:, q].mean()) for q in (8, 12, 16)}, "burst_pairs_12": float(K[:, 0, 12].mean()), "other_pairs_12": float(K[:, 1, 12].mean()), "all_pairs_12": float(K.sum(1)[:, 12].mean())}
    rem = [{"seed": s, **one(burst(s)[0])} for s in REMAKE]; wcsv(RES / "remake.csv", rem)
    out["remake"] = remake_range(one(B), [{k: v for k, v in r.items() if k != "seed"} for r in rem])
    wcsv(DATA / "pairs_by_run.csv", [{"run": r + 1, "burst_pairs": int(B[r, 0, 12]), "other_pairs": int(B[r, 1, 12]), "share_pct": float(each[r])} for r in range(RUNS)])
    finish(out, "a3518_main.json")
    key = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (GREEN, ORANGE)]; names = ["続けて撮った写真の組", "ほかの別の写真の組"]

    # 図1：線ごとの組の数と内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, q in enumerate((8, 10, 12, 14, 16)):
        r = lines[q - 4]; a, b = r["burst_pairs"][0], r["other_pairs"][0]; ax.bar(i, a, color=GREEN, width=.6); ax.bar(i, b, bottom=a, color=ORANGE, width=.6)
        ax.text(i, a + b + 35, f"続けて撮った組が\n{lab(r['share_pct'][0], 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(5), [f"{q}個" for q in (8, 10, 12, 14, 16)]); ax.set_xlabel("同じとみなす線（違いがこの個数以内）"); ax.set_ylabel("まちがってまとめる組（1回の平均）"); ax.set_ylim(0, 2750)
    ax.legend(key, names, frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("続けて撮った組は線12個までにほぼ入り、線を広げるとほかの組が増える")
    save(fig, "a3518_pairs_by_line.png", SRC + "。続けて撮った写真は種 3518。4,400枚・20回の平均")

    # 図2：1回ごとの内わけ
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); k = np.argsort(each, kind="stable")
    ax.bar(range(RUNS), B[k, 0, 12], color=GREEN, width=.75); ax.bar(range(RUNS), B[k, 1, 12], bottom=B[k, 0, 12], color=ORANGE, width=.75)
    for i, r in enumerate(k): ax.text(i, T[r, 12] + 8, lab(each[r], 0), ha="center", fontsize=8.5)
    ax.set_xticks(range(RUNS), [str(r + 1) for r in k], fontsize=8.5); ax.set_xlabel("何回目の写真の集まりか（占める割合の小さい順）"); ax.set_ylabel("線12個でまちがってまとめる組"); ax.set_ylim(0, 800)
    ax.legend(key, names, frameon=False, fontsize=9.5, loc="upper right", ncol=2); ax.set_title("割合が回ごとに動くのは、ほかの組の数が振れるため")
    save(fig, "a3518_each_run.png", SRC + "。続けて撮った写真は種 3518。棒の上の数字は、続けて撮った組が占める割合（%）")

    # 図3：置き方を変える
    rows = [(v["setting"], v["share_12"], i == 0) for i, v in enumerate(var)]
    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(rows))[::-1]
    for yi, (n, v, a) in zip(y, rows):
        ax.barh(yi, v[0], height=.6, color=GREEN if a else "white", edgecolor=GREEN, hatch=None if a else "///"); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=3); ax.text(v[2] + 1, yi, f"{lab(v[0], 1)}%", va="center", fontsize=9)
    ax.set_yticks(y, ["主な場（1割・近さ0.85〜0.97・似た構図0.2〜0.6）"] + [r[0] for r in rows[1:]], fontsize=9.5); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("線12個でまとめる組のうち、続けて撮った組が占める割合（%）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=GREEN, ec=GREEN), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREEN, hatch="///")], ["主な場", "置き方を1つ変えた場"], frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.4, -.13), ncol=2)
    ax.set_title("続けて撮る写真が2%の場や、構図がもっと近い場では半分を切る")
    save(fig, "a3518_by_setting.png", SRC + "。続けて撮った写真は種 3518。黒い細い線は、回ごとの振れから出した95%の幅", y=-.08)


if __name__ == "__main__":
    main()
