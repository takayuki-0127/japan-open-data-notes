"""3066 穴の間隔を30mから20m、10mへ縮めると、見つかる割合は何%ずつになり、増やした穴100本あたりで見つかる場所は何か所ずつ増えるのか？（試し掘りの間隔）

4つの径（10・20・30・40m）の場所を5か所ずつ置き、間隔ごとに見つかった場所の数を数え、増えた分を増やした穴の数で割る。平均は式で決まるので、式の値と、1回ごとの振れを分けて出す。
"""
import json
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3066
SRC = "出典：作成者が置いた架空の土地（乱数の種 3057・3066）"
REDO = [NO * 100 + k for k in range(1, 6)]      # 場を作り直す種（5通り）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
NEWSTYLE = dict(edgecolor=INK, linewidth=.8)


def rng(*k): return np.random.default_rng(list(k))
def pct(f): return 100.0 * f.mean(-1)             # 1回ごとの割合（%）
def band(v): return dict(zip(("mean", "lo", "hi"), mean_band(v)))
def ratio(x, y, k=1.0): return dict(zip(("mean", "lo", "hi"), boot_band(lambda a, b: k * a / b, x, y)))
def flat(name, r): return {f"{name}_{k}": v for k, v in r.items()}
def err(rs): v = np.array([r["mean"] for r in rs]); return v, np.array([[r["mean"] - r["lo"] for r in rs], [r["hi"] - r["mean"] for r in rs]])
def r_(x, nd=1): return f"{round_half_up(x, nd):.{nd}f}"
def span(rows, k): return {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


FINE = (36., 30., 24., 20., 18., 15., 12., 10., 9.)
NH = {s: int(round((LAND / s) ** 2)) for s in FINE}


def found(F, d, s, p=OUT, u=None):
    """1回ごとの見つかった場所の数（20か所のうち）"""
    return found_by_count(hit_count(F["xy"], d, s), F["u"] if u is None else u, p).sum(1).astype(float)


def gains(f, steps):
    """はじめの穴100本あたりと、間隔を1段縮めるごとの増やした穴100本あたり（1回ごと、か所）"""
    return [f[0] * 100 / NH[steps[0]]] + [(y - x) * 100 / (NH[b] - NH[a]) for x, y, a, b in zip(f, f[1:], steps, steps[1:])]


@lru_cache(maxsize=None)
def share(d, s, p): return area_share(d, s, p)          # 同じ組み合わせの式の値を何度も出さない


def formula(d, p, steps):
    q = [20 * np.mean([share(k, s, p) for k in d]) for s in steps]
    return [100 * x / 20 for x in q], [float(x) for x in gains(q, steps)]


def case(F, name, ds, p=OUT):
    d = F["d"] if len(ds) > 1 else ds[0]; f = [found(F, d, s, p) for s in STEPS]; g = gains(f, STEPS); qf, qg = formula(ds, p, STEPS)
    r = {"case": name, "out_pct": 100 * p}
    for s, x, q in zip(STEPS, f, qf): r.update(flat(f"found{s:.0f}", band(5 * x))); r[f"found{s:.0f}_formula"] = float(q)
    for nm, x, q in zip(("first", "to20", "to10"), g, qg): r.update(flat(nm, band(x))); r[nm + "_formula"] = q
    r.update(flat("ratio", ratio(g[1], g[2]))); r["ratio_formula"] = qg[1] / qg[2]
    return r, f, g


def swing(f, g):
    q = lambda x: {"q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9))}
    return {"found_sites": {f"{s:.0f}m": q(x) for s, x in zip(STEPS, f)}, "gain_to20": q(g[1]), "gain_to10": q(g[2]),
            "to20_le_to10_pct": band(100.0 * (g[1] <= g[2])), "to20_ge_first_pct": band(100.0 * (g[1] >= g[0])), "to20_not_positive_pct": band(100.0 * (g[1] <= 0))}


def main():
    out = {"field_check": check()}; F = make_field(); main_, f, g = case(F, "4つの径", DIAMS)
    out["main"] = main_; out["holes"] = {f"{s:g}m": NH[s] for s in FINE}
    # 1回ごとの振れ。主は当たった穴の何番目かごとに同じ値を使う。確かめに、間隔ごとに別の値を引く
    fi = [found(F, F["d"], s, u=rng(NO, 4 + k).random(F["u"].shape)) for k, s in enumerate(STEPS)]; gi = gains(fi, STEPS)
    out["swing"] = {"same_u": swing(f, g), "separate_u": swing(fi, gi), "separate_u_means": {"first": band(gi[0]), "to20": band(gi[1]), "to10": band(gi[2])}}
    dia = [case(F, f"径{d:.0f}m", (d,))[0] for d in DIAMS]; outs = [case(F, f"出る割合{100 * p:.0f}%", DIAMS, p)[0] for p in (.2, .5, 1.0)]
    out["by_diameter"] = dia; out["by_out"] = outs
    ff = [found(F, F["d"], s) for s in FINE]; gg = gains(ff, FINE); qf, qg = formula(DIAMS, OUT, FINE)
    fine = [{"step_m": s, "holes": NH[s], **flat("found", band(5 * x)), "found_formula": float(a), **flat("gain", band(y)), "gain_formula": q} for s, x, a, y, q in zip(FINE, ff, qf, gg, qg)]
    out["fine"] = fine; redo = []
    for s in REDO:
        H = make_field(s); a = [found(H, H["d"], k) for k in STEPS]; b = [float(x.mean()) for x in gains(a, STEPS)]; t = [float(x.mean()) for x in gains([found(H, 10., k) for k in STEPS], STEPS)]
        redo.append({"seed": s, "found30": float(5 * a[0].mean()), "found20": float(5 * a[1].mean()), "found10": float(5 * a[2].mean()), "first": b[0], "to20": b[1], "to10": b[2], "ratio": b[1] / b[2], "d10_to20": t[1], "d10_to10": t[2]})
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in list(redo[0])[1:]}}
    json.dump(out, open(RES / "a3066_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_diameter.csv", dia); wcsv(RES / "by_out.csv", outs); wcsv(RES / "nine_steps.csv", fine); wcsv(RES / "redo.csv", redo)
    wcsv(DATA / "runs_found.csv", [{"run": i + 1, "found_30m": int(a), "found_20m": int(b), "found_10m": int(c)} for i, (a, b, c) in enumerate(zip(*f))])

    B = lambda r, k: {q: r[f"{k}_{q}"] for q in ("mean", "lo", "hi")}
    # 図1
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6)); m = main_
    for ax, ks, lab, yl, top, tt, nd, un in ((axes[0], ("found30", "found20", "found10"), ["30mおき\n（144個）", "20mおき\n（324個）", "10mおき\n（1,296個）"], "見つかる割合（%）", 100, "見つかる割合は上がる", 1, "%"),
                                  (axes[1], ("first", "to20", "to10"), ["はじめの\n144個", "30→20mで\n増やした180個", "20→10mで\n増やした972個"], "穴100本あたり（か所）", 5.6, "穴100本あたりの増えは小さくなる", 2, "か所")):
        v, e = err([B(m, k) for k in ks]); ax.bar(range(3), v, .55, color=BLUE, yerr=e, error_kw=EB, label="数えた値（5,000回の平均）"); ax.plot(np.arange(3) + .17, [m[k + "_formula"] for k in ks], "D", color=GRAY, mec="white", ms=7, label="式の値")
        for i, z in enumerate(v): ax.text(i, z + top * .025, r_(z, nd) + un, ha="center")
        ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9); fig.tight_layout()
    save(fig, "a3066_found_and_gain.png", SRC + "。径10・20・30・40mを5か所ずつ、物の出る割合50%")
    # 図2 径ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for r, ls, mk in zip(dia, ("-", "--", "-.", ":"), ("o", "s", "D", "^")):
        v, e = err([B(r, k) for k in ("first", "to20", "to10")]); ax.errorbar(range(3), v, yerr=e, color=BLUE, ls=ls, marker=mk, mfc=BLUE if mk == "o" else "white", ms=7, ecolor=INK, elinewidth=1, capsize=3, label=r["case"])
    ax.set_xticks(range(3)); ax.set_xticklabels(["はじめの144個", "30→20mで増やした180個", "20→10mで増やした972個"]); ax.set_ylim(0, 9); ax.set_xlim(-.2, 2.2); ax.set_ylabel("穴100本あたりで見つかる場所（か所）")
    ax.set_title("置いた4つの径のうち、径10mだけは10mおきまで縮めても増え方が落ちない"); ax.legend(frameon=False, title="20か所とも同じ径")
    save(fig, "a3066_by_diameter.png", SRC + "。物の出る割合50%")
    # 図3 9通り
    fig, ax = plt.subplots(figsize=(9.4, 4.6)); z = fine[1:]; v, e = err([B(r, "gain") for r in z]); ax.bar(range(8), v, .6, color=BLUE, yerr=e, error_kw=EB, label="数えた値（5,000回の平均）")
    ax.plot(np.arange(8) + .2, [r["gain_formula"] for r in z], "D", color=GRAY, mec="white", ms=7, label="式の値")
    for i, q in enumerate(v): ax.text(i, max(q, z[i]["gain_hi"]) + .1, r_(q, 2), ha="center")
    ax.set_xticks(range(8)); ax.set_xticklabels([f"{a:g}→{b:g}m\n（+{NH[b] - NH[a]}個）" for a, b in zip(FINE, FINE[1:])], fontsize=9); ax.set_ylim(0, 4.6); ax.set_ylabel("増やした穴100本あたり（か所）"); ax.set_xlabel("穴の間隔")
    ax.set_title("4つの径がまざった場では、細かく縮めても、穴100本あたりの増えは下がり続ける"); ax.legend(frameon=False)
    save(fig, "a3066_nine_steps.png", SRC + "。径10・20・30・40mを5か所ずつ、物の出る割合50%", y=-.05)


if __name__ == "__main__":
    main()
