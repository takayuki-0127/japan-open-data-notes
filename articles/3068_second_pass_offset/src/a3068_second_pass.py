"""3068 20mおきに掘った土地をもう一度掘るとき、前の穴の真ん中へずらして掘るのとでたらめに掘るのとで、残っていた場所の何%ずつが見つかるのか？（試し掘りの間隔）

1回目も2回目も324個。割るのは、1回目で見つからなかった場所の数。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3068
SRC = "出典：作成者が置いた架空の土地（乱数の種 3057・3068）"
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


D = 20.0                                         # 場所の径（m）
SHIFT = {"center": (0., 0.), "half": (0., .5), "next": (.55, .5)}       # 2回目の並びの始まり：前の穴の真ん中／横へ半分だけ／すぐ隣1m
NAMES = {"center": "真ん中へずらす", "random": "でたらめ", "half": "横へ半分だけ", "next": "すぐ隣1m"}


def second(seed):
    """2回目の穴の値と、でたらめに掘る324個の場所"""
    return rng(seed, 4).random((RUNS, SITES, MAX_HIT)), rng(seed, 5).random((RUNS, 324, 2)) * LAND


def hits2(F, H, d, k): return hit_count_free(F["xy"], d, H) if k == "random" else hit_count(F["xy"], d, 20., shift=SHIFT[k])


def formula(ds, p, keys):
    """式の値：1ます（20m四方）を500×500に区切り、残る割合 (1−p)^1回目に当たる数 と、2回目で出る割合を掛けて平均する。でたらめは1個が当たって物が出る割合から"""
    g = (np.arange(500) + .5) / 500 * 20; q = np.stack(np.meshgrid(g, g), -1); left = 0.0; got = dict.fromkeys(keys, 0.0)
    for d in ds:
        l = (1 - p) ** hit_count(q, d, 20.); left += l.mean()
        for k in keys: got[k] += (l * (1 - ((1 - p * np.pi * d * d / 4 / LAND ** 2) ** 324 if k == "random" else (1.0 - p) ** hit_count(q, d, 20., shift=SHIFT[k])))).mean()
    return {k + "_formula": float(100 * got[k] / left) for k in keys}


def case(F, U, H, name, d, p=OUT, keys=("center", "random", "half", "next"), parts=False):
    n = hit_count(F["xy"], d, 20.); f = found_by_count(n, F["u"], p); L = (~f).sum(1).astype(float); r = {"case": name, "out_pct": 100 * p, **flat("first", band(pct(f))), **flat("left_sites", band(L))}
    r["left_hit_pt"] = float(100 * (~f & (n > 0)).mean()); r["left_nohit_pt"] = float(100 * (n == 0).mean()); g = {}; inner = []
    for k in keys:
        m = hits2(F, H, d, k); w = found_by_count(m, U, p) & ~f; g[k] = w.sum(1).astype(float); r.update(flat(k, ratio(g[k], L, 100.0))); r.update(flat(k + "_total", band(pct(f | w))))
        if parts:
            for nm, s in (("前の穴が当たったが物が出なかった", ~f & (n > 0)), ("前の穴が入らなかった", n == 0)):
                inner.append({"second": NAMES[k], "left": nm, "sites_pct_of_left": float(100 * s.sum() / L.sum()), **flat("hit2", ratio((s & (m > 0)).sum(1), s.sum(1), 100.0)), **flat("found2", ratio((s & w).sum(1), s.sum(1), 100.0))})
    for a, b, nm in (("center", "random", "center_minus_random"), ("next", "random", "next_minus_random"), ("center", "half", "center_minus_half")):
        if a in g and b in g: r.update(flat(nm, dict(zip(("mean", "lo", "hi"), boot_band(lambda x, y, z: 100 * (x - y) / z, g[a], g[b], L)))))
    r.update(formula(sorted(set(np.atleast_1d(d).tolist())), p, keys))
    return r, inner, g, L


def main():
    out = {"field_check": check()}; F = make_field(); U, H = second(NO)
    M, inner, g, L = case(F, U, H, "径20m・50%", D, parts=True); out["main"] = M; out["by_first_result"] = inner
    outs = [M if p == OUT else case(F, U, H, f"出る割合{100 * p:.0f}%", D, p)[0] for p in (.2, .5, .8, 1.0)]
    dia = [M if d == D else case(F, U, H, f"径{d:.0f}m", d)[0] for d in (10., 15., 20., 30., 40.)] + [case(F, U, H, "4つの径", F["d"])[0]]
    out["by_out"] = outs; out["by_diameter"] = dia; redo = []
    for s in REDO:
        G = make_field(s); V, J = second(s); r = case(G, V, J, "", D, keys=("center", "random", "next"))[0]; w = case(G, V, J, "", 40., keys=("center", "half"))[0]; redo.append({"seed": s, **{k: r[k + "_mean"] for k in ("center", "random", "next", "center_minus_random", "next_minus_random")}, "d40_center_minus_half": w["center_minus_half_mean"]})
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in list(redo[0])[1:]}}
    json.dump(out, open(RES / "a3068_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_first_result.csv", inner); wcsv(RES / "by_out.csv", outs); wcsv(RES / "by_diameter.csv", dia); wcsv(RES / "redo.csv", redo)
    wcsv(DATA / "runs_second_pass.csv", [{"run": i + 1, "left_sites": int(L[i]), **{f"found_{k}": int(g[k][i]) for k in g}} for i in range(RUNS)])

    B = lambda r, k: {q: r[f"{k}_{q}"] for q in ("mean", "lo", "hi")}; ORDER = ("center", "random", "half", "next")
    ST = {"center": dict(color=GREEN), "random": dict(color=ORANGE), "half": dict(color="white"), "next": dict(color="white", hatch="...")}
    # 図1 残っていた場所の内わけごと
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), sharey=True); sh = [x["sites_pct_of_left"] for x in inner[:2]]
    sets = (("残っていた場所ぜんぶ", [B(M, k) for k in ORDER]), (f"前の穴が当たったが物が出なかった場所\n（残りの{r_(sh[0])}%）", [B(x, "found2") for x in inner[::2]]), (f"前の穴が入らなかった場所\n（残りの{r_(sh[1])}%）", [B(x, "found2") for x in inner[1::2]]))
    for ax, (tt, rs) in zip(axes, sets):
        v, e = err(rs)
        for i, k in enumerate(ORDER): ax.bar(i, v[i], .6, yerr=e[:, i:i + 1], error_kw=EB, edgecolor=INK, linewidth=.8, **ST[k]); ax.text(i, v[i] + 1.6, r_(v[i]) + "%", ha="center", fontsize=9.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(["真ん中へ\nずらす", "でたらめ", "横へ半分\nだけ", "すぐ隣\n1m"], fontsize=9.5); ax.set_title(tt, fontsize=11); ax.set_ylim(0, 60)
    axes[0].set_ylabel("2回目で見つかる割合（%）"); fig.suptitle("すぐ隣でも見つかるのは、前の穴が当たったのに物が出なかった場所が多く残っているから", y=1.05, fontsize=12.5)
    save(fig, "a3068_second_pass.png", SRC + "。径20m、物の出る割合50%、2回とも324個")
    # 図2 物の出る割合・図3 径
    for rows, xs, xl, tt, nm, note in ((outs, [r["out_pct"] for r in outs], "当たった穴1つから物が出る割合（%）", "物が出やすいほど真ん中へずらす差が開き、80%・100%ではすぐ隣がでたらめより少ない", "a3068_by_out.png", "。径20mの場所"),
                                 (dia[:5], [10, 15, 20, 30, 40], "場所の径（m）", "置いた5つの径のどれでも、真ん中へずらすほうがでたらめより多く見つかる", "a3068_by_diameter.png", "。物の出る割合50%")):
        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        for k, c, mf, ls, mk in (("center", GREEN, GREEN, "-", "o"), ("random", ORANGE, ORANGE, "--", "s"), ("next", INK, "white", ":", "^")):
            v, e = err([B(r, k) for r in rows]); ax.errorbar(xs, v, yerr=e, color=c, mfc=mf, ls=ls, marker=mk, ms=7, ecolor=INK, elinewidth=1, capsize=3, label=NAMES[k])
        ax.set_xticks(xs); ax.set_ylim(0, 105); ax.set_xlabel(xl); ax.set_ylabel("2回目で見つかる割合（残っていた場所のうち、%）"); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, loc="upper left", title="2回目の掘り方")
        save(fig, nm, SRC + note)


if __name__ == "__main__":
    main()
