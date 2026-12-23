"""3328 作った順に重さが少しずつ増え、はじめと終わりで3違う羽根を、作った順のまま付けるのとまぜて付けるのとで、かたよりは何倍違うのか？（羽根の並べ順）

1枚ごとの分は共通の場（場の種3321）の重さを縮めて使い、24枚の中の散らばりを1にそろえる。まぜる順は場面の種 [3328, 場の種]。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, BLADES, MEAN, SD, MOST, RES, DATA, save, INK, GRAY, ORANGE, BLUE, BROWN,
                    make_blades, offset, seats, alike_groups, mixed_formula)

REMAKES = (332101, 332102, 332103, 332104, 332105)
SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321・3328）"


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def points(v):
    return {k: float(q) for k, q in zip(("p10", "p50", "p90"), np.quantile(v, (.1, .5, .9)))}


def bins_of(cols, edges):
    """図のもと：かたよりの区切りごとの組の数"""
    c = {k: np.histogram(v, edges)[0] for k, v in cols.items()}
    return [{"from": float(edges[i]), "to": float(edges[i + 1]), **{k: int(c[k][i]) for k in c}} for i in range(len(edges) - 1)]


def band_lines(ax, x, v):
    ax.vlines(x, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.4)


RISE = 3.0


def own_spread(n=BLADES, rise=RISE, laps=1):
    """増える分と合わせて、組の中の散らばりが1になる、1枚ごとの散らばり"""
    c = n // laps; t = np.tile(rise * (np.arange(c) / (c - 1) - .5), laps)
    return t, math.sqrt(max(SD ** 2 - (t ** 2).mean(), 0))


def rising(seed, rise=RISE, n=BLADES, own=None, laps=1):
    """作った順の重さ［組×枚］。laps＝同じ増え方を何回くり返すか"""
    t, o = own_spread(n, rise, laps); return MEAN + t + (o if own is None else own) * (make_blades(seed)[:, :n] - MEAN)


def mixed_order(X, seed):
    return np.take_along_axis(X, np.argsort(np.random.default_rng([3328, seed]).random(X.shape), 1), 1)


def pair(seed, **k):
    X = rising(seed, **k); return offset(X), offset(mixed_order(X, seed))


def view(a, b):
    return {"made": mean_band(a), "mixed": mean_band(b), "times": ratio_band(a, b)}


def placed(X, at):
    """i 番目に作った羽根を、at[i] か所目に付ける"""
    P = np.empty_like(X); P[:, at] = X; return P


def formula(n=BLADES, rise=RISE):
    """式：増える分だけ（作った順のまま）のかたより。目安：1枚ごとの分の足しと、まぜたときの平均（どちらも、足した矢印のばらつきを山の形と見た値）"""
    t, o = own_spread(n, rise); d = rise / (n - 1) * (n / 2) / math.sin(math.pi / n); s2 = n * o * o / 2
    return {"rise_only": d, "made_about": d + s2 / (2 * d), "mixed_about": math.sqrt(math.pi / 4 * n * (o * o + (t ** 2).sum() / (n - 1)))}


def main():
    out = checked(); X = rising(FIELD_SEED); a, b = offset(X), offset(mixed_order(X, FIELD_SEED)); t, o = own_spread(); f = formula(); f["times_about"] = f["made_about"] / f["mixed_about"]
    out["main"] = {"own_spread": o, "rise_spread": float(t.std()), "spread_all": float(X.std()), "formula": f, **view(a, b), "made_larger_pct": mean_band(100. * (a > b)), "made_points": points(a), "mixed_points": points(b), "field_mixed": mean_band(offset(make_blades()[:, :BLADES]))}
    out["remake"] = [{"seed": s, **view(*pair(s))} for s in REMAKES]
    out["two_laps"] = {"own_spread": own_spread(laps=2)[1], "formula_made": mixed_formula(sd=own_spread(laps=2)[1]), **view(*pair(FIELD_SEED, laps=2))}
    i = np.arange(BLADES); at = {"続く2枚を向かい合わせ": i // 2 + 12 * (i % 2), "5か所ずつ飛ばす": 5 * i % 24, "7か所ずつ飛ばす": 7 * i % 24, "11か所ずつ飛ばす": 11 * i % 24}
    pl = {k: offset(placed(X, v)) for k, v in at.items()}; pl["似た2枚を向かい合わせ（重さを測る）"] = offset(alike_groups(X, 2))
    out["placed"] = {k: {"size": mean_band(v), "times_mixed": ratio_band(v, b)} for k, v in pl.items()}
    out["placed_rise_only"] = {"作った順に隣へ": float(offset(t[None])[0]), **{k: float(offset(placed(t[None], v))[0]) for k, v in at.items()}}; out["formula_own_only"] = mixed_formula(sd=o)
    out["by_rise"] = [{"rise": r, "own_spread": own_spread(rise=r)[1], **view(*pair(FIELD_SEED, rise=r))} for r in (0., .5, 1., 2., 3.)]
    out["by_own"] = [{"own_spread": w, "spread_all": float(rising(FIELD_SEED, own=w).std()), **view(*pair(FIELD_SEED, own=w))} for w in (0., .5, 1.)]
    out["by_count"] = [{"blades": n, "formula_rise_only": formula(n)["rise_only"], "spread_all": float(rising(FIELD_SEED, n=n).std()), **view(*pair(FIELD_SEED, n=n))} for n in (6, 12, 24, 48)]
    json.dump(out, open(RES / "a3328_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_change.csv", [{"changed": nm, "value": str(r[key]), **{f"{u}{e}": r[u][q] for u in ("made", "mixed", "times") for q, e in enumerate(("", "_low", "_high"))}}
                                  for nm, rows, key in (("はじめと終わりの差", out["by_rise"], "rise"), ("1枚ごとの散らばり", out["by_own"], "own_spread"), ("枚数", out["by_count"], "blades")) for r in rows])
    edges = np.round(np.arange(0, 20.01, .5), 1); h = bins_of({"made": a, "mixed": b}, edges); write(DATA / "offset_bins.csv", h)

    # 図
    m, two = out["main"], out["two_laps"]; kw = dict(color="white", edgecolor=INK, hatch="//")
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(2)
    for dx, key, style, lab in ((-.2, "made", kw, "作った順のまま"), (.2, "mixed", dict(color=ORANGE), "まぜて付ける")):
        v = [m[key], two[key]]; ax.bar(x + dx, [z[0] for z in v], width=.36, label=lab, **style); band_lines(ax, x + dx, v)
        for c, z in enumerate(v): ax.text(c + dx, z[2] + .2, f"{z[0]:.2f}", ha="center")
    ax.set_xticks(x, ["24枚を通して3増える", "12枚で3増えて元に戻るのを2回"]); ax.set(ylabel="かたよりの平均", ylim=(0, 14)); ax.legend(frameon=False, fontsize=9.5); ax.set_title("作った順のままが大きいか小さいかは、増え方で逆になる")
    save(fig, "a3328_made_or_mixed.png", SRC + "。羽根24枚、組の中の散らばりはどちらも1。細い線は95%の幅")

    fig, ax = plt.subplots(figsize=(8.8, 4.6)); P = out["placed"]
    names = ["作った順に隣へ", "まぜて付ける", "5か所ずつ飛ばす", "7か所ずつ飛ばす", "11か所ずつ飛ばす", "続く2枚を向かい合わせ", "似た2枚を向かい合わせ（重さを測る）"]
    v = [m["made"], m["mixed"]] + [P[k]["size"] for k in names[2:]]; y = np.arange(len(names))
    st = [kw, dict(color=ORANGE)] + [dict(color="white", edgecolor=INK, hatch=q) for q in ("..", "xx", "\\\\", "--")] + [dict(color=BLUE)]
    for c in y: ax.barh([c], [v[c][0]], height=.6, **st[c]); ax.hlines([c], [v[c][1]], [v[c][2]], color=INK, lw=1.4); ax.text(v[c][2] + .15, c, f"{v[c][0]:.2f}", va="center")
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set(xlabel="かたよりの平均", xlim=(0, 13.5)); ax.set_title("作った順が分かれば、飛ばして付けてまぜるより小さくできる")
    save(fig, "a3328_placed.png", SRC + "。24枚を通して3増える羽根。細い線は95%の幅")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, rows, key, xl, tt in ((axs[0], out["by_rise"], "rise", "はじめと終わりの重さの差（24枚）", "差が大きいほど開く"), (axs[1], out["by_count"], "blades", "羽根の枚数（差は3）", "枚数が多いほど開く")):
        v = [r["times"] for r in rows]; z = [r[key] for r in rows]; ax.plot(z, [q[0] for q in v], "o-", color=INK, mfc="white", ms=7); ax.vlines(z, [q[1] for q in v], [q[2] for q in v], color=INK, lw=1.4)
        for c, q in zip(z, v): ax.text(c, q[0] + .17, f"{q[0]:.2f}", ha="center", fontsize=9.5)
        ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set(xlabel=xl, ylim=(0, 4.4), xlim=(-.25, 3.25) if key == "rise" else (0, 52)); ax.set_xticks(z); ax.set_title(tt, fontsize=12); ax.tick_params(labelleft=True)
    axs[0].set_ylabel("作った順のかたよりは、まぜたときの何倍か"); fig.tight_layout(w_pad=2)
    save(fig, "a3328_by_rise_count.png", SRC + "。組の中の散らばりは1のまま（6枚だけ1.02）。点線は差がない線")


if __name__ == "__main__":
    main()
