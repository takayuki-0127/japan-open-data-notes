"""3094 型のはやる長さが40年から60年に延びると、同じだけ合う並びを作るのに1か所で要る数は30個から何個に増えるのか（出土品の並べ方）

長さ40年・30個の相関の平均に、長さ60年で初めて届く数を読む。場面で足す乱数はない（引き直しの種1だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, mean_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, RUNS, BLOCK, DATA, RES, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3094）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
G40, G60, GSUB = tuple(range(10, 81, 5)), tuple(range(40, 261, 10)), tuple(range(5, 121, 5))
REPS = 500                                             # 回の引き直し
SETS = (("型の山を−20〜120年に置く", peaks(8, -20, 120)), ("型の山を10〜90年に置く", peaks(8, 10, 90)))


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3093）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def grow(F, share, ns):
    """出た数を増やしながら数え、ns の数ごとの相関［数×回］を返す。型の数は共通の場の draw_types と同じになる"""
    cum = np.cumsum(share, 2).astype(np.float32); cum[:, :, -1] = 2.0
    below = np.zeros(share.shape, np.int64); done = 0; res = []; u = None; at = -1
    for n in ns:
        while done < n:
            b = done // BLOCK
            if b != at:
                u = np.random.default_rng([F["seed"], 1, b]).random(share.shape[:2] + (BLOCK,), dtype=np.float32); at = b
            end = min(n, (b + 1) * BLOCK); w = u[:, :, done - b * BLOCK:end - b * BLOCK]
            for k in range(share.shape[2]):
                below[:, :, k] += (w < cum[:, :, k, None]).sum(2)
            done = end
        res.append(rank_corr(arrange(F, np.diff(below, axis=2, prepend=0))))
    return np.stack(res)


def cross(ns, v, target):
    """値 v が初めて target 以上になる数。前の点とまっすぐつないで読む"""
    i = int(np.argmax(np.asarray(v) >= target))
    if v[i] < target or i == 0:
        return float("nan")                            # 調べた数の外なので読まない
    return float(ns[i - 1] + (target - v[i - 1]) / (v[i] - v[i - 1]) * (ns[i] - ns[i - 1]))


def clue(length, center=None):
    """1個あたりの手がかり（式）：その年に出る物の、山の年の散らばり（2乗の平均）÷長さの4乗。0.5〜99.5年の平均"""
    c = peaks() if center is None else center; p = type_share(np.linspace(.5, 99.5, 100)[None], center, length)
    s = ((p * c ** 2).sum(2) - (p * c).sum(2) ** 2).mean()
    return float(s / length ** 4), float(s)


def quant(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def main():
    out = {"field_check": check_field()}
    F = make_field(); t = F["t"]; g = np.random.default_rng(1); idx = [g.integers(0, RUNS, RUNS) for _ in range(REPS)]; i30 = G40.index(30)
    curve = {}
    def need(G, center=None):
        """（40年の値, 60年の値, 40年・30個の相関に60年で届く数）"""
        a, z = grow(G, type_share(G["t"], center), G40), grow(G, type_share(G["t"], center, 60.), G60)
        return a, z, cross(G60, z.mean(1), a[i30].mean())
    a, z, m = need(F)
    out["grow_equals_draw_types"] = bool(np.array_equal(z[G60.index(120)], rank_corr(arrange(F, draw_types(F, type_share(t, length=60.), 120)))))
    A = np.stack([a[:, i].mean(1) for i in idx]); Z = np.stack([z[:, i].mean(1) for i in idx])
    r = [cross(G60, y, x[i30]) for x, y in zip(A, Z)]
    z30 = rank_corr(arrange(F, draw_types(F, type_share(t, length=60.), 30)))
    out["main"] = {"corr_40y_30": band(a[i30]), "corr_60y_30": band(z30), "need_60y": [m, *quant(r)], "need_times": [m / 30, *[v / 30 for v in quant(r)]],
                   "corr_60y_120": band(z[G60.index(120)]), "corr_60y_130": band(z[G60.index(130)])}
    out["same_corr"] = []
    for tg in (.85, .9, .95):
        x, y = cross(G40, a.mean(1), tg), cross(G60, z.mean(1), tg); x1 = np.array([cross(G40, v, tg) for v in A]); y1 = np.array([cross(G60, v, tg) for v in Z])
        out["same_corr"].append({"corr": tg, "need_40y": [x, *quant(x1)], "need_60y": [y, *quant(y1)], "times": [y / x, *quant(y1 / x1)]})
    b40, s40 = clue(40.); out["formula"] = []
    for L in (30, 40, 50, 60):
        b, s = clue(float(L)); row = {"length": L, "power4_only_times": (L / 40) ** 4, "spread_times": s / s40, "formula_times": b40 / b, "formula_need": 30 * b40 / b}
        if L in (30, 50):
            v = grow(F, type_share(t, length=float(L)), GSUB); w = [cross(GSUB, v[:, i].mean(1), x[i30]) for i, x in zip(idx, A)]
            row["counted_need"] = [cross(GSUB, v.mean(1), a[i30].mean()), *quant(w)]
        else:
            row["counted_need"] = [30., 30., 30.] if L == 40 else out["main"]["need_60y"]
        out["formula"].append(row)
    out["other_sets"] = []
    for nm, c0 in SETS:
        x, y, k = need(F, c0); w = [cross(G60, y[:, i].mean(1), x[i30, i].mean()) for i in idx]
        out["other_sets"].append({"set": nm, "corr_40y_30": band(x[i30]), "need_60y": [k, *quant(w)], "formula_need": 30 * clue(40., c0)[0] / clue(60., c0)[0]})
    out["remake"] = [{"seed": sd, "need_60y": need(make_field(sd))[2]} for sd in REMAKE]
    v = [r["need_60y"] for r in out["remake"]]; out["remake_range"] = [min(v), max(v)]

    (RES / "a3094_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"length": L, "finds": n, **flat("corr", band(v))} for L, ns, V in ((40, G40, a), (60, G60, z)) for n, v in zip(ns, V)]
    write_csv(RES / "corr_by_finds.csv", rows)
    write_csv(RES / "need_by_length.csv", [{"length": r["length"], **flat("counted", r["counted_need"]), "formula": r["formula_need"], "power4_only": 30 * r["power4_only_times"]} for r in out["formula"]])
    write_csv(DATA / "corr_by_run.csv", [{"run": i + 1, "corr_40y_30": float(a[i30, i]), "corr_60y_30": float(z30[i]), "corr_60y_120": float(z[G60.index(120), i])} for i in range(RUNS)])

    # 図1：出た数と相関
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); tg = a[i30].mean()
    ax.plot(G40, a.mean(1), "-", color=BLUE, lw=2, label="型のはやる長さ 40年"); ax.plot(G60, z.mean(1), "--", color=BLUE, lw=2, label="型のはやる長さ 60年")
    ax.axhline(tg, color=INK, lw=1, ls=":", label="そろえる相関（" + num(tg, 4) + "）")
    for x, s in ((30, "30個"), (m, "約" + num(m, 0) + "個")):
        ax.plot([x, x], [.75, tg], color=INK, lw=1, ls=":"); ax.plot(x, tg, "o", color=INK, ms=6); ax.text(x + 4, .757, s, fontsize=10)
    ax.set_xlim(0, 265); ax.set_ylim(.75, 1); ax.set_xlabel("1か所で出た数（個）"); ax.set_ylabel("本当の順との相関（平均。縦軸は0.75から）"); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .1))
    ax.set_title("同じ相関に届くまでに、60年の型では4倍ほどの数が要る")
    save(fig, "a3094_same_corr.png", SRC + "30か所、5,000回の平均")

    # 図2：長さごとの要る数と式
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); L = [r["length"] for r in out["formula"]]; w = [r["counted_need"][0] for r in out["formula"]]
    ax.bar(L, w, width=5, color=BLUE, label="数えた値")
    ax.plot(L, [r["formula_need"] for r in out["formula"]], "D", color=GRAY, mec=INK, ms=8, label="式の値（手がかりの逆数に比例）")
    ax.plot(L, [30 * r["power4_only_times"] for r in out["formula"]], "_", color=GRAY, ms=26, mew=2.5, label="長さの4乗だけで見込んだ値")
    for x, r in zip(L, out["formula"]):
        ax.text(x + 3.2, r["counted_need"][0], num(r["counted_need"][0], 1) + "個" if x != 40 else "30個", fontsize=9.5, va="center")
    ax.set_xticks(L); ax.set_xticklabels([f"{x}年" for x in L]); ax.set_xlim(24, 69); ax.set_ylim(0, 170); ax.set_xlabel("型のはやる長さ"); ax.set_ylabel("同じ相関に要る数（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("要る数は式とほぼ合い、長さの4乗だけの見込みからは外れる")
    save(fig, "a3094_need_by_length.png", SRC + "40年・30個の相関にそろえた数")

    # 図3：そろえる相関を変える
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    S = sorted([(r["corr"], r["need_40y"][0], r["need_60y"][0]) for r in out["same_corr"]] + [(float(tg), 30., m)])
    for i, (c, x, y) in enumerate(S):
        ax.bar(i - .2, x, width=.38, color=BLUE, label="40年" if i == 0 else None); ax.bar(i + .2, y, width=.38, color="white", edgecolor=BLUE, hatch="///", lw=1.5, label="60年" if i == 0 else None)
        ax.text(i - .2, x + 3, num(x, 1), ha="center", fontsize=9); ax.text(i + .2, y + 3, num(y, 1), ha="center", fontsize=9); ax.text(i, y + 15, num(y / x, 2) + "倍", ha="center", fontsize=10, weight="bold")
    ax.set_xticks(range(len(S))); ax.set_xticklabels([num(c, 4 if c == tg else 2) for c, _, _ in S]); ax.set_ylim(0, 245)
    ax.set_xlabel("そろえる相関"); ax.set_ylabel("要る数（個）"); ax.legend(title="型のはやる長さ", frameon=False, fontsize=9, loc="upper left"); ax.set_title("どの相関にそろえても、要る数は4倍ほど")
    save(fig, "a3094_other_targets.png", SRC + "30か所、5,000回の平均から読んだ数")


if __name__ == "__main__":
    main()
