"""300人の時点と3,000人の時点で、よく踏まれた60マスを舗装したあとの歩く長さ
使い方：python a3615_pave_300_or_3000.py（主な値と図）、python a3615_pave_300_or_3000.py check（作り直しと置き方を変えた確かめ。主な値のあとに流す）"""
import copy, csv, json, sys, time
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from common import *

NO = 3615
REMAKE = (360901, 360902, 360903)          # 作り直しの場の種（30通りずつ）
VARIANTS = {"別の6か所": dict(gates=GATES_B), "感じ方のぶれ5%": dict(feel=0.05), "草の歩きにくさ1.6倍": dict(hard=1.6), "16方向に動く": dict(ways=16)}
SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）。記事3615"


def r4(v):
    """入れ物の中の小数を、四捨五入で小数4桁にそろえる"""
    if isinstance(v, dict):
        return {str(k): r4(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [r4(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 4) + 0.0
    return int(v) if isinstance(v, np.integer) else v


def write_json(name, d):
    (RES / name).write_text(json.dumps(r4(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([r4(list(r)) for r in rows])
    back = list(csv.reader(open(path, encoding="utf-8"))); assert all(len(r) == len(head) for r in back)


def change(a, b):
    """平均どうしの割り算 a÷b−1 を%で。幅つき"""
    return [100 * (v - 1) for v in ratio_band(a, b)]


def checked(s):
    got = rounded(field_check(s)); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn(ax, gates=GATES):
    """芝生1枚の下地：ふちの舗装路と出入り口"""
    ax.set_xlim(-2.6, 32.6); ax.set_ylim(-2.6, 32.6); ax.set_aspect("equal")
    for x, y, w, h in ((-.5, -.5, 31, 1), (-.5, 29.5, 31, 1), (-.5, .5, 1, 29), (29.5, .5, 1, 29)):
        ax.add_patch(Rectangle((x, y), w, h, color=GRAY, alpha=.45, lw=0))
    for n, (x, y) in zip("ABCDEF", gates):
        ax.plot(x, y, "o", color=INK, ms=5, zorder=5)
        ax.text(x + (1.5 if x == 30 else -1.5 if x == 0 else 0), y + (1.5 if y == 30 else -1.6 if y == 0 else 0), n, ha="center", va="center", fontsize=11, zorder=6)
    ax.set_xlabel("右へ（m）"); ax.set_ylabel("上へ（m）"); ax.set_xticks(range(0, 31, 10)); ax.set_yticks(range(0, 31, 10))


def paint(ax, mask, **k):
    for y, x in np.argwhere(mask):
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, **k))


def top_cells(p, n):
    """通った回数の多い順に n マス（草だけ。同じ回数なら下の行、左の列が先）"""
    q = np.where(GRASS, p, -1).reshape(len(p), -1); j = np.argsort(-q, 1, kind="stable")[:, :n]; m = np.zeros(q.shape, bool); np.put_along_axis(m, j, True, 1)
    return m.reshape(p.shape)


def first_3000(runs, seed, **kw):
    """300人の時点と3,000人の時点の様子。乱数は300人のあとと3,000人のあとの両方を残す"""
    g = generators(runs, seed); e = simulate(runs, groups=30, gens=g, **kw); g300 = copy.deepcopy(g); l = simulate(runs, groups=270, gens=g, trod=e["trod"], keep_at=(70,), **kw)
    whole = {"trod": l["trod"], "passes": e["passes"] + l["passes"], "length": np.concatenate([e["length"], l["length"]], 1), "grass": np.concatenate([e["grass"], l["grass"]], 1), "keep": {30: e["trod"], 100: l["keep"][70]}}
    return e, l, whole, g300, g


def after(runs, gens, trod, paved, kw):
    """3,001〜6,000人目を歩かせる。草が踏まれも戻りもしない芝生での300人分も同じ乱数で数える"""
    s = simulate(runs, gens=copy.deepcopy(gens), trod=trod, paved=paved, **kw); b = simulate(runs, groups=30, gens=copy.deepcopy(gens), paved=paved, grow=False, **kw)
    return {"length": s["length"].mean((1, 2)), "trail": cells(trail(s["trod"])), "bare": b["length"].mean((1, 2))}


def against(r, a, b):
    """置き方 a が b より何%長いか（負なら短い）"""
    return {"length_pct": change(r[a]["length"], r[b]["length"]), "length_gap_m": mean_band(r[a]["length"] - r[b]["length"]), "runs_shorter": int((r[a]["length"] < r[b]["length"]).sum()), "bare_pct": change(r[a]["bare"], r[b]["bare"])}


def forest(ax, rows, series):
    """rows：（名前, {鍵: ［平均, 下, 上］}）。series：（鍵, 印の色など, 名前）"""
    h = .3
    for i, (_, v) in enumerate(rows):
        for j, (key, mk, _) in enumerate(series):
            m, lo, hi = v[key]; y = -i + h * ((len(series) - 1) / 2 - j); ax.plot([lo, hi], [y, y], color=INK, lw=1.2); ax.plot(m, y, zorder=3, ls="none", **mk)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(-np.arange(len(rows)), [k for k, _ in rows])
N_PAVE = 60                                               # 舗装するマスの数


def compare(runs, seed, full=False, **kw):
    e, l, whole, g300, g = first_3000(runs, seed, **kw); p300, p3000 = top_cells(e["passes"], N_PAVE), top_cells(whole["passes"], N_PAVE)
    q = simulate(runs, groups=270, gens=copy.deepcopy(g300), trod=e["trod"], paved=p300, **kw)
    r = {"none": after(runs, g, l["trod"], None, kw), "at300": after(runs, g, q["trod"], p300, kw), "at3000": after(runs, g, l["trod"], p3000, kw)}
    if full:
        r["shape300_at3000"] = after(runs, g, l["trod"], p300, kw)
    o = {k: {"length_m": mean_band(v["length"]), "trail_cells": mean_band(v["trail"]), "bare_length_m": mean_band(v["bare"]), **({} if k == "none" else against(r, k, "none"))} for k, v in r.items()}
    o["at3000_vs_at300"] = against(r, "at3000", "at300"); w = l["length"].mean((1, 2)); o["people_301_3000"] = {"none_m": mean_band(w), "at300_m": mean_band(q["length"].mean((1, 2))), "at300_pct": change(q["length"].mean((1, 2)), w)}
    o["chosen"] = {"same_cells": mean_band(cells(p300 & p3000)), "already_trail_300": mean_band(cells(p300 & trail(e["trod"]))), "already_trail_3000": mean_band(cells(p3000 & trail(l["trod"]))),
                   "trodden_share_300_pct": mean_band(100 * (e["trod"] * p300).sum((1, 2)) / N_PAVE), "trodden_share_3000_pct": mean_band(100 * (l["trod"] * p3000).sum((1, 2)) / N_PAVE)}
    return o, r, whole, p300, p3000


def main():
    o, r, whole, p300, p3000 = compare(RUNS, FIELD_SEED, True); fc = checked(whole); write_json("a3615_main.json", {"field_check": fc, "runs": RUNS, "result": o}); print(fc["all_equal"], json.dumps(r4(o), ensure_ascii=False))
    keys = ("none", "at300", "at3000", "shape300_at3000"); names = ("舗装しない", "300人の時点で舗装", "3,000人の時点で舗装", "300人で選んだ形を3,000人の時点で舗装")
    write_csv(RES / "by_way.csv", ["way", "length_m", "length_pct", "length_low", "length_high", "bare_length_m", "bare_pct", "bare_low", "bare_high", "trail_cells"], [[n, o[k]["length_m"][0], *o[k].get("length_pct", [0, 0, 0]), o[k]["bare_length_m"][0], *o[k].get("bare_pct", [0, 0, 0]), o[k]["trail_cells"][0]] for k, n in zip(keys, names)])
    write_csv(DATA / "by_lawn.csv", ["lawn", "length_none_m", "length_at300_m", "length_at3000_m"], [[i, *v] for i, v in enumerate(zip(*(r[k]["length"] for k in keys[:3])))])
    # 図1：1つ目の芝生で選んだ60マス
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.3))
    for ax, m, t in zip(axs, (p300[0], p3000[0]), ("300人の時点で選んだ60マス", "3,000人の時点で選んだ60マス")):
        lawn(ax); ax.set_title(t); paint(ax, m, **(dict(fc=PURPLE, ec="white", lw=.4) if m is p300[0] or t.startswith("300") else dict(fc="white", ec=PURPLE, lw=1.5)))
    fig.suptitle("よく踏まれた60マスの場所（1つ目の芝生。灰色はふちの舗装路）", y=.99); fig.tight_layout(); save(fig, "a3615_map.png", SOURCE)
    # 図2：芝生ごと
    n, a, b = (r[k]["length"] for k in keys[:3]); x, y = 100 * (a / n - 1), 100 * (b / n - 1); lim = (min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1); fig, ax = plt.subplots(figsize=(5.8, 5.6))
    ax.plot(lim, lim, color=INK, ls=":", lw=1.2, label="同じ縮み方"); ax.axhline(0, color=BLUE, lw=1.2); ax.axvline(0, color=BLUE, lw=1.2, label="舗装しないときと同じ")
    ax.plot(x, y, "o", color=LIGHT, mec=PURPLE, mew=.6, ms=6, label="芝生60通り"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3, fontsize=9.5)
    ax.set_xlabel("300人の時点で舗装したときの差（%）"); ax.set_ylabel("3,000人の時点で舗装したときの差（%）"); ax.set_title("1人の歩く長さの、舗装しないときとの差"); save(fig, "a3615_by_lawn.png", SOURCE, y=-.05)


def check():
    big = json.loads((RES / "a3615_main.json").read_text(encoding="utf-8"))["result"]; o = {"remake": {}, "variant": {}}
    for sd in REMAKE:
        o["remake"][sd] = compare(30, sd)[0]; print(sd, r4(o["remake"][sd]["at3000_vs_at300"]["length_pct"]), flush=True)
    for name, kw in VARIANTS.items():
        o["variant"][name] = compare(20, FIELD_SEED, **kw)[0]; print(name, r4(o["variant"][name]["at3000_vs_at300"]["length_pct"]), flush=True)
    o["variant_remake"] = {"草の歩きにくさ1.6倍・別の種": compare(30, REMAKE[0], hard=1.6)[0]}; write_json("a3615_check.json", o)
    rows = [("共通の場（60通り）", big), *((f"作り直し{i + 1}（30通り）", v) for i, v in enumerate(o["remake"].values())), *((f"{k}（20通り）", v) for k, v in o["variant"].items()), *((f"{k}（30通り）", v) for k, v in o["variant_remake"].items())]
    kinds = [(a, b) for b in ("length_pct", "bare_pct") for a in ("at300", "at3000", "at3000_vs_at300")]
    write_csv(RES / "robust.csv", ["case", *(f"{a}_{b}{c}" for a, b in kinds for c in ("", "_low", "_high"))], [[k, *(x for a, b in kinds for x in v[a][b])] for k, v in rows])
    fig, ax = plt.subplots(figsize=(8.8, 5.6)); show = [(k, {a: v[a]["length_pct"] for a in ("at300", "at3000")}) for k, v in rows]; brown = [k for k, v in rows if v["at3000_vs_at300"]["length_pct"][0] < 0] + ["踏まれも戻りもしない草（60通り）"]; show.insert(1, ("踏まれも戻りもしない草（60通り）", {a: big[a]["bare_pct"] for a in ("at300", "at3000")}))
    ser = (("at300", dict(marker="o", color=PURPLE, ms=8), "300人の時点で舗装"), ("at3000", dict(marker="o", mfc="white", mec=PURPLE, mew=1.8, ms=8), "3,000人の時点で舗装")); forest(ax, show, ser)
    for lab in ax.get_yticklabels():
        if lab.get_text() in brown:
            lab.set_color(BROWN)
    ax.legend(handles=[Line2D([], [], ls="none", label=n, **m) for _, m, n in ser], frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2); ax.set_xlabel("1人の歩く長さの、舗装しないときとの差（%）。左ほど縮む")
    ax.set_title("いつ選んで舗装するかと歩く長さ（茶色は、3,000人のほうが平均で縮む例）"); save(fig, "a3615_cases.png", SOURCE + "。作り直しは別の種 360901〜360903", y=-.08)


if __name__ == "__main__":
    t = time.process_time(); {"main": main, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
    print("CPU", round(time.process_time() - t, 1), "秒")
