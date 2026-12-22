"""3069 10人の書き手の中から当てる割合が95%に届くのは何語の文からで、200語の文では何%なのか（書き手の見分け）

100語ずつ書き足した文を10人の手本と照らし、当たる割合を長さごとに数える。文ごとの割合の動きだけ、種の並び[3069, 5]で足す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw, write_text, distance, hit, mean_band, rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED,
                    RUNS, BLOCK, WORDS, DATA, RES, BLUE, GRAY, INK)

NO = 3069
SRC = "出典：作成者が置いた架空のデータ（記事3069）。"
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def sign(v, nd=2):
    return ("＋" if v > 0 else "−" if v < 0 else "") + num(abs(v), nd)


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def grow(F, lengths, rate=None):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 語の割合）を返す"""
    x = 0; rate = F["rate"] if rate is None else rate
    for k in range(max(lengths) // BLOCK):
        x = x + draw(rate, BLOCK, [F["seed"], 4, k])
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def low_high(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key] for r in rows]
    return [min(v), max(v)]


def bars(ax, x, m, color, **kw):
    """棒と、95%の幅の細い線"""
    ax.bar(x, m[0], color=color, **kw); ax.plot([x, x], m[1:], color=INK, lw=1.1)


GRID = tuple(range(100, 3100, 100))
HABITS = (("0.05〜0.25", (.05, .25)), ("0.15〜0.25", (.15, .25)), ("どの語も0.25", (.25, .25)), ("0.2〜0.5", (.2, .5)))
MOVES = (.1, .2, .3)


def other(x, q, how):
    """ほかの測り方。plain：差の2乗をそのまま足す、spread：差の大きさ÷候補どうしの標準偏差、rare：手本の割合でその文が出る見込み"""
    x, q = x[:, :, :WORDS], q[:, :, :WORDS]
    if how == "plain":
        return (x * x).sum(2)[:, :, None] + (q * q).sum(2)[:, None] - 2 * x @ q.transpose(0, 2, 1)
    if how == "spread":
        s = q.std(1, ddof=1)[:, None]; s = np.where(s > 0, s, 1)
        return np.stack([(np.abs(x - q[:, [j]]) / s).sum(2) for j in range(q.shape[1])], 2)
    l = np.log(np.maximum(q, 1e-6))
    return -(x @ l.transpose(0, 2, 1) + (1 - x.sum(2))[:, :, None] * np.log(1 - q.sum(2))[:, None])


def first95(rows, key="hit"):
    """初めて95%以上になる長さ（調べた長さの中になければ None）"""
    return next((r["length"] for r in rows if r[key][0] >= 95), None)


def main():
    out = {"field_check": check_field()}
    F = make_field(); q = F["sample"]; rows, per = [], {}
    how = {"plain": [], "spread": [], "rare": [], "true_rate": []}
    for n, x in grow(F, GRID):
        h = hit(distance(x, q)); per[n] = h; rows.append({"length": n, "hit": band(h), "all_ten_pct": float(100 * (h == 100).mean())})
        for a in how:
            how[a].append({"length": n, "hit": band(hit(distance(x, F["rate"]) if a == "true_rate" else other(x, q, a)))})
    out["by_length"] = rows
    out["main"] = {"first95": first95(rows), "hit_200": band(per[200]), "hit_800": band(per[800]), "hit_900": band(per[900]), "up_200_to_900": band(per[900] - per[200]),
                   "up_800_to_900": band(per[900] - per[800]), "up_900_to_3000": band(per[3000] - per[900]), "texts": 10 * RUNS, "chance_pct": 10.0}
    out["other_ways"] = {a: {"first95": first95(v), "by_length": v} for a, v in how.items()}
    out["habits"] = []
    for nm, hb in HABITS:
        G = make_field(habit=hb); v = [{"length": n, "hit": band(hit(distance(x, G["sample"])))} for n, x in grow(G, GRID)]
        out["habits"].append({"habit": nm, "first95": first95(v), "by_length": v})
    out["moves"] = []
    for s in MOVES:
        r = F["rate"] * np.exp(s * np.random.default_rng([FIELD_SEED, 5]).standard_normal(F["rate"].shape))
        v = [{"length": n, "hit": band(hit(distance(x, q)))} for n, x in grow(F, GRID, r)]
        out["moves"].append({"move": s, "first95": first95(v), "by_length": v})
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); v = [{"length": n, "hit": band(hit(distance(x, G["sample"])))} for n, x in grow(G, tuple(range(100, 1100, 100)))]
        out["remake"].append({"seed": sd, "first95": first95(v), **{f"hit_{r['length']}": r["hit"][0] for r in v}})
    out["remake_range"] = {k: low_high(out["remake"], k) for k in ("first95", "hit_200", "hit_800", "hit_900", "hit_1000")}
    (RES / "a3069_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length.csv", [{"length": r["length"], **flat("hit", r["hit"]), "all_ten_pct": r["all_ten_pct"], **{a: v[i]["hit"][0] for a, v in how.items()}} for i, r in enumerate(rows)])
    write_csv(RES / "habit_and_move.csv", [{"kind": k, "value": g[nm], **flat("hit", r["hit"]), "length": r["length"]} for k, nm, z in (("habit", "habit", out["habits"]), ("move", "move", out["moves"])) for g in z for r in g["by_length"]])
    write_csv(DATA / "hits_by_group.csv", [{"group": i + 1, **{f"hit_of10_{n}": int(round(per[n][i] / 10)) for n in (200, 500, 900)}} for i in range(RUNS)])

    # ---- 図1：文の長さと当たる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); L = [r["length"] for r in rows if r["length"] <= 2000]
    ax.plot(L, [r["hit"][0] for r in rows[:len(L)]], color=BLUE, marker="o", ms=5, label="当たる割合")
    for r in rows[:len(L)]:
        ax.plot([r["length"]] * 2, r["hit"][1:], color=INK, lw=1)
    ax.axhline(95, color=INK, ls=":", lw=1.3, label="95%"); ax.axhline(10, color=GRAY, lw=1.5, label="でたらめに1人を選ぶ（10%）")
    for n, dx, dy in ((200, 60, -6), (500, 60, -6), (900, 20, -9)):
        ax.text(n + dx, per[n].mean() + dy, f"{n}語 {num(per[n].mean())}%", fontsize=10)
    ax.set_xlim(0, 2050); ax.set_ylim(0, 105); ax.set_xticks(range(0, 2001, 200)); ax.set_xlabel("調べる文の長さ（語）"); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="center right"); ax.set_title("置いた癖の場では、800〜900語のあたりで95%に届く")
    save(fig, "a3069_hit_by_length.png", SRC + "候補10人、手本20,000語。1つの長さで20,000本。細い縦線は95%の幅")

    # ---- 図2：癖の大きさと、文ごとの動き ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    st = (("-", "o"), ("--", "s"), ("-.", "^"), (":", "D"))
    sets = [[("0.1〜0.4（主な場）", rows)] + [(g["habit"], g["by_length"]) for g in out["habits"] if g["habit"] in ("0.05〜0.25", "0.2〜0.5")],
            [("動かない（主な場）", rows)] + [(f"動き{g['move']}", g["by_length"]) for g in out["moves"]]]
    for ax, z, t in zip(axes, sets, ("書き手の癖の大きさを変える", "同じ人でも文ごとに割合が動く")):
        for (nm, v), (ls, mk) in zip(z, st):
            ax.plot([r["length"] for r in v], [r["hit"][0] for r in v], color=BLUE, ls=ls, marker=mk, ms=5, markevery=(4, 5), label=nm)
        ax.axhline(95, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 3100); ax.set_ylim(0, 105); ax.set_xlabel("調べる文の長さ（語）"); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    axes[0].set_ylabel("当たる割合（%）"); axes[0].text(20, 96.5, "95%", fontsize=9)
    fig.suptitle("95%に届く長さは、置いた癖と文ごとの動きで大きく変わる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3069_habit_and_move.png", SRC + "候補10人、手本20,000語。1つの長さで20,000本。印は500語ごと")

    # ---- 図3：1組10本のうち当たった本数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, n in zip(axes, (200, 900)):
        c = np.bincount(np.round(per[n] / 10).astype(int), minlength=11) / RUNS * 100
        ax.bar(range(11), c, color=BLUE, width=.75, label="組の割合")
        for i, v in enumerate(c):
            if v > 0:
                ax.text(i, v + 1, num(v, 1), ha="center", fontsize=8.5)
        ax.set_xticks(range(11)); ax.set_ylim(0, 80); ax.set_xlabel("10本のうち当たった本数"); ax.set_title(f"{n}語の文（平均{num(per[n].mean() / 10, 1)}本）", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[0].set_ylabel("組の割合（%、2,000組のうち）"); fig.tight_layout()
    save(fig, "a3069_hits_in_group.png", SRC + "1組＝書き手10人が1本ずつ書いた文")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
