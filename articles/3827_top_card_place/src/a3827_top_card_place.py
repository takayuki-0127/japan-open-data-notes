"""3827 始めにいちばん上にあった札が、上の12枚の中にいる割合は、差しこみ切り3回・5回・7回と、
重ね切り5回・6回・10回・11回とで、何%ずつなのか？（札の切り混ぜ）

主な値は式（札1枚の場所の移り方の表の掛け算）で出し、20,000個の山を実際に切って確かめる。
"""
import csv, json, time
from common import *

SRC = "出典：作成者が置いた架空の札の山（乱数の種 3827）"
RK, OK = (3, 5, 7), (5, 6, 10, 11)
WAYS = {"差しこみ切り": (1, riffle, RK), "重ね切り": (2, overhand, OK)}


def clean(v):
    """json に書く形にする（小数は四捨五入で6桁）"""
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head); w.writerows([[clean(v) for v in r] for r in rows])


def checked_field():
    """共通の場の確かめの値と照らし、違えば止める"""
    got = rounded(field_check())
    if got != FIELD_EXPECTED:
        raise RuntimeError("共通の場の確かめの値と違う")
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": True}


def remake_range(main, remakes):
    """作り直し5通りの範囲と、主な値がその中か"""
    r = np.array(remakes, float)
    return [{"main": m, "low": r[:, j].min(), "high": r[:, j].max(), "inside": bool(r[:, j].min() <= m <= r[:, j].max()),
             "each": r[:, j]} for j, m in enumerate(main)]


def places(way, seed=3827, stops=None, runs=RUNS, card=0, **kw):
    """決めた回数ごとの、その札の場所［山ごと。いちばん上が0］"""
    part, how, ks = WAYS[way]; ks = stops or ks; g = rng_of(seed, part); d = new_decks(runs); out = {}
    for k in range(1, ks[-1] + 1):
        d = how(d, g, **kw)
        if k in ks:
            out[k] = top_place(d, card)
    return out


def in_top(way, top=12, **kw):
    return {k: share_band(v < top) for k, v in places(way, **kw).items()}


def main():
    out = {"field_check": checked_field()}
    f = {"差しこみ切り": riffle_top_share, "重ね切り": overhand_top_share}
    got = {w: places(w) for w in WAYS}
    out["main"] = [{"way": w, "times": k, "formula": f[w](k), "counted": share_band(got[w][k] < 12)} for w in WAYS for k in WAYS[w][2]]
    out["remakes"] = remake_range([r["counted"][0] for r in out["main"]],
                                  [[100 * (v < 12).mean() for w in WAYS for v in places(w, s).values()] for s in range(382701, 382706)])
    for r, q in zip(out["main"], out["remakes"]):
        q["formula_inside"] = bool(q["low"] <= r["formula"] <= q["high"])
    curve = {"差しこみ切り": [riffle_top_share(k) for k in range(1, 13)], "重ね切り": [overhand_top_share(k) for k in range(1, 31)]}
    out["curve_formula"] = curve
    pk = {p: [overhand_top_share(k, pack=p) for k in range(1, 31)] for p in (3, 12)}
    out["packs_formula"] = {p: {k: v[k - 1] for k in (5, 6, 10, 11, 20, 21)} for p, v in pk.items()}
    out["packs_curve_formula"] = pk
    out["riffle_variants"] = [{"name": n, "values": in_top("差しこみ切り", **kw)} for n, kw in
                              (("平均2枚ずつかたまって落ちる", {"clump": 2}), ("平均3枚ずつかたまって落ちる", {"clump": 3}), ("4対6に分ける", {"half": .4}), ("半分は前と違う山から落とす", {"neat": .5}))]
    ks = (5, 6, 10, 11, 19, 20, 21, 29, 30)
    out["even_packs_100000"] = in_top("重ね切り", stops=ks, runs=100_000, even=True)
    out["other_tops_formula"] = {t: {"差しこみ切り": {k: riffle_top_share(k, t) for k in RK}, "重ね切り": {k: overhand_top_share(k, t) for k in OK}, "でたらめな山": 100 * t / CARDS} for t in (6, 24)}
    out["bottom_card_in_bottom12"] = {w: {k: share_band(v >= 36) for k, v in places(w, card=47).items()} for w in WAYS}
    # 重ね切りの場所の分布（10回・11回）
    dist = {k: np.bincount(got["重ね切り"][k], minlength=CARDS) for k in OK}
    out["overhand_quarters_pct"] = {k: [100 * v[i:i + 12].sum() / RUNS for i in (0, 12, 24, 36)] for k, v in dist.items()}
    (RES / "a3827_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "main_shares.csv", ["切り方", "回数", "式（%）", "数えた割合（%）", "幅の下", "幅の上"], [[r["way"], r["times"], r["formula"], *r["counted"]] for r in out["main"]])
    write_csv(RES / "curve_formula.csv", ["回数", "差しこみ切り", "重ね切り・束6枚", "重ね切り・束3枚", "重ね切り・束12枚"],
              [[k, curve["差しこみ切り"][k - 1] if k <= 12 else "", curve["重ね切り"][k - 1], pk[3][k - 1], pk[12][k - 1]] for k in range(1, 31)])
    write_csv(DATA / "overhand_places.csv", ["上から何枚目"] + [f"重ね切り{k}回の山の数" for k in OK], [[p + 1] + [int(dist[k][p]) for k in OK] for p in range(CARDS)])

    def waves(ax, y, c=ORANGE, ls="-", lab=""):
        k = np.arange(1, len(y) + 1); y = np.array(y); ax.plot(k, y, ls, color=c, lw=1.3)
        ax.plot(k[1::2], y[1::2], "o", color=c, ms=6, label=lab + "偶数回"); ax.plot(k[0::2], y[0::2], "v", color="white", mec=c, ms=6, label=lab + "奇数回")

    # ---- 図1：重ね切りの上下（偶数回・奇数回）と差しこみ切り ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True, width_ratios=[1, 2])
    a = axes[0]; a.plot(range(1, 13), curve["差しこみ切り"], "-o", color=BLUE, ms=5); a.set_title("差しこみ切り（下がる一方）"); a.set_xticks(range(1, 13)); a.set_xlabel("切った回数")
    for k in RK:
        v = curve["差しこみ切り"][k - 1]; a.text(k + .25, v + 2, f"{round_half_up(v, 1)}%", fontsize=9.5)
    a.set_ylabel("始めのいちばん上の札が上の12枚にいる割合（%）"); a.set_ylim(-7, 108)
    b = axes[1]; waves(b, curve["重ね切り"], lab="重ね切り・"); b.set_title("重ね切り・束は平均6枚ごと（25%の上と下を行き来する）"); b.set_xlabel("切った回数"); b.set_xticks(range(2, 31, 2))
    for k, dx, y, ha in ((5, 0, -5, "center"), (6, .4, 51, "left"), (10, .4, 40.5, "left"), (11, .3, 8, "left")):
        b.text(k + dx, y, f"{round_half_up(curve['重ね切り'][k - 1], 1)}%", fontsize=9.5, ha=ha)
    for ax in axes:
        ax.axhline(25, color=INK, ls=":", lw=1.3, label="でたらめな山（25%）")
    axes[1].legend(frameon=False, fontsize=9.5); axes[0].legend(frameon=False, fontsize=9.5); fig.tight_layout()
    save(fig, "a3827_even_odd.png", "出典：作成者が置いた架空の札の山。どの点も式の値")

    # ---- 図2：束の大きさ ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (n, y) in zip(axes, (("束は平均3枚ごと", pk[3]), ("束は平均6枚ごと（主な場）", curve["重ね切り"]), ("束は平均12枚ごと", pk[12]))):
        waves(ax, y); ax.axhline(25, color=INK, ls=":", lw=1.3, label="でたらめな山（25%）"); ax.set_title(n, fontsize=12); ax.set_xlabel("重ね切りの回数"); ax.set_xticks(range(0, 31, 5)); ax.set_ylim(-4, 105)
    axes[0].set_ylabel("上の12枚にいる割合（%）"); axes[2].legend(frameon=False, fontsize=9.5); fig.suptitle("束が小さいほど、奇数回と偶数回の開きが長く残る（始めのいちばん上の札）", y=1.0); fig.tight_layout()
    save(fig, "a3827_packs.png", "出典：作成者が置いた架空の札の山。どの点も式の値")

    # ---- 図3：差しこみ切りの落ち方を変える ----
    fig, ax = plt.subplots(figsize=(9, 4.3)); sets = [("主な場（1枚ずつ落ちる）", {r["times"]: r["counted"] for r in out["main"][:3]}, BLUE)] + \
        [(v["name"], v["values"], c) for v, c in zip(out["riffle_variants"], (PURPLE, "#c3b3dc", GRAY, "#d5d4ce"))]
    for j, (n, v, c) in enumerate(sets):
        for i, k in enumerate(RK):
            q = v[k]; ax.bar(i + (j - 2) * .165, q[0], .155, color=c, label=n if i == 0 else None); ax.text(i + (j - 2) * .165, q[0] + 1, f"{round_half_up(q[0], 1)}", ha="center", fontsize=8)
    ax.axhline(25, color=INK, ls=":", lw=1.3, label="でたらめな山（25%）"); ax.set_xticks(range(3)); ax.set_xticklabels([f"差しこみ切り{k}回" for k in RK]); ax.set_ylim(0, 108)
    ax.set_ylabel("上の12枚にいる割合（%）"); ax.legend(frameon=False, fontsize=9); ax.set_title("3回では落ち方で大きく違い、7回ではどれも25%に近い（始めのいちばん上の札）")
    save(fig, "a3827_riffle_ways.png", SRC + "。20,000個ずつ数えた割合", y=-.03)


if __name__ == "__main__":
    t = time.time(); main(); print("秒", round(time.time() - t, 1))
