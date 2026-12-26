"""3790 同じ20組で柄が20種類・10種類・5種類だと、机に並ぶ片方のいちばん多い枚数は何枚ずつに減るか（靴下の片割れ）"""
import csv, json
from math import comb
from common import *

SRC = "出典：作成者が置いた架空の靴下の山（乱数の種 3789）"
KINDS = (20, 10, 5, 4, 2, 1)
RULES = {"共通の場": {}, "相手が少し近くにかたまる（強さ0.3）": dict(near=.3), "相手がかなり近くにかたまる（強さ0.6）": dict(near=.6), "どの組も1枚目が全部先に出る": dict(left_first=True)}
LOOK = {20: dict(color=BLUE), 10: dict(facecolor="white", edgecolor=ORANGE, linewidth=1.8), 5: dict(color=ORANGE)}


def fs(k):
    """場の種：主な場は 3789、作り直しは 378901〜378905"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "band_low": lo, "band_high": hi}


def spread(v):
    """回ごとの幅：10%点・真ん中・90%点と、いちばん小さい値・大きい値"""
    v = np.asarray(v)
    return {"q10": int(q_inv(v, .1)), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "min": int(v.min()), "max": int(v.max())}


def place(main, again):
    """主な値が、作り直し5通りのいちばん小さい値〜大きい値のどこにあるか"""
    lo, hi = min(again), max(again)
    return {"main": main, "remake_values": again, "remake_min": lo, "remake_max": hi, "place": "下に外れる" if main < lo else "上に外れる" if main > hi else "範囲の中"}


def write_csv(path, rows):
    """小数は四捨五入で4桁。名前にコンマが入れば引用符で囲む"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([round_half_up(x, 4) if isinstance(x, float) else x for x in r.values()])


def write_json(path, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def whisker(ax, x, b):
    ax.plot([x, x], [b["band_low"], b["band_high"]], color=INK, lw=1.2)


def half_same(order):
    """20組のうち始めの10組は同じ柄1種類、残り10組は全部違う柄のときの、いちばん多い枚数［回］"""
    pat = np.where(order < 20, 0, order // 2); R = len(order); r = np.arange(R); odd = np.zeros((R, 20), bool); s = np.zeros(R, int); top = s.copy()
    for t in range(order.shape[1]):
        h = odd[r, pat[:, t]]; s += np.where(h, -1, 1); odd[r, pat[:, t]] = ~h; top = np.maximum(top, s)
    return top


def by_hand(order, kinds, runs=300):
    """別の作り：1枚ずつ、机の片方の柄を集合で持って進める"""
    out = []
    for row in order[:runs].tolist():
        desk, top = set(), 0
        for s in row:
            desk ^= {s // 2 % kinds}; top = max(top, len(desk))
        out.append(top)
    return out


def main():
    out = {}; o = draw_order(); peak = {n: desk_path(o, n).max(1) for n in KINDS}; rem = {n: [] for n in KINDS}; hs = []
    for k in range(1, 6):
        q = draw_order(fs(k)); hs.append(float(half_same(q).mean()))
        for n in KINDS:
            rem[n].append(float(desk_path(q, n).max(1).mean()))
    out["main"] = {n: {**band(peak[n]), **spread(peak[n]), "reach_limit_pct": float((peak[n] == n).mean() * 100)} for n in KINDS}
    out["remake"] = {n: place(float(peak[n].mean()), rem[n]) for n in KINDS}
    out["ratio_to_20"] = {n: dict(zip(("value", "band_low", "band_high"), ratio_band(peak[n], peak[20]))) for n in KINDS[1:]}
    out["compare"] = {n: band(fold(o, n)["compare"]) for n in (20, 10, 5)}
    h = half_same(o); out["half_same"] = {**band(h), **spread(h)}; out["half_same_remake"] = place(float(h.mean()), hs); out["half_same_minus_10kinds"] = band(h - peak[10])
    out["two_kinds_stay_at_1_pct"] = comb(20, 10) / comb(40, 20) * 100          # 2種類で、机がずっと1枚以下のままの確からしさ
    out["not_fewer_pct"] = {"10kinds_ge_20kinds": float((peak[10] >= peak[20]).mean() * 100), "5kinds_ge_10kinds": float((peak[5] >= peak[10]).mean() * 100)}
    out["by_hand_same"] = {n: by_hand(o, n) == peak[n][:300].tolist() for n in KINDS}
    rules = {}
    for name, kw in RULES.items():
        q = draw_order(**kw); rules[name] = {n: band(desk_path(q, n).max(1)) for n in (20, 10, 5)}
        rules[name]["ratio10"], rules[name]["ratio5"] = (rules[name][n]["mean"] / rules[name][20]["mean"] for n in (10, 5))
    out["rules"] = rules
    write_json(RES / "a3790_main.json", out)
    write_csv(RES / "by_kinds.csv", [{"kinds": n, "pairs_per_kind": 20 // n, "peak": b["mean"], "peak_band_low": b["band_low"], "peak_band_high": b["band_high"], "reach_limit_pct": b["reach_limit_pct"], "remake_min": out["remake"][n]["remake_min"], "remake_max": out["remake"][n]["remake_max"]} for n, b in out["main"].items()])
    write_csv(RES / "rules.csv", [{"rule": r, **{f"peak_{n}_kinds": v[n]["mean"] for n in (20, 10, 5)}, "ratio_10_to_20": v["ratio10"], "ratio_5_to_20": v["ratio5"]} for r, v in rules.items()])
    write_csv(DATA / "peak_counts.csv", [{"kinds": n, "peak": k, "runs": int((peak[n] == k).sum())} for n in KINDS for k in range(peak[n].min(), peak[n].max() + 1)])

    # 図1：種類ごとと上限
    fig, ax = plt.subplots(figsize=(8, 4.4)); m = out["main"]
    for i, n in enumerate(KINDS):
        ax.bar(i, m[n]["mean"], width=.55, **LOOK.get(n, dict(color=GRAY))); whisker(ax, i, m[n]); ax.text(i, max(m[n]["mean"], n if n <= 5 else 0) + .5, f"{r1(m[n]['mean'])}枚", ha="center")
        ax.plot([i - .36, i + .36], [n, n], ":", color=INK, lw=1.8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, **LOOK[20]), plt.Rectangle((0, 0), 1, 1, **LOOK[10]), plt.Rectangle((0, 0), 1, 1, **LOOK[5]), plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Line2D([], [], color=INK, ls=":", lw=1.8)],
              labels=["20種類（全部違う柄）", "10種類", "5種類", "4・2・1種類（確かめ）", "上限（柄の種類の数）"], frameon=False, fontsize=9.5)
    ax.set_xticks(range(6), [f"{n}種類" for n in KINDS]); ax.set_ylim(0, 21.5); ax.set_yticks(range(0, 21, 5)); ax.set_ylabel("いちばん多い枚数の平均（枚）"); ax.set_title("柄の種類を減らすと、机に並ぶ片方は減る（どれも20組）"); save(fig, "a3790_by_kinds.png", SRC + "。20,000回の平均")

    # 図2：回ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.6), sharex=True)
    for ax, n in zip(axes, (20, 10, 5)):
        k = np.arange(1, 21); v = [(peak[n] == i).mean() * 100 for i in k]; v = np.array(v); ax.bar(k[v > 0], v[v > 0], width=.8, label=f"{n}種類：平均{r1(peak[n].mean())}枚", **LOOK[n]); ax.axvline(n, color=INK, ls=":", lw=1.6, label=f"上限の{n}枚"); ax.set_ylim(0, 68); ax.legend(frameon=False, fontsize=9.5, loc="upper right" if n < 20 else "upper left"); ax.set_ylabel("回の割合（%）")
    axes[0].set_title("5種類では、上限の5枚に届く回が半分を超える"); axes[2].set_xlabel("いちばん多い枚数（枚）"); axes[2].set_xticks(range(1, 21)); axes[2].set_xlim(.3, 20.7); fig.tight_layout(); save(fig, "a3790_spread.png", SRC + "。20,000回")

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(8, 4.4)); short = ["でたらめ\n（共通の場）", "少し近くに\n（強さ0.3）", "かなり近くに\n（強さ0.6）", "1枚目が\n全部先"]
    for j, n in enumerate((20, 10, 5)):
        for i, r in enumerate(RULES):
            v = rules[r][n]["mean"]; ax.bar(i + (j - 1) * .27, v, width=.24, label=f"{n}種類" if i == 0 else None, **LOOK[n]); ax.text(i + (j - 1) * .27, v + .35, r1(v), ha="center", fontsize=9)
    ax.set_xticks(range(4), short); ax.set_ylim(0, 22.5); ax.set_yticks(range(0, 21, 5)); ax.set_ylabel("いちばん多い枚数の平均（枚）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("5種類の枚数は、取り出す順が変わってもあまり動かない"); save(fig, "a3790_rules.png", SRC + "。それぞれ20,000回の平均")


if __name__ == "__main__":
    main()
