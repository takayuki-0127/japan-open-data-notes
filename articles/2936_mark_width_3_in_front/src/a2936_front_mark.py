"""2936 見出しの前に幅3の印を付けたとき、切られる割合がどれだけ増えるか（見出しの切り詰め）"""
import json, math, time
from common import *

NO = 2936
SRC = f"出典：作成者が置いた架空の見出し（記事{NO}、乱数の種 2925）"
KINDS = ("全角だけ", "まざる", "半角が多い")
ALT = {"長さのばらつき0.25": dict(sd=.25), "長さのばらつき0.45": dict(sd=.45), "全角だけの見出し1割": dict(kind_p=(.1, .6, .3)),
       "全角だけの見出し5割": dict(kind_p=(.5, .4, .1)), "語が短い（全角1〜6字）": dict(full_len=((1, 3, .5), (4, 6, .5))),
       "語が長い（7字以上4割）": dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15)))}
REMADE = (292501, 292502, 292503)


def R(x, nd=4):
    return round_half_up(x, nd)


def band(v):
    """組ごとの値から［平均, 下, 上］（散らばりの幅）"""
    return [R(z) for z in mean_band(v)]


def spread(v):
    """10,000本の1組を1回数えたときの振れ（10%点〜90%点）"""
    return [R(z) for z in q_inv(v, [.1, .9])]


def pct(x, where=None):
    return 100 * by_set(x, where)


def num(x):
    return PER_SET * by_set(x)


def prep(**kw):
    f = make_field(**kw); c, w = cum_width(f)
    return f, c, w


def field(f):
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check(f))
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def flat(name, b):
    return dict(zip((name, name + "_low", name + "_high"), b))


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


MARKW = 3


def formula(W, m):
    """（式）全角だけの見出しで、印の幅 m を付けたとき表示の幅 W で切られる割合（％）"""
    return 50 * math.erfc(math.log((W - m + .5) / LEN_MEDIAN) / LEN_SD / math.sqrt(2))


def effect(w, W=20, m=MARKW, where=None):
    a, b = pct(w > 2 * W, where), pct(w > 2 * (W - m), where)
    return {"no_mark_%": band(a), "mark_%": band(b), "up_pt": band(b - a), "times": band(b / a)}


def naive(f, w, m=2000):
    """別の作り：1本ずつ、印の幅3から字の幅を足していく（合わない数）"""
    T = {1: 1.0, 2: .5, 3: 1.0}
    return sum((3 + sum(T[int(v)] for v in f["ch"][i, :f["n"][i]]) > 20) != bool(w[i] > 34) for i in range(m))


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f), "naive_2000_mismatch": naive(f, w)}
    out["main"] = effect(w); out["main"]["up_spread"] = spread(pct(w > 34) - pct(w > 40)); out["main"]["times_spread"] = spread(pct(w > 34) / pct(w > 40))
    k0, k1 = keep_width(c, 38).astype(int), keep_width(c, 32).astype(int); old, new = w > 40, (w > 34) & (w <= 40)
    out["chars"] = {"old_cut_lose": band(by_set(k0 - k1, old)), "old_cut_kept_no_mark": band(by_set(k0, old)), "old_cut_kept_mark": band(by_set(k1, old)),
                    "new_cut_chars": band(by_set(f["n"], new)), "new_cut_lose": band(by_set(f["n"].astype(int) - k1, new)), "new_cut_per_10000": band(num(new))}
    out["formula_full_only"] = {str(W): {"no_mark_%": R(formula(W, 0)), "mark_%": R(formula(W, 3)), "up_pt": R(formula(W, 3) - formula(W, 0)), "times": R(formula(W, 3) / formula(W, 0))} for W in WIDTHS}
    grid = [{"width": W, "mark": m, **{x: y for k, v in effect(w, W, m).items() for x, y in flat(k, v).items()}} for W in WIDTHS for m in range(0, 6)]
    write_csv(RES / "mark_width.csv", grid); out["mark_width"] = grid
    out["by_kind"] = {n: effect(w, where=f["kind"] == j) for j, n in enumerate(KINDS)}
    g = np.random.default_rng([2936, 3]).random(len(w)) < .3; p0, p1 = pct(w > 40), pct(w + 6 * g.astype(int) > 40)
    out["mark_on_30%"] = {"marked_%": band(pct(g)), "cut_%": band(p1), "up_pt": band(p1 - p0), "times": band(p1 / p0), "main_up_times_0.3": R(.3 * (pct(w > 34) - p0).mean())}
    rows = [{"case": "主な場", "sets": SETS, **{x: y for k, v in effect(w).items() for x, y in flat(k, v).items()}}]
    for k, kw in ALT.items(): rows.append({"case": k, "sets": 20, **{x: y for a, v in effect(prep(sets=20, **kw)[2]).items() for x, y in flat(a, v).items()}})
    write_csv(RES / "variants.csv", rows); out["variants"] = rows
    out["remade_fields"] = {str(s): {k: v for k, v in effect(prep(seed=s, sets=30)[2]).items() if k in ("up_pt", "times")} for s in REMADE}
    h = np.bincount(w, minlength=121); write_csv(DATA / "width_counts.csv", [{"width": x / 2, "headlines": int(h[x])} for x in range(10, 121)])
    dump(out)

    by = {(z["width"], z["mark"]): z for z in grid}; COL = (BLUE, ORANGE, GRAY)
    # 図1：ポイントと倍
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for q, key, top, tl, form in ((ax[0], "up_pt", 20, "増えたポイント", "{:.1f}ポイント"), (ax[1], "times", 2, "何倍になったか", "{:.2f}倍")):
        for i, W in enumerate(WIDTHS):
            v = by[(W, 3)][key]; q.bar(i, v, color=COL[i], width=.58, label=f"表示の幅{W}（{R(by[(W, 3)]['no_mark_%'], 1)}→{R(by[(W, 3)]['mark_%'], 1)}%）" if key == "up_pt" else None); q.text(i, v + top * .015, form.format(R(v, 1 if key == "up_pt" else 2)), ha="center")
        q.set_ylim(0, top); q.set_xticks(range(3)); q.set_xticklabels([f"幅{W}" for W in WIDTHS]); q.set_title(tl)
    ax[0].set_ylabel("切られる割合の増え（ポイント）"); ax[1].set_ylabel("印あり÷印なし（倍）"); ax[1].axhline(1, color="#6b6a64", lw=1); fig.tight_layout(w_pad=2.5)
    fig.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .01), fontsize=10); fig.suptitle("幅3の印で増えたポイントは表示の幅32でいちばん小さく、倍ではいちばん大きい", y=1.04, fontsize=12.5); save(fig, "a2936_points_and_times.png", SRC, y=-.09)

    # 図2：印の幅ごと
    fig, q = plt.subplots(figsize=(8.8, 4.7))
    for i, W in enumerate(WIDTHS):
        v = [by[(W, m)]["mark_%"] for m in range(6)]; q.plot(range(6), v, color=COL[i], lw=2, marker="o", label=f"表示の幅{W}")
        for m, y in enumerate(v): q.text(m, y + 2.4, f"{R(y, 1)}", ha="center", fontsize=9.5)
    q.set_ylim(0, 105); q.set_yticks(range(0, 101, 20)); q.set_xticks(range(6)); q.set_xticklabels(["印なし"] + [f"幅{m}" for m in range(1, 6)]); q.set_xlabel("見出しの前に付ける印の幅"); q.set_ylabel("切られる見出しの割合（％）"); q.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15))
    q.set_title("印の幅が大きいほど切られ、増え方は表示の幅で違う"); save(fig, "a2936_mark_width.png", SRC, y=-.1)

    # 図3：見出しの種類ごと
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for q, key, top, tl, form in ((ax[0], "up_pt", 22, "増えたポイント", "{:.1f}ポイント"), (ax[1], "times", 2.2, "何倍になったか", "{:.2f}倍")):
        for i, (n, z) in enumerate(out["by_kind"].items()):
            v = z[key][0]; q.bar(i, v, color=COL[i], width=.58, label=f"{n}（{R(z['no_mark_%'][0], 1)}→{R(z['mark_%'][0], 1)}%）" if key == "up_pt" else None); q.text(i, v + top * .015, form.format(R(v, 1 if key == "up_pt" else 2)), ha="center")
        q.set_ylim(0, top); q.set_xticks(range(3)); q.set_xticklabels(KINDS); q.set_title(tl)
    ax[0].set_ylabel("切られる割合の増え（ポイント）"); ax[1].set_ylabel("印あり÷印なし（倍）"); ax[1].axhline(1, color="#6b6a64", lw=1); fig.tight_layout(w_pad=2.5)
    fig.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .01), fontsize=10); fig.suptitle("見出しの種類で分けると、増えたポイントの順と倍の順はちょうど逆になる（表示の幅20・印の幅3）", y=1.04, fontsize=12.5); save(fig, "a2936_by_kind.png", SRC, y=-.09)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
