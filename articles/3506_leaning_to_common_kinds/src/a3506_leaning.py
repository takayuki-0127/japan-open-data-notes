"""3506 見る回数の半分を6種が占める場で、よく見る種へ寄せて選ぶと、全体の当たりは何ポイント動き、めったに見ない種の当たりは何ポイント動くのか？（図鑑の引き方）

共通の場（場の種3501）の表と答え間違いを使い、引く種だけを偏らせる（同じ乱数から選び直す）。場面だけの乱数はない。
"""
import json
import math
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3506。乱数の種 3501）"
REMAKE = [350101, 350102, 350103, 350104, 350105]
TOP = 6
WAYS = {"weak": .5, "strong": 1.5, "too_strong": 2.5}   # よく見る種の違いの数から引く分


def b3(v, scale=100.0):
    return [float(x) for x in band(v, scale)]


def d3(a, b):
    return b3(np.asarray(a, float) - np.asarray(b, float))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(**kw):
    """値・幅の下・幅の上の3つ組を、表の3列にする"""
    out = {}
    for k, v in kw.items():
        if isinstance(v, list):
            out[k], out[k + "_lo"], out[k + "_hi"] = v
        else:
            out[k] = v
    return out


def span(rows, key):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    v = [r[key][0] for r in rows]
    return [min(v), max(v)]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bars(ax, x, vals, nd=3, off=1.0, fs=9, **kw):
    """棒と幅の線と値の文字"""
    m = [v[0] for v in vals]
    ax.bar(x, m, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2}, **kw)
    for xi, v in zip(x, vals):
        ax.text(xi, v[2] + off, f"{round_half_up(v[0], nd):.{nd}f}", ha="center", va="bottom", fontsize=fs)
def lean_field(seed=FIELD_SEED):
    """引く種を偏らせた場。乱数が0.5より小さければ1〜6番目の種、ほかは残り58種から同じ割合で選ぶ"""
    f = make_field(seed); v = f["who_u"]
    return dict(f, who=np.where(v < .5, (v * 2 * TOP).astype(int), TOP + ((v - .5) * 2 * (KINDS - TOP)).astype(int)))


def lean_hits(f, rate, takes):
    """寄せないときと、よく見る種の違いの数から takes を引いて選んだときの当たり"""
    g = gaps(f["table"], answers(f, rate)).astype(float); top = np.zeros(KINDS); top[:TOP] = 1
    return [nearest(g - c * top, f["pick"]) == f["who"] for c in [0.] + list(takes)]


def split(h, base, top):
    x = h.astype(float) - base; s = lambda a, b: [float(i) for i in share_band(a, b)]
    return {"all": b3(h), "common": s(h, top), "rare": s(h, ~top), "all_move": b3(x), "common_move": s(x, top), "rare_move": s(x, ~top)}


def main():
    out = {"field_check": check()}
    f = lean_field(); top = f["who"] < TOP; out["common_share"] = b3(top)
    rows, per, out["main"] = [], {}, {}
    for p in (5, 10):
        h = lean_hits(f, p / 100, WAYS.values()); out["main"][p] = {}
        for name, x in zip(["none"] + list(WAYS), h):
            r = split(x, h[0], top); out["main"][p][name] = r; rows.append(flat(miss_pct=p, way=name, **r))
            per[f"{name}_{p}"] = 100 * x.mean(1)
    wcsv(RES / "by_way.csv", rows)
    wcsv(DATA / "per_table.csv", [{"table": i + 1, **{k: float(v[i]) for k, v in per.items()}} for i in range(TABLES)])

    # 答え間違いの割合を変えて、弱いと強いのどちらが全体で高いか
    ratio = (.5 / TOP) / (.5 / (KINDS - TOP))
    out["formula"] = {"common_kind_pct": 50 / TOP, "rare_kind_pct": 50 / (KINDS - TOP), "ratio": ratio, "even_miss_pct": 100 / (1 + ratio)}
    rows, out["by_miss"] = [], {}
    for p in (2, 5, 7, 8, 9, 10, 11, 12, 15, 20):
        b, w, s = lean_hits(f, p / 100, (.5, 1.5))
        r = {"none": b3(b), "weak_move": d3(w, b), "strong_move": d3(s, b), "strong_minus_weak": d3(s, w)}
        r["formula_one_more_gap"] = ratio * p / (100 - p)
        out["by_miss"][p] = r; rows.append(flat(miss_pct=p, **r))
    wcsv(RES / "by_miss.csv", rows)

    # 寄せる相手がちがう：どの種も同じ割合で見るのに、6種へ寄せる
    out["even_field"] = {}; e = make_field(); rows = []
    for p in (5, 10):
        h = lean_hits(e, p / 100, WAYS.values())
        out["even_field"][p] = {n: split(x, h[0], e["who"] < TOP) for n, x in zip(WAYS, h[1:])}
        rows += [flat(miss_pct=p, way=n, **r) for n, r in out["even_field"][p].items()]
    wcsv(RES / "even_field.csv", rows)

    rem = {5: [], 10: []}
    for s0 in REMAKE:
        fr = lean_field(s0); t = fr["who"] < TOP
        for p in (5, 10):
            h = lean_hits(fr, p / 100, WAYS.values()); r = {"seed": s0}
            for n, x in zip(["none"] + list(WAYS), h):
                q = split(x, h[0], t); r.update({f"{n}_{k}": q[k] for k in ("all", "rare", "common", "all_move", "rare_move", "common_move")})
            r["strong_minus_weak"] = d3(h[2], h[1]); rem[p].append(r)
    out["remake"] = rem; out["remake_span"] = {p: {k: span(rem[p], k) for k in rem[p][0] if k != "seed"} for p in rem}
    (RES / "a3506_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：動いた分 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), sharey=True)
    for ax, p in zip(axes, (5, 10)):
        for j, (n, lab) in enumerate((("weak", "弱い（同点のときだけ）"), ("strong", "強い（違いが1つ多くても）"))):
            v = [out["main"][p][n][k] for k in ("all_move", "rare_move", "common_move")]; x = np.arange(3) + (j - .5) * .4
            ax.bar(x, [i[0] for i in v], width=.38, color="white" if n == "weak" else PURPLE, edgecolor=PURPLE, lw=1.6, label=lab,
                   yerr=[[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2})
            for xi, i in zip(x, v):
                up = i[0] > 0; ax.text(xi, i[2] + .35 if up else i[1] - .35, f"{'＋' if up else '−'}{abs(round_half_up(i[0], 2)):.2f}", ha="center", va="bottom" if up else "top", fontsize=8.5)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(3)); ax.set_xticklabels(["全体", "めったに\n見ない58種", "よく見る\n6種"]); ax.set_title(f"答え間違い{p}%"); ax.set_ylim(-11, 21)
    axes[0].set_ylabel("寄せないときからの動き（ポイント）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("よく見る6種へ寄せると全体は上がるが、めったに見ない種は下がる", y=1.0); fig.tight_layout()
    save(fig, "a3506_moves.png", SRC)

    # ---- 図2：寄せる強さと当たり ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True); names = ["none"] + list(WAYS)
    for ax, p in zip(axes, (5, 10)):
        for k, ls, mk, lab in (("common", ":", "^", "よく見る6種"), ("all", "-", "o", "全体"), ("rare", "--", "s", "めったに見ない58種")):
            v = [out["main"][p][n][k][0] for n in names]; ax.plot(range(4), v, ls=ls, marker=mk, color=PURPLE, lw=2, label=lab)
        ax.plot([0], [out["main"][p]["none"]["all"][0]], "o", color=BLUE, ms=9, zorder=4, label="寄せない（全体）")
        ax.set_xticks(range(4)); ax.set_xticklabels(["寄せない", "弱い", "強い", "寄せすぎ"]); ax.set_xlim(-.4, 3.4); ax.set_ylim(0, 105); ax.set_title(f"答え間違い{p}%")
    axes[0].set_ylabel("名前の当たり（%）"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("寄せすぎると、全体の当たりも寄せないときより下がる", y=1.0); fig.tight_layout()
    save(fig, "a3506_how_strong.png", SRC)

    # ---- 図3：弱いと強いの入れかわり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ps = list(out["by_miss"])
    ax.plot(ps, [out["by_miss"][p]["weak_move"][0] for p in ps], "o-", color=PURPLE, mfc="white", mew=1.6, lw=1.6, ls="--", label="弱い（同点のときだけ）")
    ax.plot(ps, [out["by_miss"][p]["strong_move"][0] for p in ps], "o-", color=PURPLE, lw=2, label="強い（違いが1つ多くても）")
    ax.axhline(0, color=INK, lw=1, ls=":"); v = out["formula"]["even_miss_pct"]; ax.axvline(v, color=GRAY, lw=1.4, ls="--", label=f"式で入れかわる所（{v:.3f}%）")
    ax.set_xlabel("1問の答え間違い（%）"); ax.set_ylabel("全体の当たりの動き（ポイント）"); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlim(0, 21); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("全体でどちらの寄せ方が高いかは、答え間違いの割合で入れかわる")
    save(fig, "a3506_by_miss.png", SRC)


if __name__ == "__main__":
    main()
