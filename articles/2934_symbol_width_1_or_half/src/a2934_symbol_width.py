"""2934 記号の幅を1と数える決まりを0.5に変えたときの、切られる割合とはみ出す本数（見出しの切り詰め）"""
import json, time
from common import *

NO = 2934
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


def run(f, c, w, W=20):
    """数える決まり2通り（記号を1・0.5）×本当の幅2通り。切られる・はみ出す・切らずに入るのに切られる"""
    c5, w5 = cum_width(f, True); cut1, cut5 = w > 2 * W, w5 > 2 * W
    k1, k5 = keep_width(c, 2 * (W - 1)), keep_width(c5, 2 * (W - 1))
    show_over = np.where(cut5, at(c, k5).astype(int) + 2, w)       # 本当の幅は1なのに、0.5と数えて切った
    show_back = np.where(cut1, at(c5, k1).astype(int) + 2, w5)     # 本当の幅は0.5なのに、1と数えて切った
    right1 = np.where(cut1, at(c, k1).astype(int) + 2, w); right5 = np.where(cut5, at(c5, k5).astype(int) + 2, w5)
    return dict(cut1=cut1, cut5=cut5, k1=k1, k5=k5, over=show_over > 2 * W, amount=(show_over - 2 * W) / 2, back=show_back > 2 * W, right=(right1 > 2 * W) | (right5 > 2 * W), extra=cut1 & ~cut5)


def summary(d):
    a, b = pct(d["cut1"]), pct(d["cut5"]); o = d["over"]
    return {"cut_count1_%": band(a), "cut_count05_%": band(b), "drop_pt": band(a - b), "over_per_10000": band(num(o)), "over_not_cut_per_10000": band(num(o & ~d["cut5"])), "over_after_cut_per_10000": band(num(o & d["cut5"]))}


def naive(f, d, m=2000):
    """別の作り：1本ずつ字の並びをたどり、0.5と数えて切った見出しの本当の幅を出す（合わない数）"""
    bad = 0; T = {1: 1.0, 2: .5, 3: 1.0}; H = {1: 1.0, 2: .5, 3: .5}
    for i in range(m):
        s = [int(v) for v in f["ch"][i, :f["n"][i]]]; cut = sum(H[v] for v in s) > 20; x = 0.0; t = 0.0
        for v in s:
            if cut and x + H[v] > 19: break
            x += H[v]; t += T[v]
        t += cut
        bad += (t > 20) != bool(d["over"][i]); bad += cut != bool(d["cut5"][i])
    return bad


def draw_line(ax, y, s, dots=True):
    """見出し1本を、字の幅の箱で描く（全角・半角・記号・「…」）"""
    x = 0.0
    for v in s:
        t = .5 if v == HALF else 1.0
        ax.add_patch(plt.Rectangle((x, y - .3), t, .6, facecolor={FULL: LIGHT, HALF: "white", SYM: GREEN}[v], edgecolor="#6b6a64", lw=.8)); x += t
    if dots:
        ax.add_patch(plt.Rectangle((x, y - .3), 1, .6, facecolor=INK, edgecolor=INK, lw=.8)); ax.text(x + .5, y, "…", color="white", ha="center", va="center", fontsize=10); x += 1
    return x


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}
    d = run(f, c, w); out["naive_2000_mismatch"] = naive(f, d); sy = (f["ch"] == SYM).sum(1)
    out["symbols"] = {"has_%": band(pct(sy > 0)), "per_headline": band(by_set(sy))}
    a, b, o, cut5 = pct(d["cut1"]), pct(d["cut5"]), d["over"], d["cut5"]
    out["main"] = summary(d)
    out["main"].update({"drop_spread": spread(a - b), "over_spread": spread(num(o)), "over_%_of_all": band(pct(o)), "over_%_of_cut_headlines": band(pct(o, cut5)), "over_%_of_headlines_with_symbol": band(pct(o, sy > 0)),
                        "amount_mean": band(by_set(d["amount"], o)), "amount_max": float(d["amount"].max()), "not_cut_over_same_as_drop": bool(((o & ~cut5) == d["extra"]).all()),
                        "kept_chars_count1": band(by_set(d["k1"], cut5)), "kept_chars_count05": band(by_set(d["k5"], cut5)), "kept_more": band(by_set(d["k5"].astype(int) - d["k1"], cut5))})
    am = [{"over_width": x / 2, "per_10000_not_cut": R(num(o & ~cut5 & (d["amount"] == x / 2)).mean()), "per_10000_after_cut": R(num(o & cut5 & (d["amount"] == x / 2)).mean()), "share_%": R(100 * (d["amount"][o] == x / 2).mean())} for x in range(1, 7)]
    write_csv(DATA / "over_amount.csv", am); out["over_amount"] = am
    need = d["cut5"]
    out["reverse_true05_count1"] = {"over": int(d["back"].sum()), "cut_though_fits_per_10000": band(num(d["extra"])), "cut_though_fits_spread": spread(num(d["extra"])), "cut_shorter_than_needed_per_10000": band(num(need & (d["k1"] < d["k5"]))), "chars_lost_too_early": band(by_set(d["k5"].astype(int) - d["k1"], need & (d["k1"] < d["k5"])))}
    out["count_matches_true_width_over"] = int(d["right"].sum())
    rows = [{"case": "主な場（表示の幅20・記号20%）", "width": 20, "sym_%": 20, "sets": SETS, **{x: y for k, v in out["main"].items() if k in summary(d) for x, y in flat(k, v).items()}}]
    add = lambda name, W, sp, n, q: rows.append({"case": name, "width": W, "sym_%": sp, "sets": n, **{x: y for k, v in summary(q).items() for x, y in flat(k, v).items()}})
    add("表示の幅12", 12, 20, SETS, run(f, c, w, 12)); add("表示の幅32", 32, 20, SETS, run(f, c, w, 32))
    for sp in (.1, .4): add(f"記号の付く割合{round(100 * sp)}%", 20, round(100 * sp), 20, run(*prep(sets=20, sym_p=sp)))
    for k, kw in ALT.items(): add(k, 20, 20, 20, run(*prep(sets=20, **kw)))
    write_csv(RES / "variants.csv", rows); out["variants"] = rows
    out["remade_fields"] = {str(s): {k: v for k, v in summary(run(*prep(seed=s, sets=30))).items() if k in ("drop_pt", "over_per_10000")} for s in REMADE}
    # 図に描く1本：25字以下で、切ったのに1.5以上はみ出す最初の見出し
    i = int(np.flatnonzero(o & cut5 & (d["amount"] >= 1.5) & (f["n"] <= 26))[0]); s = [int(v) for v in f["ch"][i, :f["n"][i]]]
    out["example"] = {"headline_no": i + 1, "chars": int(f["n"][i]), "kept_count1": int(d["k1"][i]), "kept_count05": int(d["k5"][i]), "over_by": float(d["amount"][i]), "marks": "".join("/全半記"[v] for v in s)}
    dump(out)

    # 図1：2つの物差し
    m = {k: v[0] for k, v in out["main"].items() if isinstance(v, list)}
    fig, (p, q) = plt.subplots(1, 2, figsize=(9.6, 4.4)); x = ["1と数える\n（画面の幅と同じ）", "0.5と数える\n（画面の幅は1）"]
    p.bar(x, [m["cut_count1_%"], m["cut_count05_%"]], color=(BLUE, ORANGE), width=.55); p.set_ylim(0, 40); p.set_ylabel("切られる見出しの割合（％）"); p.set_title("切られる割合は少しだけ下がる")
    for i_, z in enumerate((m["cut_count1_%"], m["cut_count05_%"])): p.text(i_, z + .7, f"{R(z, 1)}%", ha="center")
    nc, ac = m["over_not_cut_per_10000"], m["over_after_cut_per_10000"]
    q.bar(x, [0, ac], color=ORANGE, width=.55, label="切って「…」を付けたのに、はみ出す"); q.bar(x, [0, nc], bottom=[0, ac], color="white", edgecolor=ORANGE, hatch="////", width=.55, label="切られずに、はみ出す")
    q.text(0, 15, "0本", ha="center"); q.text(1, ac / 2, f"{R(ac, 0):.0f}本", ha="center", color="white"); q.text(1.31, ac + nc / 2, f"{R(nc, 0):.0f}本", va="center"); q.text(1, nc + ac + 15, f"合わせて{R(m['over_per_10000'], 0):.0f}本", ha="center")
    q.set_ylim(0, 1250); q.set_xlim(-.5, 1.65); q.set_ylabel("はみ出す見出し（10,000本のうちの本数）"); q.set_title("はみ出す見出しは大きく増える"); q.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(w_pad=2.5); save(fig, "a2934_two_measures.png", SRC + "。表示の幅20")

    # 図2：1本の例
    fig, ax = plt.subplots(figsize=(9.6, 3.5)); lab = ("記号を1と\n数えて切る", "記号を0.5と\n数えて切る", "切る前")
    end = [draw_line(ax, 0, s[:d["k1"][i]]), draw_line(ax, 1, s[:d["k5"][i]]), draw_line(ax, 2, s, False)]
    ax.axvline(20, color=INK, ls=":", lw=1.6)
    ax.text(end[1] + .3, 1, f"{end[1] - 20:g} はみ出す", va="center", fontsize=10.5); ax.text(20.3, 0, "幅20に収まる", va="center", fontsize=10.5)
    ax.set_yticks(range(3)); ax.set_yticklabels(lab); ax.set_ylim(2.6, -.6); ax.set_xlim(0, max(end[2], 25) + .5); ax.set_xticks(range(0, 26, 5)); ax.set_xlabel("画面での幅（全角1字＝1）"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=z, edgecolor="#6b6a64") for z in (LIGHT, "white", GREEN, INK)] + [plt.Line2D([], [], color=INK, ls=":", lw=1.6)]
    ax.legend(h, ["全角（幅1）", "半角（幅0.5）", "記号（画面では幅1）", "末尾の「…」（幅1）", "表示の幅20"], frameon=False, ncol=5, fontsize=9, columnspacing=1.2, handletextpad=.5, loc="upper center", bbox_to_anchor=(.46, -.2))
    ax.set_title("記号を小さく数えると、切ったあとでも枠を越える"); save(fig, "a2934_one_example.png", SRC + f"。{i + 1}本目の見出し", y=-.17)

    # 図3：記号の割合と表示の幅
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.4)); by = {(z["width"], z["sym_%"]): z for z in rows[:5]}
    sets = [([(20, 10), (20, 20), (20, 40)], ["10%", "20%\n（主な場）", "40%"], [ORANGE] * 3, "語の後ろに記号が付く割合（表示の幅20）"), ([(12, 20), (20, 20), (32, 20)], ["12", "20\n（主な場）", "32"], [BLUE, ORANGE, GRAY], "表示の幅（記号の割合20%）")]
    for j, (ks, tl, col, xl) in enumerate(sets):
        for r, (key, yl, top, form) in enumerate((("drop_pt", "切られる割合の下がり（ポイント）", 4, "{:.1f}"), ("over_per_10000", "はみ出す見出し（10,000本のうち）", 2200, "{:,.0f}本"))):
            v = [by[k][key] for k in ks]; ax[r, j].bar(range(3), v, color=col, width=.55); ax[r, j].set_ylim(0, top); ax[r, j].set_xticks(range(3)); ax[r, j].set_xticklabels(tl)
            for i_, z in enumerate(v): ax[r, j].text(i_, z + top * .02, form.format(R(z, 1 if r == 0 else 0)), ha="center")
            if j == 0: ax[r, j].set_ylabel(yl, fontsize=10)
        ax[1, j].set_xlabel(xl)
    fig.suptitle("下がるポイントは小さくても、はみ出す本数は記号の割合と表示の幅で大きく動く", fontsize=12.5); fig.tight_layout()
    fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=z) for z in (BLUE, ORANGE, GRAY)], [f"表示の幅{W}" for W in WIDTHS], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .01)); save(fig, "a2934_symbols_and_width.png", SRC + "。記号の割合10・40%は20組、ほかは100組", y=-.055)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
