"""2935 2行まで出せる決まりにしたとき、切られなくなる割合と、行の変わり目で語が切れる割合（見出しの切り詰め）"""
import json, time
from common import *

NO = 2935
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


def fold(f, c, w, lb, W=20, word=False):
    """1行目に幅 W まで入れ、残りを2行目へ。word＝語の切れ目で折る（1行目に切れ目がなければ途中で折る）"""
    k = keep_width(c, 2 * W); r = at(lb, k) if word else k
    none = r == 0; r = np.where(none, k, r).astype(int); one = w > 2 * W; first = at(c, r).astype(int)
    return dict(one=one, two=one & (w.astype(int) - first > 2 * W), mid=one & (at(lb, r) < r), none=one & none, spare=(2 * W - first) / 2, r=r)


def summary(d):
    return {"saved_%": band(pct(~d["two"], d["one"])), "mid_break_%": band(pct(d["mid"], d["one"])), "still_cut_%_of_all": band(pct(d["two"]))}


def naive(f, lb_, m=2000):
    """別の作り：1本ずつ字の並びをたどって2行に分ける（合わない数）"""
    bad = 0; T = {1: 1.0, 2: .5, 3: 1.0}
    for i in range(m):
        s = [T[int(v)] for v in f["ch"][i, :f["n"][i]]]; ends = {j + 1 for j in range(len(s)) if f["end"][i, j]}; one = sum(s) > 20
        k = 0; x = 0.0
        while k < len(s) and x + s[k] <= 20: x += s[k]; k += 1
        for word, d in lb_.items():
            r = max([e for e in ends if e <= k], default=k) if word else k
            bad += (one and sum(s[r:]) > 20) != bool(d["two"][i]); bad += (one and r not in ends) != bool(d["mid"][i])
    return bad


def draw_line(ax, y, s, ends):
    """見出しの1行を、語ごとの箱で描く（ends＝その字の後ろが語の切れ目か）"""
    x = x0 = 0.0
    for v, e in zip(s, ends):
        t = .5 if v == HALF else 1.0
        ax.add_patch(plt.Rectangle((x, y - .3), t, .6, facecolor={FULL: LIGHT, HALF: "white", SYM: GREEN}[v], edgecolor="#b9b8b1", lw=.6)); x += t
        if e: ax.add_patch(plt.Rectangle((x0, y - .3), x - x0, .6, facecolor="none", edgecolor=INK, lw=1.6)); x0 = x
    if x > x0: ax.plot([x, x0, x0, x], [y - .3, y - .3, y + .3, y + .3], color=INK, lw=1.6)
    return x


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}; lb = last_break(f)
    D = {word: fold(f, c, w, lb, 20, word) for word in (False, True)}; names = {False: "幅で折る", True: "語の切れ目で折る"}
    out["naive_2000_mismatch"] = naive(f, D); one = D[False]["one"]; out["one_line_cut_%"] = band(pct(one))
    out["main"] = {}
    for word, d in D.items():
        out["main"][names[word]] = {**summary(d), "saved_spread": spread(pct(~d["two"], one)), "mid_break_spread": spread(pct(d["mid"], one)), "no_break_in_line1_%": band(pct(d["none"], one)), "line1_spare_width": band(by_set(d["spare"], one)),
                                    "saved_and_not_broken_%": band(pct(~d["two"] & ~d["mid"], one)), "still_cut_per_10000": band(num(d["two"]))}
    a, b = D[False]["two"], D[True]["two"]
    out["word_minus_width"] = {"saved_pt": band(pct(~b, one) - pct(~a, one)), "still_cut_pt_of_all": band(pct(b) - pct(a)), "still_cut_times": band(pct(b) / pct(a)), "cut_only_when_word": int((b & ~a).sum()), "cut_only_when_width": int((a & ~b).sum())}
    out["one_line_40"] = {"cut_%": band(pct(w > 80)), "two_lines_minus_one_line40_pt": band(pct(a) - pct(w > 80)), "word_fold_minus_one_line40_pt": band(pct(b) - pct(w > 80))}
    rows = []
    for W in WIDTHS:
        for word in (False, True):
            d = D[word] if W == 20 else fold(f, c, w, lb, W, word)
            rows.append({"width": W, "fold": names[word], "one_line_cut_%": R(pct(d["one"]).mean()), **{x: y for k, v in summary(d).items() for x, y in flat(k, v).items()}, "no_break_in_line1_%": R(pct(d["none"], d["one"]).mean()), "one_line_cut_n": int(d["one"].sum()), "two_line_cut_n": int(d["two"].sum())})
    write_csv(RES / "by_width.csv", rows); out["by_width"] = rows
    kd = [{"kind": n, "one_line_cut_%": R(pct(one, f["kind"] == j).mean()), "fold": names[word], **flat("saved_%", band(pct(~D[word]["two"], one & (f["kind"] == j)))), **flat("mid_break_%", band(pct(D[word]["mid"], one & (f["kind"] == j))))} for j, n in enumerate(KINDS) for word in (False, True)]
    write_csv(RES / "by_kind.csv", kd); out["by_kind"] = kd
    var = [{"case": "主な場", "sets": SETS, "fold": names[word], **{x: y for k, v in summary(D[word]).items() for x, y in flat(k, v).items()}} for word in (False, True)]
    for k, kw in ALT.items():
        g = prep(sets=20, **kw); l2 = last_break(g[0])
        var += [{"case": k, "sets": 20, "fold": names[word], **{x: y for q, v in summary(fold(*g, l2, 20, word)).items() for x, y in flat(q, v).items()}} for word in (False, True)]
    write_csv(RES / "variants.csv", var); out["variants"] = var
    sp = {word: np.bincount(np.rint(2 * D[word]["spare"][one]).astype(int), minlength=41) for word in D}
    write_csv(DATA / "line1_spare.csv", [{"spare_width": x / 2, "headlines_width_fold": int(sp[False][x]), "headlines_word_fold": int(sp[True][x])} for x in range(41)])
    out["remade_fields"] = {}
    for s in REMADE:
        g = prep(seed=s, sets=30); l2 = last_break(g[0]); out["remade_fields"][str(s)] = {names[word]: summary(fold(*g, l2, 20, word)) for word in (False, True)}
    # 図に描く1本：幅で折ると語が切れて2行に収まり、語の切れ目で折ると2行目が20を超える最初の見出し（半角と記号のあるもの）
    i = int(np.flatnonzero(b & ~a & D[False]["mid"] & (f["ch"] == HALF).any(1) & (f["ch"] == SYM).any(1))[0]); s = [int(v) for v in f["ch"][i, :f["n"][i]]]; e = f["end"][i, :f["n"][i]].tolist(); r0, r1 = int(D[False]["r"][i]), int(D[True]["r"][i])
    out["example"] = {"headline_no": i + 1, "chars": len(s), "width": float(w[i] / 2), "line1_chars_width_fold": r0, "line1_chars_word_fold": r1, "marks": "".join("/全半記"[v] + ("|" if z else "") for v, z in zip(s, e))}
    dump(out)

    A, B = out["main"]["幅で折る"], out["main"]["語の切れ目で折る"]; pair = (("幅で折る（語の途中でも折る）", A, ORANGE), ("語の切れ目で折る", B, BLUE))
    # 図1：切られなくなる割合と、語が切れる割合
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for j, (n, z, col) in enumerate(pair):
        v = [z["saved_%"][0], z["mid_break_%"][0]]; ax.bar([x + (j - .5) * .36 for x in range(2)], v, width=.34, color=col, label=n)
        for x, y in enumerate(v): ax.text(x + (j - .5) * .36 + (0 if y else .06), y + 1.5, f"{R(y, 1)}%" if y else "0%（作りどおり）", ha="center", fontsize=11)
    ax.set_xticks(range(2)); ax.set_xticklabels(["2行にすると切られなくなる", "行の変わり目で語が切れる"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(-.5, 1.6); ax.set_ylabel("1行の幅20で切られていた見出しの\nうちの割合（％）")
    ax.legend(frameon=False, ncol=2, loc="upper center"); ax.set_title("2行にすると大半が切られなくなるが、折り方で語の切れ方が違う"); save(fig, "a2935_saved_and_broken.png", SRC + "。1行の幅20で2行まで")

    # 図2：表示の幅ごと
    fig, (p, q) = plt.subplots(1, 2, figsize=(10, 4.4)); by = {(z["width"], z["fold"]): z for z in rows}
    for j, (n, k, col) in enumerate((("1行だけ", None, INK), ("2行・幅で折る", "幅で折る", ORANGE), ("2行・語の切れ目で折る", "語の切れ目で折る", BLUE))):
        v = [by[(W, k or "幅で折る")]["still_cut_%_of_all" if k else "one_line_cut_%"] for W in WIDTHS]; p.bar([x + (j - 1) * .27 for x in range(3)], v, width=.25, color=col, label=n)
        for x, y in enumerate(v): p.text(x + (j - 1) * .27, y + 1.2, f"{R(y, 1)}" if y >= .05 else f"{R(y, 2)}" if y else "0", ha="center", fontsize=9)
    for j, (n, col) in enumerate((("幅で折る", ORANGE), ("語の切れ目で折る", BLUE))):
        v = [by[(W, n)]["mid_break_%"] for W in WIDTHS]; q.bar([x + (j - .5) * .33 for x in range(3)], v, width=.3, color=col)
        for x, y in enumerate(v): q.text(x + (j - .5) * .33, y + 1.2, f"{R(y, 1)}" if y else "0", ha="center", fontsize=9.5)
    p.set_ylabel("切られる見出し（全部の見出しのうち、％）"); p.set_title("切られる見出し"); q.set_ylabel("変わり目で語が切れる\n（2行になる見出しのうち、％）"); q.set_title("行の変わり目で語が切れる見出し"); p.legend(frameon=False, fontsize=9.5)
    for z in (p, q): z.set_xticks(range(3)); z.set_xticklabels([f"表示の幅{W}" for W in WIDTHS]); z.set_ylim(0, 100)
    fig.tight_layout(w_pad=2.5); save(fig, "a2935_by_width.png", SRC)

    # 図3：1本の例
    fig, ax = plt.subplots(figsize=(9.6, 4)); L = [s[:r0], s[r0:], s[:r1], s[r1:]]; E_ = [e[:r0], e[r0:], e[:r1], e[r1:]]; y = (0, 1, 2.6, 3.6); xe = [draw_line(ax, y[j], L[j], E_[j]) for j in range(4)]
    ax.plot([20, 20], [-.5, 4.1], color=INK, ls=":", lw=1.6); ax.text(max(xe[0], 20) + .4, 0, "語の途中で折れる", va="center", fontsize=10.5); ax.text(20.4, 1, "2行目に収まる", va="center", fontsize=10.5); ax.text(20.4, 2.6, "語の切れ目で折れる", va="center", fontsize=10.5); ax.text(max(xe[3], 20) + .4, 3.6, "20を超えるので切られる", va="center", fontsize=10.5)
    ax.set_yticks(y); ax.set_yticklabels(["幅で折る　1行目", "2行目", "語の切れ目で折る　1行目", "2行目"]); ax.set_ylim(4.2, -.6); ax.set_xlim(0, 29); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("幅（全角1字＝1）"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=z, edgecolor="#b9b8b1") for z in (LIGHT, "white", GREEN)] + [plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=INK, lw=1.6), plt.Line2D([], [], color=INK, ls=":", lw=1.6)]
    ax.legend(h, ["全角", "半角", "記号", "1つの語", "表示の幅20"], frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.4, -.17)); ax.set_title("同じ見出しでも、語の切れ目で折ると2行目が長くなる"); save(fig, "a2935_one_example.png", SRC + f"。{i + 1}本目の見出し。切る前の2行目を描いた", y=-.14)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
