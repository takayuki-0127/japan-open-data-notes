"""2932 大事な語が見出しの後ろ半分にある見出しを3割と置くと、表示の幅20で大事な語が切られて見えない見出しは何%なのか？（見出しの切り詰め）

架空の見出し10,000本を100組。見出しごとに大事な語を1つ決め（3割は後ろ半分、7割は前半から選んだ1字を含む語）、
幅で切ったあとに、その語の最後の字まで残っているかを数える。この場面で足した乱数は、種 [2932, 3] の一様乱数2本。
"""
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の見出し（記事2932、乱数の種 2925・2932）"
SCENE_SEED, SHARE = 2932, .3


# ---------------- 書き出しと集計の小さな関数 ----------------
ALT = [("長さのばらつき0.25", dict(sd=.25)), ("長さのばらつき0.45", dict(sd=.45)),
       ("全角だけの見出し1割", dict(kind_p=(.1, .6, .3))), ("全角だけの見出し5割", dict(kind_p=(.5, .4, .1))),
       ("語が短い（全角1〜6字だけ）", dict(full_len=((1, 3, .5), (4, 6, .5)))),
       ("語が長い（7字以上が4割）", dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15))))]
ALT_SETS, SEEDS, SEED_SETS = 20, (292501, 292502, 292503), 30
KINDS = ("全角だけ", "まざる", "半角が多い")


def band(v):
    """組ごとの値 → 平均・散らばりの幅・1組（10,000本）の10%点と90%点"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "set_q10": float(q_inv(v, .1)), "set_q90": float(q_inv(v, .9))}


def pct(x, where=None):
    return 100 * by_set(x, where)


def show(d, nd=4):
    return f"{round_half_up(d['mean'], nd)}［{round_half_up(d['lo'], nd)}〜{round_half_up(d['hi'], nd)}］"


def txt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as g:
        ks = list(rows[0]); g.write(",".join(ks) + "\n")
        for r in rows:
            g.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, d):
    return {f"{name}_{k}": v for k, v in d.items()}


def prep(**kw):
    f = make_field(**kw); c, w = cum_width(f)
    return f, c, w


def other_fields(fn, seed_fn=None):
    """置き方を変えた6つ（20組ずつ）と、種を変えて作り直した場（30組ずつ）で fn を流す"""
    a = []
    for name, kw in ALT:
        f, c, w = prep(sets=ALT_SETS, **kw)
        a.append({"setting": name, "width_mean": float(w.mean() / 2), **fn(f, c, w)}); del f, c, w
        print(" ", name, flush=True)
    s = []
    for sd in SEEDS:
        f, c, w = prep(seed=sd, sets=SEED_SETS)
        s.append({"seed": sd, **fn(f, c, w), **(seed_fn(f, c, w) if seed_fn else {})}); del f, c, w
        print(" ", sd, flush=True)
    return a, s


def write_main(name, out):
    with open(RES / name, "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)


class Key:
    """見出しごとの大事な語。share＝後ろ半分にある見出しの割合"""
    def __init__(self, f):
        N = len(f["n"]); g = np.random.default_rng([SCENE_SEED, 3])
        self.u, self.v = g.random(N), g.random(N); self.rows = np.arange(N)
        self.n = f["n"].astype(int); self.half = (self.n + 1) // 2                  # 前半は1〜half字目（切り上げ）
        self.lb = last_break(f)
        e = np.where(f["end"], np.arange(1, MAXLEN + 1, dtype=np.uint8), np.uint8(255))
        self.nx = np.minimum.accumulate(e[:, ::-1], axis=1)[:, ::-1]                 # その字を含む語の最後の字

    def word(self, share):
        rear = self.u < share; h = self.half
        p = np.where(rear, h + np.floor(self.v * (self.n - h)), np.floor(self.v * h)).astype(int)
        start = np.where(p > 0, self.lb[self.rows, np.maximum(p, 1) - 1], 0).astype(int)
        return rear, start, self.nx[self.rows, p].astype(int)


def judge(key, c, w, start, stop, W=20, back=False):
    """切られるか・大事な語が欠けるか・1字も見えないか"""
    cut = w > 2 * W; k = keep_width(c, 2 * (W - MARK))
    k = (at(key.lb, k) if back else k).astype(int)
    return cut, cut & (stop > k), cut & (start >= k)


def lost_share(f, c, w):
    key = Key(f); rear, a, b = key.word(SHARE); cut, miss, none = judge(key, c, w, a, b)
    return {**flat("miss", band(pct(miss))), "none_mean": float(pct(none).mean()), "cut_mean": float(pct(cut).mean()), "product": float(SHARE * pct(cut).mean())}


def main():
    t0 = time.time()
    f, c, w = prep()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    key = Key(f); rear, a, b = key.word(SHARE); cut, miss, none = judge(key, c, w, a, b)
    out["main"] = {"rear_pct": band(pct(rear)), "cut_pct": band(pct(cut)), "miss_pct": band(pct(miss)), "none_pct": band(pct(none)), "part_pct": band(pct(miss & ~none)),
                   "miss_all": int(miss.sum()), "product_placed": float(SHARE * pct(cut).mean()), "product_counted_share": float((pct(rear) * pct(cut) / 100).mean()), "miss_minus_product": band(pct(miss) - SHARE * pct(cut)),
                   "from_rear": band(pct(miss & rear)), "from_front": band(pct(miss & ~rear)),
                   "cut_in_rear": band(pct(cut, rear)), "cut_in_front": band(pct(cut, ~rear)),
                   "miss_of_rear": band(pct(miss, rear)), "miss_of_front": band(pct(miss, ~rear)),
                   "miss_of_cut_rear": band(pct(miss, cut & rear)), "miss_of_cut_front": band(pct(miss, cut & ~rear)), "miss_of_cut": band(pct(miss, cut)),
                   "rear_cut_but_seen": band(pct(cut & rear & ~miss)), "word_chars_mean": band(by_set(b - a))}
    _, m2, n2 = judge(key, c, w, a, b, back=True)
    out["back_to_break"] = {"miss_pct": band(pct(m2)), "none_pct": band(pct(n2)), "part_all": int((m2 & ~n2).sum()), "same_headlines_as_main": bool((m2 == miss).all())}
    shares = []
    for s in (0., .3, .5, 1.):
        r, a1, b1 = key.word(s)
        for W in WIDTHS:
            cu, m, no = judge(key, c, w, a1, b1, W)
            shares.append({"rear_share_pct": int(round(100 * s)), "display_width": W, **flat("miss", band(pct(m))), "none_mean": float(pct(no).mean()), "product": float(s * pct(cu).mean())})
    out["shares_and_widths"] = shares
    pos = np.minimum((10 * (b - .5) / key.n).astype(int), 9)                     # 大事な語の最後の字が、前から何割の所か
    ends = [{"end_place_from_pct": 10 * i, "headlines_cut": int((cut & (pos == i)).sum()), "miss_of_cut": float(100 * miss[cut & (pos == i)].mean())} for i in range(10)]
    out["by_end_place"] = ends
    wm = float(w.mean() / 2); base = lost_share(f, c, w)
    del f, c, w, key, rear, a, b, cut, miss, none, m2, n2, r, a1, b1, cu, m, no, pos
    alt, seeds = other_fields(lost_share)
    table = [{"setting": "主な場", "width_mean": wm, **base}] + alt
    out["settings"], out["remade_fields"] = table, seeds
    write_main("a2932_main.json", out)
    wcsv(RES / "shares_and_widths.csv", shares); wcsv(RES / "settings.csv", table); wcsv(DATA / "by_end_place.csv", ends)
    M = out["main"]

    # 図1：掛け算の見込みと数えた値
    fig, ax = plt.subplots(figsize=(8.8, 3.6)); pr, r1, r2, sn = M["product_placed"], M["from_rear"]["mean"], M["from_front"]["mean"], M["miss_pct"]["mean"]
    ax.barh(1, pr, color="white", edgecolor=INK, hatch="//", height=.5, label="掛け算の見込み（3割×切られる割合）")
    ax.barh(0, r1, color=GREEN, height=.5, label="大事な語が後ろ半分にある見出し"); ax.barh(0, r2, left=r1, color=LIGHT, height=.5, label="大事な語が前半にある見出し")
    ax.text(pr + .1, 1, txt(pr) + "%", va="center"); ax.text(r1 / 2, 0, txt(r1), ha="center", va="center", color="white"); ax.text(r1 + r2 / 2, 0, txt(r2), ha="center", va="center"); ax.text(sn + .1, 0, txt(sn) + "%", va="center")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["掛け算の見込み", "数えた値"]); ax.set_xlim(0, 11); ax.set_ylim(-.5, 1.5); ax.set_xlabel("大事な語が切られて見えない見出し（全部の見出しのうち、%）")
    fig.suptitle("3割を掛けるだけでは、見えない割合に合わない（表示の幅20）", fontsize=12.5, y=1.07)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(.42, 1.0)); save(fig, "a2932_product_vs_counted.png", SRC, y=-.08)

    # 図2：切り方で中身が変わる
    fig, ax = plt.subplots(figsize=(8, 4.2)); B = out["back_to_break"]
    for o, col, lab, v in ((-.18, ORANGE, "戻さない（幅で切る）", (M["none_pct"]["mean"], M["part_pct"]["mean"], sn)), (.18, BLUE, "語の切れ目まで戻す", (B["none_pct"]["mean"], 0., B["miss_pct"]["mean"]))):
        ax.bar(np.arange(3) + o, v, width=.34, color=col, label=lab)
        for i, x in enumerate(v): ax.text(i + o, x + .12, txt(x) + "%" if x else "0%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1字も見えない", "途中まで見える", "合わせて（見えない）"]); ax.set_ylim(0, 10.5); ax.set_ylabel("全部の見出しのうち（%）")
    ax.set_title("戻しても合わせた割合は同じで、途中まで見える分がなくなる", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); save(fig, "a2932_cut_rule.png", SRC + "。表示の幅20、後ろ半分3割")

    # 図3：後ろ半分の割合と表示の幅
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for W, col in zip(WIDTHS, (BLUE, ORANGE, GRAY)):
        r = [x for x in shares if x["display_width"] == W]; ax.plot([x["rear_share_pct"] for x in r], [x["miss_mean"] for x in r], "-o", color=col, lw=2, label=f"表示の幅{W}")
        for x in r: ax.text(x["rear_share_pct"], x["miss_mean"] + (-1.6 if W == 32 else 1.8), txt(x["miss_mean"]), ha="center", va="top" if W == 32 else "bottom", fontsize=9)
    ax.set_xlim(-6, 106); ax.set_ylim(-6, 77); ax.set_yticks(range(0, 71, 10)); ax.set_xticks([0, 30, 50, 100]); ax.set_xlabel("大事な語が後ろ半分にある見出しの割合（置いた値、%）"); ax.set_ylabel("大事な語が見えない見出し（%）")
    ax.set_title("見えない割合は、後ろ半分と置いた割合にほぼ沿って増える", fontsize=12); ax.legend(frameon=False, loc="upper left"); save(fig, "a2932_share_and_width.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
