"""2781 近くから1打で入る割合が80%の選手は、1つの穴の打数の平均が基準より何打多く、18の穴の合計は何打の幅に散らばるのか？（打数の数え方）

腕前 a＝0（p＝0.80）の選手を60人分作り、共通の場の18の穴を1,000大会×4日回す（240,000日分、乱数の種2781）。
1つの穴の「打数−基準」の平均と、1日（18の穴）の合計の10%点〜90%点の幅を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2781）"
NO = 2781
LEAF = "#3aa07a"          # 図の緑
R = lambda x, n=4: c.round_half_up(x, n)


def one_kind(holes, p, seed, n=1000):
    pl = c.players_from(np.zeros(60))
    pl["p"] = np.full(60, float(p))
    return c.play(holes, pl, n, np.random.default_rng(seed))


def summ(S, par, p):
    o = S - par
    r = S.sum(axis=3).ravel()
    q = {f"q{int(k * 100):02d}": int(c.q_inv(r, k)) for k in (0.05, 0.10, 0.50, 0.90, 0.95)}
    return {"p": p, "rounds": int(r.size), "near_formula_1_over_p": R(1 / p),
            "over_par_per_hole": R(o.mean()), "over_par_per_round": R(o.mean() * 18),
            "round_mean": R(r.mean()), "round_sd": R(r.std()), **q,
            "width_10_90": q["q90"] - q["q10"], "width_05_95": q["q95"] - q["q05"],
            "round_min": int(r.min()), "round_max": int(r.max()),
            "share_in_10_90_pct": R(((r >= q["q10"]) & (r <= q["q90"])).mean() * 100),
            "sd_from_holes": R(np.sqrt(S.reshape(-1, 18).var(axis=0).sum()))}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    holes, pl, _ = c.make_field()
    par = holes["par"]
    S = one_kind(holes, 0.80, NO)
    m = summ(S, par, 0.80)
    o = S - par
    out["main"] = m
    # 1つの穴の打数の分かれ方（基準との差）
    lab = [("基準より2打以上少ない", o <= -2), ("基準より1打少ない", o == -1), ("基準ちょうど", o == 0), ("基準より1打多い", o == 1),
           ("基準より2打多い", o == 2), ("基準より3打以上多い", o >= 3)]
    hole_dist = [{"kind": n, "share_pct": R(b.mean() * 100), "adds_strokes_per_hole": R((o * b).mean())} for n, b in lab]
    out["hole_split"] = hole_dist
    by_par = [{"par": k, "holes": int((par == k).sum()), "over_par_per_hole": R(o[..., par == k].mean()),
               "sd": R(S[..., par == k].std())} for k in (3, 4, 5)]
    out["by_par"] = by_par
    r = S.sum(axis=3).ravel()
    vals = np.arange(r.min(), r.max() + 1)
    cnt = np.bincount(r)[r.min():]
    wcsv(DATA / "round_total_hist.csv", [{"total": int(v), "rounds": int(k)} for v, k in zip(vals, cnt)])
    wcsv(DATA / "hole_split.csv", hole_dist)
    del S, o
    print("main", round(time.time() - t0, 1), m)
    # 確かめ：p を変える（同じ乱数）
    byp = []
    for p in (0.70, 0.80, 0.90):
        byp.append(m if p == 0.80 else summ(one_kind(holes, p, NO), par, p))
    out["by_p"] = byp
    # 確かめ：穴の距離を作り直す
    ref = []
    for k in range(1, 6):
        sd = NO * 100 + k
        h2, _, _ = c.make_field(sd)
        ref.append({"seed": sd, "dist_sum": int(h2["dist"].sum()), **summ(one_kind(h2, 0.80, sd), par, 0.80)})
    out["refield"] = ref
    out["main"]["dist_sum"] = int(holes["dist"].sum())
    wcsv(RES / "by_p.csv", [{k: v for k, v in x.items() if k != "dist_sum"} for x in byp])
    wcsv(RES / "refield.csv", ref)
    with open(RES / "a2781_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：1日の合計
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    sh = cnt / cnt.sum() * 100
    inr = (vals >= m["q10"]) & (vals <= m["q90"])
    ax.bar(vals[~inr], sh[~inr], color=LIGHT, width=0.85, label="その外")
    ax.bar(vals[inr], sh[inr], color=BLUE, width=0.85, label=f"10%点{m['q10']}打〜90%点{m['q90']}打")
    top = sh.max()
    ax.axvline(72, color=GRAY, ls="--", lw=1.2); ax.text(71.8, top * 1.10, "基準の合計72打", ha="right", fontsize=9, color=INK)
    ax.axvline(m["round_mean"], color=ORANGE, lw=1.6); ax.text(m["round_mean"] + .25, top * 1.10, f"平均{m['round_mean']:.4f}打", fontsize=9, color=INK)
    ax.set_ylim(0, top * 1.2); ax.set_xlim(62, 98)
    ax.set_xlabel("1日（18の穴）の合計の打数"); ax.set_ylabel("日の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title(f"同じ腕前の選手でも、1日の合計は10%点と90%点で{m['width_10_90']}打違う")
    save(fig, "a2781_round_total.png", SRC)
    # 図2：1つの穴の分かれ方
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    y = np.arange(6)
    v = [x["share_pct"] for x in hole_dist]
    ax.barh(y, v, color=[LEAF, LEAF, GRAY, ORANGE, ORANGE, ORANGE], height=0.62)
    for i, x in enumerate(hole_dist):
        ax.text(v[i] + 0.8, i, f"{x['share_pct']:.4f}%（平均への足し引き {x['adds_strokes_per_hole']:+.4f}打）".replace("-", "−"), va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([x["kind"] for x in hole_dist], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("穴の割合（%）")
    ax.set_title("基準より多い穴の分が、少ない穴の分を上回る")
    save(fig, "a2781_hole_split.png", SRC)
    # 図3：p を変える
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for i, x in enumerate(byp):
        ax.plot([x["q05"], x["q95"]], [i, i], color=LIGHT, lw=7, solid_capstyle="butt", label="5%点〜95%点" if i == 0 else None)
        ax.plot([x["q10"], x["q90"]], [i, i], color=BLUE, lw=13, solid_capstyle="butt", label="10%点〜90%点" if i == 0 else None)
        ax.plot(x["round_mean"], i, "o", color=ORANGE, ms=8, mec="white", label="平均" if i == 0 else None)
        ax.text(x["q95"] + .4, i, f"平均{x['round_mean']:.4f}打・幅{x['width_10_90']}打", va="center", fontsize=9)
    ax.axvline(72, color=GRAY, ls="--", lw=1.2); ax.text(71.8, -0.62, "基準の合計72打", fontsize=8.5, ha="right", va="center")
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{x['p'] * 100:.0f}%" for x in byp]); ax.set_ylabel("近くから入る割合")
    ax.set_ylim(2.6, -0.9); ax.set_xlim(66, 95); ax.set_xlabel("1日（18の穴）の合計の打数")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
    ax.set_title("入る割合を変えると、平均も幅も動く", loc="left")
    save(fig, "a2781_by_p.png", SRC, y=-0.05)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
