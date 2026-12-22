"""2791 4日の合計の打数で並べるのと、穴ごとに打数の少ない順に点を付けて足すのとで、1位が入れかわる大会は何%なのか？（打数の数え方）

企画166の共通の場（場の種2781、上限なし）。穴ごとの点＝60人の中の順位（同じ打数は順位の平均）を72穴で足し、少ない方が上。
確かめの場の作り直しは seed 279101〜279105。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
TEAL = "#3aa07a"          # common.py の GREEN は転がす打の境（20）に使われているので、緑の色はここで置く
SRC = "出典：作成者が置いた架空のデータ（記事2791）"


def topk_by_total(tot, k):
    """合計の少ない順（同じなら記号の若い順）に k 人の選手番号"""
    key = tot.astype(np.int64) * 1000 + np.arange(tot.shape[1])[None, :]
    return np.argsort(key, axis=1)[:, :k]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out):
    with open(c.RES / "a2791_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def rank_points(S):
    """穴ごとの順位の点（同じ打数は順位の平均）の合計（大会, 選手）。少ないほど上"""
    pts = np.zeros((S.shape[0], S.shape[2]))
    for i in range(0, S.shape[0], 100):
        s = S[i:i + 100]
        cnt = np.stack([(s == v).sum(axis=2) for v in range(c.MAX_STROKE + 1)], axis=-1)     # (大会, 日, 穴, 打数)
        less = np.cumsum(cnt, axis=-1) - cnt
        idx = s.transpose(0, 1, 3, 2)
        pts[i:i + 100] = (np.take_along_axis(less, idx, -1) + (np.take_along_axis(cnt, idx, -1) + 1) / 2).sum(axis=(1, 2))
    return pts


def top3_points(S):
    """その穴でいちばん少ない打数に3点、次に少ない打数に2点、3番目に1点、ほかは0点（同じ打数は同じ点）。
    並べ方をそろえるため符号を逆にして返す（少ないほど上）"""
    pts = np.zeros((S.shape[0], S.shape[2]))
    for i in range(0, S.shape[0], 100):
        s = S[i:i + 100]
        ex = np.stack([(s == v).any(axis=2) for v in range(c.MAX_STROKE + 1)], axis=-1)
        lower = np.cumsum(ex, axis=-1) - ex                 # その打数より少ない打数が何種類出たか
        k = np.take_along_axis(lower, s.transpose(0, 1, 3, 2), -1)
        pts[i:i + 100] = np.maximum(3 - k, 0).sum(axis=(1, 2))
    return -pts


def order_by_points(pts, tot):
    """点→合計→記号の若い順 に並べた選手番号"""
    return np.lexsort((np.broadcast_to(np.arange(tot.shape[1]), tot.shape), tot, pts), axis=1)


def measure(S, pl, fn=rank_points):
    tot = c.totals(S); pts = fn(S); ix = np.arange(len(tot))
    o = order_by_points(pts, tot); wp = o[:, 0]; wt = c.winner_countback(S, c.ORDER_LAST9)
    rt = c.rank_min(tot)
    t10 = topk_by_total(tot, 10); inp = np.zeros(tot.shape, bool); np.put_along_axis(inp, o[:, :10], True, 1)
    best = int(np.argmax(pl["a"]))
    d = {"winner_differs_pct": R((wp != wt).mean() * 100), "points_winner_total_rank_mean": R(rt[ix, wp].mean()),
         "tie_in_points_pct": R(((pts == pts.min(1, keepdims=True)).sum(1) > 1).mean() * 100),
         "top10_swapped_mean": R((~np.take_along_axis(inp, t10, 1)).sum(1).mean()),
         "best_skill_wins_total_pct": R((wt == best).mean() * 100), "best_skill_wins_points_pct": R((wp == best).mean() * 100)}
    return d, tot, pts, wt, wp, rt


def main():
    t0 = time.time()
    out = start()
    holes, pl, S = c.simulate_field()
    m, tot, pts, wt, wp, rt = measure(S, pl)
    ix = np.arange(len(tot)); df = wp != wt
    tied = (rt == 1).sum(1) > 1
    m["share_total_tied_first_pct"] = R(tied.mean() * 100)
    m["differs_not_tied_pct_of_all"] = R((df & ~tied).mean() * 100)
    m["differs_tied_pct_of_all"] = R((df & tied).mean() * 100)
    m["differs_among_not_tied_pct"] = R(df[~tied].mean() * 100); m["differs_among_tied_pct"] = R(df[tied].mean() * 100)
    m["points_winner_total_rank_mean_when_differs"] = R(rt[ix, wp][df].mean())
    m["points_winner_total_rank_max"] = int(rt[ix, wp].max())
    gap = tot[ix, wp] - tot.min(1)
    m["stroke_gap_when_differs_mean"] = R(gap[df].mean()); m["stroke_gap_when_differs_max"] = int(gap[df].max())
    out["main"] = m
    # 入れかわった大会で、2人の1位の穴の中身を比べる
    ov = S - holes["par"]
    prof = []
    for name, w in (("合計の1位", wt), ("穴ごとの点の1位", wp)):
        x = ov[ix, :, w][df]                                # (大会, 日, 穴)
        prof.append({"winner": name, "total_mean": R(tot[ix, w][df].mean()), "points_mean": R(pts[ix, w][df].mean()),
                     "holes_under": R((x < 0).sum((1, 2)).mean()), "holes_par": R((x == 0).sum((1, 2)).mean()),
                     "holes_plus1": R((x == 1).sum((1, 2)).mean()), "holes_plus2_or_more": R((x >= 2).sum((1, 2)).mean())})
    out["profile_when_differs"] = prof
    s2 = np.sort(tot, axis=1); g = s2[:, 1] - s2[:, 0]
    bg = []
    for lo, hi, nm in ((0, 0, "0打（同じ合計）"), (1, 1, "1打"), (2, 2, "2打"), (3, 4, "3〜4打"), (5, 999, "5打以上")):
        q = (g >= lo) & (g <= hi)
        bg.append({"gap_1st_2nd": nm, "tournaments": int(q.sum()), "winner_differs": int(df[q].sum()), "winner_differs_pct": R(df[q].mean() * 100)})
    out["by_gap"] = bg
    rob = [dict(variant="主な決まり（順位の点・上限なし）", **measure(S, pl)[0]),
           dict(variant="上限（基準＋3）あり", **measure(c.cap(S, holes), pl)[0]),
           dict(variant="少ない打数から3点・2点・1点", **measure(S, pl, top3_points)[0])]
    del S
    for j in range(1, 6):
        sd = 2791 * 100 + j
        _, p2, S2 = c.simulate_field(seed=sd)
        rob.append(dict(variant=f"場を作り直す（seed {sd}）", **measure(S2, p2)[0]))
        del S2
        print(sd, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    dump(out)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_gap.csv", bg); wcsv(c.RES / "profile_when_differs.csv", prof)
    wcsv(c.DATA / "winners.csv", [{"tournament": i + 1, "winner_total": f"P{wt[i]+1:02d}", "winner_points": f"P{wp[i]+1:02d}", "best_total": int(tot[i].min()),
                                   "points_winner_total": int(tot[i, wp[i]]), "points_winner_rank_by_total": int(rt[i, wp[i]]), "gap_1st_2nd": int(g[i])} for i in ix])
    # 図1：点の1位の、合計での順位
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rr = rt[ix, wp]; cnt = [int(((rr == r) & ~df).sum()) for r in range(1, 7)]; cd = [int(((rr == r) & df).sum()) for r in range(1, 7)]
    cd[5] = int(((rr >= 6) & df).sum())
    ax.bar(range(1, 7), cnt, color=c.BLUE, width=0.65, label="1位が同じ大会")
    ax.bar(range(1, 7), cd, bottom=cnt, color=c.ORANGE, width=0.65, label="1位が入れかわった大会")
    for r in range(6):
        ax.text(r + 1, cnt[r] + cd[r] + 12, f"{cnt[r]+cd[r]}", ha="center", fontsize=10)
    ax.set_xticks(range(1, 7)); ax.set_xticklabels(["1位", "2位", "3位", "4位", "5位", "6位以下"])
    ax.set_xlabel("穴ごとの点で1位の選手の、合計の打数での順位（同じ合計は同じ順位）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.set_ylim(0, 960); ax.legend(frameon=False, fontsize=9.5); ax.set_title(f"1位が入れかわるのは{m['winner_differs_pct']:.1f}%の大会")
    c.save(fig, "a2791_points_winner_rank.png", SRC)
    # 図2：1位と2位の差ごと
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = [b["winner_differs_pct"] for b in bg]
    ax.bar(range(5), y, color=c.ORANGE, width=0.6)
    for i, b in enumerate(bg):
        ax.text(i, y[i] + 1.2, f"{R(y[i],1):.1f}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{b['gap_1st_2nd']}\n（{b['tournaments']}大会）" for b in bg], fontsize=9.5)
    ax.set_ylim(0, max(y) * 1.2); ax.set_xlabel("合計の打数の、いちばん少ない人と次の人の差"); ax.set_ylabel("1位が入れかわった大会の割合（%）")
    ax.set_title("合計の差が小さい大会ほど、1位が入れかわる")
    c.save(fig, "a2791_by_gap.png", SRC)
    # 図3：入れかわった大会の2人の1位の穴の中身
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = ["holes_under", "holes_par", "holes_plus1", "holes_plus2_or_more"]; x = np.arange(4)
    for i, (p, col) in enumerate(zip(prof, (c.BLUE, c.ORANGE))):
        v = [p[k] for k in ks]; ax.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=col, label=p["winner"])
        for a, b in zip(x, v):
            ax.text(a + (i - 0.5) * 0.38, b + 0.6, f"{R(b,2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["基準より少ない", "基準ちょうど", "基準＋1", "基準＋2以上"])
    ax.set_ylabel("72穴のうちの穴の数（平均）"); ax.set_ylim(0, 52); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title(f"1位が入れかわった{int(df.sum())}大会の、2人の1位の穴の内わけ")
    c.save(fig, "a2791_profile.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
