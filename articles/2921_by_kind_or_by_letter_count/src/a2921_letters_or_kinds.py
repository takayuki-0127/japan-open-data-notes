"""2921 戻せた割合を文字の種類ごとに平均するのと、文の中の文字の数で数えるのとで、同じ解き方の成績は何ポイント違うのか？

出る回数の順に当てはめる解き方の同じ答えを、2通りの割り方で採点する。
文字の数＝文の中の文字のうち元に戻った割合。種類ごと＝文に出た種類のうち正しく戻せた種類の割合。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

t0 = time.time()


def R(x, nd=4):
    return round_half_up(x, nd)


def P(t, nd=4):
    """［値・下の端・上の端］を％にして丸める"""
    return [R(100 * z, nd) for z in t]


def S(x, nd=1):
    """図に書く値（四捨五入、桁をそろえる）"""
    return f"{R(x, nd):.{nd}f}"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def finish(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    print("秒", round(time.time() - t0, 1))


def start():
    f = make_field(); got = rounded(field_check(f)); ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return f, {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}


NO = 2921
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
GROUPS = ((0, 1, "1位"), (1, 5, "2〜5位"), (5, 10, "6〜10位"), (10, 20, "11〜20位"), (20, 30, "21〜30位"), (30, 46, "31〜46位"))


def main():
    f, out = start(); r = f["rate"]; order = np.argsort(-r, kind="stable")
    # 数え方の例（架空のかなの並び）：「か」だけが戻せたとき
    ex = "かのかむかぬか"
    out["example"] = {"text": ex, "restored": "か", "by_letters_%": R(100 * ex.count("か") / len(ex)), "by_kinds_%": R(100 / len(set(ex)))}
    X = FOLD[make_texts(f["Q"], 5000, 2000, NO)]; rows = []
    for n in LENGTHS:
        a = run_rank(X[:, :n], r, NO); d = a["token"] - a["kind"]
        t, k, g, h = P(mean_band(a["token"])), P(mean_band(a["kind"])), P(mean_band(d)), P(share_band(a["kind"] > a["token"]))
        rows.append({"length": n, "by_letters_%": t[0], "letters_low": t[1], "letters_high": t[2], "by_kinds_%": k[0], "kinds_low": k[1], "kinds_high": k[2],
                     "diff_points": g[0], "diff_low": g[1], "diff_high": g[2], "kinds_higher_%": h[0], "kinds_higher_low": h[1], "kinds_higher_high": h[2],
                     "equal_%": R(100 * np.mean(a["kind"] == a["token"])), "kinds_seen": R(a["n_kind"].mean())})
        if n == 300:
            main_, diff = a, d
            out["ratio_letters_over_kinds_300"] = [R(z) for z in ratio_band(a["token"], a["kind"])]
    write_csv(RES / "by_length.csv", rows); out["by_length"] = rows
    # 表の順位の段ごと（300文字）
    C, ok = main_["count"], main_["ok"]; seen = C > 0; grp = []
    for i, j, nm in GROUPS + ((0, 5, "1〜5位（まとめ）"),):
        c = order[i:j]
        grp.append({"group": nm, "letters": "".join(KANA46[z] for z in c), "restored_by_kinds_%": R(100 * (ok & seen)[:, c].sum() / seen[:, c].sum()),
                    "restored_by_letters_%": R(100 * (C * ok)[:, c].sum() / C[:, c].sum()), "share_of_letters_%": R(100 * C[:, c].sum() / C.sum()), "share_of_kinds_%": R(100 * seen[:, c].sum() / seen.sum())})
    write_csv(RES / "by_rank_group_300.csv", grp); out["by_rank_group_300"] = grp
    out["diff_300_points_q10_q50_q90"] = [R(100 * q_inv(diff, q)) for q in (.1, .5, .9)]
    # 解き方②（揺さぶり30回）と、同じ1,000問の解き方①
    a = run_pair(X[:1000, :1000], r, f["L"], NO); b = run_rank(X[:1000, :1000], r, NO); pr = {"problems": 1000, "length": 1000, "kicks": KICKS}
    for nm, z in (("pair", a), ("rank_same_problems", b)):
        pr[nm] = {"by_letters_%": P(mean_band(z["token"])), "by_kinds_%": P(mean_band(z["kind"])), "diff_points": P(mean_band(z["token"] - z["kind"])), "kinds_higher_%": P(share_band(z["kind"] > z["token"]))}
    out["pair_check"] = pr
    e = np.arange(-20, 42, 2) / 100; hst = np.histogram(diff, e)[0]; assert hst.sum() == len(diff), (diff.min(), diff.max())
    out["diff_300_points_min_max"] = [R(100 * diff.min()), R(100 * diff.max())]
    write_csv(DATA / "diff_hist_300.csv", [{"from_points": R(100 * x), "to_points": R(100 * y), "problems": int(c)} for x, y, c in zip(e[:-1], e[1:], hst)])
    finish(out)

    # 図1：長さごとの2つの成績
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(5)
    for off, c, nm, k in ((-.2, ORANGE, "文の中の文字の数で数える", "letters"), (.2, GRAY, "文字の種類ごとに平均する", "kinds")):
        v = np.array([z[f"by_{k}_%"] for z in rows]); er = [v - [z[f"{k}_low"] for z in rows], [z[f"{k}_high"] for z in rows] - v]
        ax.bar(x + off, v, .38, color=c, label=nm, yerr=er, error_kw=dict(ecolor=INK, lw=1, capsize=2))
        for i, q in enumerate(v):
            ax.text(i + off, q + .55, S(q), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}文字" for n in LENGTHS]); ax.set_ylim(0, 22); ax.set_yticks(range(0, 21, 5)); ax.set_xlabel("文の長さ"); ax.set_ylabel("戻せた割合の平均（％）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"同じ答えでも、300文字では種類ごとの平均が{S(rows[2]['diff_points'])}ポイント低い")
    save(fig, f"a{NO}_two_scores_by_length.png", SRC + "。解き方①（出る回数の順）、5,000問。縦の線は平均の幅")

    # 図2：順位の段ごとの戻せる割合と、2つの数え方での重み
    fig, (p, q) = plt.subplots(1, 2, figsize=(11, 4.7)); y = np.arange(len(GROUPS)); g6 = grp[:6]
    p.barh(y, [z["restored_by_kinds_%"] for z in g6], .6, color=ORANGE, label="解き方①（出る回数の順）")
    for i, z in enumerate(g6):
        p.text(z["restored_by_kinds_%"] + .7, i, S(z["restored_by_kinds_%"]), va="center", fontsize=10)
    p.set_xlim(0, 44); p.set_xlabel("その段の種類のうち戻せた割合（％）"); p.set_title("よく出る文字ほど戻せる"); p.legend(frameon=False, loc="lower right", fontsize=10)
    for off, c, nm, k in ((-.2, ORANGE, "文字の数で数えるとき", "share_of_letters_%"), (.2, GRAY, "種類ごとに平均するとき", "share_of_kinds_%")):
        q.barh(y + off, [z[k] for z in g6], .38, color=c, label=nm)
        for i, z in enumerate(g6):
            q.text(z[k] + .7, i + off, S(z[k]), va="center", fontsize=9.5)
    q.set_xlim(0, 44); q.set_xlabel("全体に占める重み（％）"); q.set_title("その段の重みは数え方で変わる"); q.legend(frameon=False, loc="upper right", fontsize=10)
    for a_ in (p, q):
        a_.set_yticks(y); a_.set_yticklabels([z[2] for z in GROUPS]); a_.set_ylim(5.5, -1.3)
    p.set_ylabel("出る割合の表での順位"); fig.tight_layout()
    save(fig, f"a{NO}_rank_groups.png", SRC + "。300文字、5,000問")

    # 図3：問題ごとの差
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); m = 50 * (e[:-1] + e[1:]); neg = m < 0
    ax.bar(m[~neg], hst[~neg], 1.85, color=ORANGE, label="文字の数で数えた方が高いか同じ"); ax.bar(m[neg], hst[neg], 1.85, color=GRAY, label="種類ごとの方が高い")
    ax.axvline(100 * diff.mean(), color=INK, ls=":", lw=1.5, label=f"平均の差 {S(100 * diff.mean())}ポイント")
    ax.set_xlim(-12, 32); ax.set_xlabel("文字の数で数えた割合 − 種類ごとの割合（ポイント）"); ax.set_ylabel("問題の数（5,000問のうち）"); ax.legend(frameon=False)
    ax.set_title(f"{S(rows[2]['kinds_higher_%'])}%の問題では、種類ごとの方が高い")
    save(fig, f"a{NO}_diff_per_problem.png", SRC + "。解き方①（出る回数の順）、300文字")


if __name__ == "__main__":
    main()
