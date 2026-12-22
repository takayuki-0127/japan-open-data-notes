"""3029 1番目と2番目の相関の差が0.1以上のときだけ年を決めると、何%が決まり、決めた中のまちがいは何%か（年輪の照合）

共通の場（場の種3021）の10,000回。2番目は、選んだ位置を除いた全部の位置の中でいちばん高い相関（隣の年も入れる）。
この場面で足す乱数はない（場の乱数だけを使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, tree, corr_all, best, mean_band, q_inv, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, BASE, DATA, RES, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3029）。"
LINES = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2)
REMAKE = [302101, 302102, 302103]


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100.0))


def dif(x, y):
    """同じ回どうしで引いた差（ポイント）"""
    return pct(np.asarray(x, dtype=float) - np.asarray(y, dtype=float))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """3つ組を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def look(f, n, share):
    """木1を照らす。返り値：当たったか、1番目と2番目の相関、選んだ位置、2番目の位置、本当の位置"""
    x, s = tree(f, n, share)
    c = corr_all(x, f["g"][:, :BASE])
    p, a, b = best(c)
    c[np.arange(len(p)), p] = -np.inf
    return p == s, a, b, p, c.argmax(1), s


def judge(ok, m):
    """m の回だけ決めたとき"""
    return {"decided": pct(m), "wrong_in_decided": pct(~ok[m]), "right_not_decided": pct(ok & ~m), "wrong_decided_of_all": pct(~ok & m),
            "n_decided": int(m.sum()), "n_wrong": int((~ok & m).sum())}


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    ref = f["g"][:, :BASE]
    out["by_gap"], rows = [], []
    for n, share in ((50, .4), (30, .4), (80, .4), (50, .6)):
        ok, a, b, p, p2, s = look(f, n, share)
        _, ua, ub = best(corr_all(f["own"][0][:, :n], ref))
        gap, ugap = a - b, ua - ub
        for t in LINES:
            m = gap >= t
            r = {"years": n, "share": share, "gap": t, "places": BASE - n + 1, **judge(ok, m), "unrelated_decided": pct(ugap >= t)}
            # 同じ数の木を、差でなく相関の高い順に選んだとき
            k = int(m.sum())
            top = np.zeros(len(a), bool); top[np.argsort(-a, kind="stable")[:k]] = True
            r["same_number_by_height_wrong"] = pct(~ok[top])
            out["by_gap"].append(r)
            rows.append({"years": n, "share": share, "gap": t, **flat("decided", r["decided"]), **flat("wrong_in_decided", r["wrong_in_decided"]),
                         "right_not_decided": r["right_not_decided"][0], "unrelated_decided": r["unrelated_decided"][0],
                         "same_number_by_height_wrong": r["same_number_by_height_wrong"][0]})
        if n == 50 and share == .4:
            g0, ok0 = gap, ok
            out["by_height"] = [{"height": h, **judge(ok, a >= h), "unrelated_decided": pct(ua >= h)} for h in (.4, .45, .5, .55)]
            m = gap >= .1
            away = np.abs(p - s)
            out["where"] = {"second_is_true_when_wrong_pct": pct((p2 == s)[~ok]), "second_is_true_when_wrong_decided_pct": pct((p2 == s)[~ok & m]),
                            "second_is_true_when_wrong_not_decided_pct": pct((p2 == s)[~ok & ~m]),
                            "second_next_year_pct": pct(np.abs(p - p2) == 1), "away_median_wrong_decided": int(q_inv(away[~ok & m], .5)),
                            "away_median_wrong_all": int(q_inv(away[~ok], .5)), "away_within10_wrong_decided_pct": pct((away <= 10)[~ok & m])}
            out["gap_swing"] = {"right": [float(q_inv(gap[ok], q)) for q in (.05, .5, .95)], "wrong": [float(q_inv(gap[~ok], q)) for q in (.05, .5, .95)],
                                "unrelated": [float(q_inv(ugap, q)) for q in (.05, .5, .95)]}
    out["main"] = [r for r in out["by_gap"] if r["years"] == 50 and r["share"] == .4 and r["gap"] == .1][0]
    write_csv(RES / "by_gap.csv", rows)
    del f, ref

    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd)
        ok, a, b, *_ = look(g, 50, .4)
        _, ua, ub = best(corr_all(g["own"][0][:, :50], g["g"][:, :BASE]))
        m = a - b >= .1
        out["remake"].append({"seed": sd, "wrong_all": float((~ok).mean() * 100), "decided": float(m.mean() * 100), "wrong_in_decided": float((~ok[m]).mean() * 100),
                              "right_not_decided": float((ok & ~m).mean() * 100), "unrelated_decided": float((ua - ub >= .1).mean() * 100)})
        del g
    (RES / "a3029_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：差の分布 ----
    edges = np.round(np.arange(0, .4201, .02), 2)
    h1 = np.histogram(g0[ok0], edges)[0]; h2 = np.histogram(g0[~ok0], edges)[0]
    write_csv(DATA / "gap_histogram.csv", [{"gap_from": float(e), "gap_to": float(e2), "right": int(i), "wrong": int(j)} for e, e2, i, j in zip(edges, edges[1:], h1, h2)])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    mid = edges[:-1] + .01
    ax.bar(mid, h1, width=.0185, color=BLUE, label="選んだ位置が当たり")
    ax.bar(mid, h2, width=.0185, bottom=h1, color=ORANGE, label="選んだ位置が外れ")
    ax.axvline(.1, color=INK, ls=":", lw=1.4)
    ax.text(.105, 2050, f"差0.1以上なら決める\n→ 決まるのは{num(out['main']['decided'][0])}%、\n　 その中の外れは{num(out['main']['wrong_in_decided'][0])}%", fontsize=10.5, va="top")
    ax.set_xlim(0, .42); ax.set_ylim(0, 2800); ax.set_xlabel("1番目と2番目の相関の差"); ax.set_ylabel("木の数（10,000本のうち）")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("差が小さい所ほど外れが多く、0.1以上にも外れは残る")
    save(fig, "a3029_gap_histogram.png", SRC + "50年分を351か所で照らす。共有の強さ0.4")

    # ---- 図2：線ごとの内わけ ----
    R = [r for r in out["by_gap"] if r["years"] == 50 and r["share"] == .4]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(R):
        wd = r["wrong_decided_of_all"][0]; rd = r["decided"][0] - wd; rn = r["right_not_decided"][0]; wn = 100 - r["decided"][0] - rn
        bot = 0
        for v, col, ht in ((rd, BLUE, None), (wd, ORANGE, None), (wn, ORANGE, "//"), (rn, BLUE, "//")):
            ax.bar(i, v, bottom=bot, color=col if ht is None else "white", hatch=ht, edgecolor="white" if ht is None else col, width=.7, lw=.8)
            if v >= 3:
                ax.text(i, bot + v / 2, num(v, 1), ha="center", va="center", fontsize=9.5 if v >= 4 else 8, color="white" if ht is None else INK,
                        bbox=None if ht is None else dict(facecolor="white", edgecolor="none", pad=1))
            bot += v
    ax.set_xticks(range(len(R))); ax.set_xticklabels(["全部決める"] + [f"{r['gap']:g}以上" for r in R[1:]])
    ax.set_xlabel("年を決めることにする、1番目と2番目の差"); ax.set_ylabel("木の割合（%）"); ax.set_ylim(0, 100)
    ax.legend(handles=[Patch(facecolor=BLUE, label="決めて当たり"), Patch(facecolor=ORANGE, label="決めて外れ"),
                       Patch(facecolor="white", edgecolor=ORANGE, hatch="//", label="決めない（選べば外れ）"), Patch(facecolor="white", edgecolor=BLUE, hatch="//", label="決めない（選べば当たり）")],
              frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.16), columnspacing=1.2)
    ax.set_title("差の線を上げると、当たっていた木も多く手放す")
    save(fig, "a3029_breakdown.png", SRC + "50年分、共有の強さ0.4、10,000本", y=-.1)

    # ---- 図3：年数・共有の強さで線の意味が変わる ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for (n, share, ls, mk) in ((30, .4, ":", "^"), (50, .4, "-", "o"), (80, .4, "--", "s"), (50, .6, "-.", "D")):
        q = [r for r in out["by_gap"] if r["years"] == n and r["share"] == share]
        ax.plot([r["gap"] for r in q], [r["wrong_in_decided"][0] for r in q], ls=ls, marker=mk, color=ORANGE, mfc=ORANGE if share == .4 and n == 50 else "white", lw=1.8, label=f"{n}年分・共有の強さ{share}")
        for r in q:
            ax.plot([r["gap"]] * 2, [max(r["wrong_in_decided"][1], 0), r["wrong_in_decided"][2]], color=INK, lw=.9)
    ax.axvline(.1, color=INK, ls=":", lw=1.2)
    for n, share, dy in ((30, .4, 3), (50, .4, 3), (80, .4, 3)):
        v = [r for r in out["by_gap"] if r["years"] == n and r["share"] == share and r["gap"] == .1][0]["wrong_in_decided"][0]
        ax.text(.103, v + dy, f"{num(v)}%", fontsize=10)
    ax.set_xlim(-.005, .21); ax.set_ylim(0, 85); ax.set_xlabel("年を決めることにする、1番目と2番目の差（この値以上）"); ax.set_ylabel("決めた中のまちがい（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("同じ差0.1でも、残るまちがいは年数と共有の強さで大きく違う")
    save(fig, "a3029_wrong_by_condition.png", SRC + "10,000本ずつ。細い線は平均の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
