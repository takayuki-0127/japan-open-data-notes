"""2938 見込みの平均12人のまま、ばらつき0.5と0.1で中止の割合を比べる（開く人数の下限）"""
import json, time
from common import *

NO = 2938
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937）"


def R(x, nd=4):
    return round_half_up(x, nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def sway(v, k=1):
    """1期の振れ（10%点と90%点）"""
    return [R(k * z) for z in q_inv(v, [.1, .9])]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


WIDE, NARROW = .5, .1


def compare(W, N, m):
    """下限 m 人のときの、期ごとの中止の割合（大きい方・小さい方）"""
    return (W < m).mean(1), (N < m).mean(1)


def main():
    t0 = time.time(); out = {"field_check": field()}
    W, N = (make_field(12, s)["apply"] for s in (WIDE, NARROW)); w, n = compare(W, N, 8)
    out["main"] = {"wide_%": band(mean_band(w), 100), "narrow_%": band(mean_band(n), 100), "diff_points": band(mean_band(w - n), 100), "wide_formula_%": R(100 * exact_stop(8, 12, WIDE)), "narrow_formula_%": R(100 * exact_stop(8, 12, NARROW)),
                   "diff_formula_points": R(100 * (exact_stop(8, 12, WIDE) - exact_stop(8, 12, NARROW))), "wide_sway_sessions": sway(200 * w), "narrow_sway_sessions": sway(200 * n), "diff_sway_points": sway(w - n, 100)}
    out["apply"] = {k: {"mean": R(A.mean()), "sd": R(A.std()), "sd_formula": R((12 + (12 * s) ** 2) ** .5), "median": int(q_inv(A, .5)), "q10": int(q_inv(A, .1)), "q90": int(q_inv(A, .9))} for k, A, s in (("wide", W, WIDE), ("narrow", N, NARROW))}
    rows = []
    for m in range(5, 16):
        x, y = compare(W, N, m); r = {"minimum": m}
        for k, v in (("wide_%", x), ("narrow_%", y), ("diff_points", x - y)):
            r.update(zip((k, k + "_low", k + "_high"), band(mean_band(v), 100)))
        e, g = 100 * exact_stop(m, 12, WIDE), 100 * exact_stop(m, 12, NARROW)
        r.update({"wide_formula_%": R(e), "narrow_formula_%": R(g), "diff_formula_points": R(e - g), "terms_wide_higher_%": R(100 * (x > y).mean()), "diff_q10": sway(x - y, 100)[0], "diff_q90": sway(x - y, 100)[1]}); rows.append(r)
    write_csv(RES / "by_minimum.csv", rows); out["by_minimum"] = rows
    sp = [{"spread": s, "apply_sd_formula": R((12 + (12 * s) ** 2) ** .5), **{f"min{m}_formula_%": R(100 * exact_stop(m, 12, s)) for m in (8, 12, 14, 15)}} for s in (0, .1, .2, .3, .4, .5, .6)]
    write_csv(RES / "by_spread_formula.csv", sp); out["by_spread_formula"] = sp
    # 平均を変えたとき、何人の下限から向きが逆になるか（式）
    turn = []
    for M in (8, 10, 12, 16, 20):
        d = {m: 100 * (exact_stop(m, M, WIDE) - exact_stop(m, M, NARROW)) for m in range(1, 3 * M)}; first = min(m for m in d if d[m] < 0)
        turn.append({"mean": M, "last_minimum_wide_higher": first - 1, "diff_there_points": R(d[first - 1]), "first_minimum_wide_lower": first, "diff_at_first_points": R(d[first])})
    write_csv(RES / "turning_minimum_formula.csv", turn); out["turning_minimum_formula"] = turn
    out["remade_fields"] = {}
    for s in (293701, 293702, 293703):
        A, B = (make_field(12, c, seed=s)["apply"] for c in (WIDE, NARROW))
        out["remade_fields"][str(s)] = {f"diff_min{m}_points": band(mean_band(np.subtract(*compare(A, B, m))), 100) for m in (8, 14)}
    c, d = (np.bincount(A.ravel(), minlength=41) for A in (W, N))
    write_csv(DATA / "apply_share.csv", [{"apply": k, "wide_%": R(100 * c[k] / W.size), "narrow_%": R(100 * d[k] / N.size)} for k in range(41)])
    dump(out)

    # 図1：申し込みの数の広がり
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); k = np.arange(36)
    for v, col, lab in ((c, BLUE, "ばらつきの大きい講座（0.5）"), (d, ORANGE, "ばらつきの小さい講座（0.1）")):
        ax.plot(k, 100 * v[:36] / W.size, "o-", ms=4, color=col, label=lab)
    for m in (8, 14):
        ax.axvline(m - .5, color=INK, ls=":", lw=1.6, label="下限（8人と14人）" if m == 8 else None); ax.text(m - .7, 12.4, f"下限{m}人", ha="right", fontsize=10)
    ax.set_ylim(0, 13.4); ax.set_xlabel("締めの日の申し込みの数（人）"); ax.set_ylabel("回の割合（％）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("平均は同じ12人でも、広がりが大きいと少ない側にも多い側にも回が散る")
    save(fig, "a2938_spread_of_applications.png", SRC + "。40万回ずつ。36人以上の回は描いていない")

    # 図2：下限ごとの中止の割合
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = [r["minimum"] for r in rows]
    for key, col, lab in (("wide", BLUE, "ばらつきの大きい講座（0.5）"), ("narrow", ORANGE, "ばらつきの小さい講座（0.1）")):
        ax.plot(x, [r[key + "_formula_%"] for r in rows], color=col, lw=1.6); ax.scatter(x, [r[key + "_%"] for r in rows], color=col, s=38, zorder=3, label=lab)
    ax.axvline(12, color=GRAY, lw=1.2, label="見込みの平均12人"); ax.set_xticks(x); ax.set_ylim(0, 82); ax.set_xlabel("下限（人）"); ax.set_ylabel("中止の割合（％）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("下限13人までは大きい方が、14人からは小さい方が多く中止になる"); save(fig, "a2938_by_minimum.png", SRC + "。見込みの平均はどちらも12人。線は式、点は2,000期で数えた値")

    # 図3：差の向き
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); v = np.array([r["diff_points"] for r in rows]); x = np.array(x)
    for q, col, lab in ((v > 0, BLUE, "ばらつきの大きい方が多く中止になる"), (v < 0, ORANGE, "ばらつきの小さい方が多く中止になる")):
        ax.bar(x[q], v[q], color=col, width=.66, label=lab)
    for a, b in zip(x, v):
        ax.text(a, b + (.5 if b > 0 else -.5), f"{'+' if b > 0 else '−'}{abs(R(b, 1))}", ha="center", va="bottom" if b > 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_ylim(-9.5, 25); ax.set_xlabel("下限（人）"); ax.set_ylabel("中止の割合の差（ポイント）\n大きい方−小さい方", linespacing=1.5); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)
    ax.set_title("差は下限8人でいちばん大きく、下限14人で向きが逆になる"); save(fig, "a2938_difference_turns.png", SRC + "。見込みの平均はどちらも12人。2,000期の平均")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
