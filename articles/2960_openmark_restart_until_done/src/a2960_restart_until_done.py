"""2960 印を開けたら最初からやり直す時の、1枚解き終えるまでに開く盤の数（マスを開けるパズル）"""
import json, time
from common import *

NO = 2960
NM = {SMALL: "9×9", LARGE: "30×16"}
KEY = {SMALL: "small", LARGE: "large"}
RULE = {True: "周りも", False: "1マスだけ"}


def src(seeds="2949"):
    """図の下の出典の行"""
    return f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 {seeds}）"


def R(x, nd=6):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数10桁にそろえる"""
    return round_half_up(round(float(x), 10), nd)


def pct(x):
    """割合（%）と95%の幅（値±1.96×標準誤差）"""
    p = 100 * float(np.mean(x)); s = se_pct(p, len(x))
    return {"pct": R(p), "se": R(s), "lo": R(p - 1.96 * s), "hi": R(p + 1.96 * s), "n": len(x)}


def avg(x, k=1.0):
    """平均（k 倍）と95%の幅。盤ごとの差を渡せば、同じ盤どうしの差の幅になる"""
    m = k * float(np.mean(x)); s = k * se_mean(x)
    return {"mean": R(m), "se": R(s), "lo": R(m - 1.96 * s), "hi": R(m + 1.96 * s)}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check():
    """共通の場の確かめの値との照らし合わせ"""
    got = field_check()
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bars(ax, x, rows, m="pct", **kw):
    """点と95%の幅の棒（棒は黒の細い線）"""
    y = [r[m] for r in rows]
    ax.errorbar(x, y, yerr=[[r[m] - r["lo"] for r in rows], [r["hi"] - r[m] for r in rows]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    ax.plot(x, y, **kw)


from matplotlib.patches import Patch

REMADE = [NO * 100 + k for k in range(1, 6)]
HOW = {"low": "低い", "random": "でたらめ"}


def inv(p):
    """割合（%）と幅から、1枚解き終えるまでに開く盤の平均（1÷割合）と幅"""
    return {"boards": R(100 / p["pct"]), "boards_lo": R(100 / p["hi"]), "boards_hi": R(100 / p["lo"])}


def restart(r, d):
    """印を開けてやり直した盤の、その時までに開けていた割合（%）"""
    return 100 * r["opened"][~r["win"]] / (LARGE[0] * LARGE[1] - n_marks(d, LARGE))


def cond(fd, d, around=True, guess="low"):
    r = solve(place(fd, d, around=around), fd, guess=guess, stop="hit"); p = pct(r["win"]); sh = restart(r, d)
    a, z = pct(sh >= 90), pct(sh < 10)
    return {"density_pct": R(100 * d), "marks": n_marks(d, LARGE), "first_rule": RULE[around], "choice": HOW[guess], "finished_pct": p["pct"], "finished_lo": p["lo"], "finished_hi": p["hi"], **inv(p),
            "restarts": len(sh), "restart_opened_median": R(np.median(sh)), "restart_over90_pct": a["pct"], "restart_over90_lo": a["lo"], "restart_over90_hi": a["hi"], "restart_under10_pct": z["pct"]}, r


def main():
    t0 = time.time(); out = {"field_check": check()}; fd = make_field(LARGE); rows = []; keep = None
    for ar, d, g in ((True, .15, "low"), (True, .175, "low"), (True, .20, "low"), (True, .20, "random"), (False, .20, "low")):
        c, r = cond(fd, d, ar, g); rows.append(c)
        if (ar, d, g) == (True, .20, "low"): keep = r; m = c
        print(RULE[ar], d, g, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "by_condition.csv", rows); out["by_condition"] = rows
    w = keep["win"]; clue = pct(keep["solved"]); out["clues_only"] = {"solved_pct": clue["pct"], "solved_lo": clue["lo"], "solved_hi": clue["hi"], **inv(clue)}

    # 盤1から順に開き、解き終えるたびに数え直す
    c = np.diff(np.concatenate([[-1], np.flatnonzero(w)])); p = w.mean()
    out["main"] = {**m, "in_order": {"finished": len(c), "boards": avg(c), "median": float(np.median(c)), "q90": float(np.percentile(c, 90)), "max": int(c.max()), "one_board": pct(c == 1), "over10": pct(c > 10), "left_over_boards": int(len(w) - 1 - np.flatnonzero(w)[-1]),
                   "over10_formula_pct": R(100 * (1 - p) ** 10)}}
    cnt = [{"boards": k, "times": int((c == k).sum()), "share_pct": R(100 * (c == k).mean()), "formula_pct": R(100 * p * (1 - p) ** (k - 1))} for k in range(1, int(c.max()) + 1)]
    write_csv(RES / "boards_until_done.csv", cnt)

    # やり直しが起きた所
    sh = restart(keep, .20); h = np.histogram(sh, bins=np.arange(0, 101, 10))[0]; assert h.sum() == len(sh)
    hist = [{"opened_from_pct": 10 * j, "opened_to_pct": 10 * j + 10, "restarts": int(v), "share_pct": R(100 * v / len(sh))} for j, v in enumerate(h)]; write_csv(RES / "restart_place.csv", hist)
    lose = ~w; left = 384 - keep["opened"][lose]; g = keep["guesses"][lose]
    out["restart_place"] = {"restarts": len(sh), "over90": pct(sh >= 90), "over95": pct(sh >= 95), "under10": pct(sh < 10), "median": R(np.median(sh)), "mean": R(sh.mean()), "left_cells_median": float(np.median(left)), "left_cells_in_over90_median": float(np.median(left[sh >= 90])), "left_at_most_10": pct(left <= 10),
                            "first_luck_move": pct(g == 1), "luck_moves_median": float(np.median(g)), "opened_cells_thrown_per_finish": R(keep["opened"][lose].sum() / w.sum()), "hist": hist}
    write_csv(DATA / "restart_boards.csv", [{"board": int(i) + 1, "opened": int(keep["opened"][i]), "opened_pct": R(100 * keep["opened"][i] / 384, 2), "luck_moves": int(keep["guesses"][i])} for i in np.flatnonzero(lose)])
    rem = []
    for s in REMADE:
        a = cond(make_field(LARGE, 3000, s), .20)[0]; rem.append({"seed": s, "n": 3000, **{k: a[k] for k in ("finished_pct", "boards", "restarts", "restart_opened_median", "restart_over90_pct", "restart_under10_pct")}})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem; dump(out); print("作り直し", round(time.time() - t0, 1), flush=True)

    # 図1：やり直しが起きた所
    O = COL["large"]; fig, ax = plt.subplots(figsize=(8.8, 4.5)); ax.bar([5 + 10 * j for j in range(10)], [r["share_pct"] for r in hist], width=9.2, color=O, label="30×16の盤（密度20%）で印を開けた盤")
    for r in hist: ax.text(r["opened_from_pct"] + 5, r["share_pct"] + .9, f"{R(r['share_pct'], 1):.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(0, 101, 10)); ax.set_xlim(0, 100); ax.set_ylim(0, 72); ax.set_xlabel("印を開けた時に、開け終えていた割合（%。印でない384マスのうち）"); ax.set_ylabel("やり直しになった盤の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("やり直しは、ほとんど開け終えた後に多い")
    save(fig, f"a{NO}_restart_place.png", src() + f"。やり直しになった{len(sh):,}枚\n最初の1マスとその周りは印でない決まり。最初の1マスだけの決まりでは、10%未満でのやり直しのほうが多い")

    # 図2：解き終えるまでに開いた盤の数
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); k = np.arange(1, 11); y = [cnt[i - 1]["share_pct"] for i in k]; ov = out["main"]["in_order"]["over10"]["pct"]
    ax.bar(list(k) + [11], y + [ov], color=O, width=.65, label="順に開いて数えた割合（30×16の盤）"); ax.plot(list(k) + [11], [cnt[i - 1]["formula_pct"] for i in k] + [out["main"]["in_order"]["over10_formula_pct"]], "o", color=INK, ms=5, label="式：最後まで開けた割合が毎回同じとした値")
    for a, b, f in zip(list(k) + [11], y + [ov], [cnt[i - 1]["formula_pct"] for i in k] + [0]): ax.text(a, max(b, f) + 1.3, f"{R(b, 1):.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(1, 12)); ax.set_xticklabels([f"{i}枚" for i in k] + ["11枚\n以上"]); ax.set_ylim(0, 50); ax.set_xlabel("1枚解き終えるまでに開いた盤の数"); ax.set_ylabel(f"割合（%。解き終えた{len(c):,}回のうち）"); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title(f"平均は{R(out['main']['boards'], 2):.2f}枚、中央値は{out['main']['in_order']['median']:g}枚")
    save(fig, f"a{NO}_boards_until_done.png", src(), y=-.05)

    # 図3：条件を変えた時の平均の枚数
    z = [("密度15%", rows[0], O, ""), ("密度17.5%", rows[1], O, ""), ("密度20%\n（主な場）", rows[2], O, ""), ("密度20%\nでたらめに選ぶ", rows[3], COL["random_guess"], ""), ("密度20%\n最初の1マスだけ\n印でない", rows[4], COL["first_only"], ""), ("密度20%\n止まったら\nやり直す", out["clues_only"], O, "//")]
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for i, (nm, r, col, ha) in enumerate(z):
        ax.bar(i, r["boards"], color="white" if ha else col, edgecolor=col, hatch=ha, width=.62); ax.errorbar(i, r["boards"], yerr=[[r["boards"] - r["boards_lo"]], [r["boards_hi"] - r["boards"]]], fmt="none", ecolor=INK, elinewidth=1, capsize=4); ax.text(i, r["boards_hi"] + .12, f"{R(r['boards'], 2):.2f}枚", ha="center", fontsize=10.5)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_xticks(range(6)); ax.set_xticklabels([a[0] for a in z], fontsize=9.5); ax.set_ylim(0, 8.8); ax.set_ylabel("1枚解き終えるまでに開く盤（平均、枚）")
    ax.legend(handles=[Patch(color=O, label="30×16の盤（既定の置き方）"), Patch(fc="white", ec=O, hatch="//", label="同じ置き方で、運に頼る手を使わない"), Patch(color=COL["random_guess"], label="運に頼るとき、でたらめに選ぶ"), Patch(color=COL["first_only"], label="最初の1マスだけ印でない")], frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("平均の枚数は、1÷（最後まで開けた割合）")
    save(fig, f"a{NO}_by_condition.png", src() + "。黒い棒は95%の幅、点線は1枚")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
