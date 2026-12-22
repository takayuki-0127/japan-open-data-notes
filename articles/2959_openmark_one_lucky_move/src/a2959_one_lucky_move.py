"""2959 解けなかった盤のうち、運に頼る1手を通れば最後まで解ける割合（マスを開けるパズル）"""
import json, time
from common import *

NO = 2959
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


REMADE = [NO * 100 + k for k in range(1, 6)]


def one(size, d, around=True, seed=FIELD_SEED, n=N_BOARDS, fd=None):
    """解けなかった盤を、1手目が印／印でなくそのまま解けた／印でなく、また止まった、に分ける"""
    fd = fd or make_field(size, n, seed); r = solve(place(fd, d, around=around), fd); s = ~r["solved"]
    passed = s & (r["first_hit"] != 1); ok = (r["guesses"] == 1) & r["win"]; allp, thr = pct(ok[s]), pct(ok[passed])
    row = {"board": KEY[size], "density_pct": R(100 * d), "marks": n_marks(d, size), "first_rule": RULE[around], "unsolved": int(s.sum()), "first_is_mark": int((s & ~passed).sum()), "passed": int(passed.sum()), "solved_after_one": int(ok[s].sum()), "stuck_again": int((passed & ~ok).sum()),
           **{f"all_{k}": allp[k] for k in ("pct", "se", "lo", "hi")}, **{f"passed_{k}": thr[k] for k in ("pct", "se", "lo", "hi")}, "first_is_mark_pct": R(100 * (s & ~passed).sum() / s.sum()), "stuck_again_pct": R(100 * (passed & ~ok).sum() / s.sum())}
    return row, r, s, passed, ok


def main():
    t0 = time.time(); out = {"field_check": check()}; rows, moves, share = [], [], []
    for size in (SMALL, LARGE):
        fd = make_field(size)
        for ar, d in ((True, .10), (True, .15), (True, .20), (False, .20)):
            row, r, s, passed, ok = one(size, d, ar, fd=fd); rows.append(row)
            if ar and d == .20:
                for k in (1, 2, 3, 5, 10, 999):                    # 印を1つも開けずに、k 手以内で最後まで
                    moves.append({"board": KEY[size], "within_moves": "何手でも" if k == 999 else k, **pct(((r["guesses"] <= k) & r["win"])[s])})
                b = np.minimum(r["open_share"] // 10, 9).astype(int)
                for j in range(10):
                    w = s & (b == j); v = passed & (b == j); q, a = pct(ok[v]), pct(ok[w])
                    share.append({"board": KEY[size], "opened_from_pct": 10 * j, "opened_to_pct": 10 * j + 10, "unsolved": int(w.sum()), **{f"passed_{k}": q[k] for k in ("n", "pct", "lo", "hi")}, "all_pct": a["pct"], "first_is_mark_pct": R(100 * (r["first_hit"][w] == 1).mean())})
                if size == SMALL:
                    out["one_move_boards"] = {"guesses_is_1_pct": R(100 * (r["guesses"][s] == 1).mean()), "of_which_mark_pct": R(100 * r["hits"][s & (r["guesses"] == 1)].mean()), "guesses_is_1": int((r["guesses"][s] == 1).sum())}
            print(NM[size], RULE[ar], d, round(time.time() - t0, 1), flush=True)
    out["main"] = rows[2]; out["by_condition"], out["within_moves"], out["by_opened_share"] = rows, moves, share
    write_csv(RES / "by_condition.csv", rows); write_csv(RES / "within_moves.csv", moves); write_csv(RES / "by_opened_share.csv", share)
    rem = [{"seed": s, **{k: v for k, v in one(SMALL, .20, seed=s)[0].items() if k in ("unsolved", "all_pct", "passed_pct", "first_is_mark_pct")}} for s in REMADE]
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem; dump(out)
    m = out["main"]
    write_csv(DATA / "unsolved_breakdown.csv", [{"kind": a, "boards": m[k]} for a, k in (("1手目が印だった", "first_is_mark"), ("1手目が印でなく、あとは手がかりだけで解けた", "solved_after_one"), ("1手目が印でなく、また止まった", "stuck_again"))])

    # 図1：解けなかった盤の内わけ
    fig, ax = plt.subplots(figsize=(9.4, 3.9)); n = m["unsolved"]
    lab = [("止まって、1手目を運に頼った盤（全部）", n), ("1手目が印でなかった盤", m["passed"]), ("そのあと手がかりだけで解けた盤", m["solved_after_one"])]
    ax.barh(range(3), [v for _, v in lab], color=COL["small"], height=.55, label="9×9の盤（密度20%）")
    note = [f"{n:,}枚", f"{m['passed']:,}枚", f"{m['solved_after_one']:,}枚\n全部の{R(m['all_pct'], 2):.2f}%、1手目が印でなかった盤の{R(m['passed_pct'], 2):.2f}%"]
    for i, t in enumerate(note): ax.text(lab[i][1] + 70, i, t, va="center", fontsize=10.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([a for a, _ in lab]); ax.invert_yaxis(); ax.set_xlim(0, 8000); ax.set_xlabel("盤の数（10,000枚のうち）"); ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, .0)); ax.set_title("1手で済む割合は、どの盤を分母にするかで変わる", pad=10)
    save(fig, f"a{NO}_breakdown.png", src(), y=-.04)

    # 図2：密度と盤の大きさ
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True, gridspec_kw={"wspace": .08})
    for ax, s, c in ((axes[0], SMALL, COL["small"]), (axes[1], LARGE, COL["large"])):
        q = [r for r in rows if r["board"] == KEY[s] and r["first_rule"] == "周りも"]; x = np.arange(3)
        for p, mk, face, nm, up in (("passed", "o", c, "1手目が印でなかった盤のうち", 1), ("all", "s", "white", "解けなかった盤全部のうち", -1)):
            bars(ax, x, [{"pct": r[f"{p}_pct"], "lo": r[f"{p}_lo"], "hi": r[f"{p}_hi"]} for r in q], color=c, marker=mk, ms=8, mfc=face, ls="-" if up > 0 else "--", label=nm, zorder=4)
            for i, r in enumerate(q): ax.text(i + .07 * up, r[f"{p}_pct"] + 3.4 * up, f"{R(r[f'{p}_pct'], 1):.1f}%", ha="left" if up > 0 else "right", va="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{r['density_pct']:g}%\n（{r['marks']}個）" for r in q]); ax.set_xlim(-.45, 2.5); ax.set_ylim(0, 100); ax.set_xlabel("印の密度"); ax.set_title(f"{NM[s]}の盤"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axes[0].set_ylabel("運に頼る1手だけで最後まで開いた割合（%）")
    save(fig, f"a{NO}_by_density.png", src() + "。黒い棒は95%の幅", y=-.05)

    # 図3：止まった時に開けていた割合ごと
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True, gridspec_kw={"wspace": .08})
    for ax, s, c in ((axes[0], SMALL, COL["small"]), (axes[1], LARGE, COL["large"])):
        q = [r for r in share if r["board"] == KEY[s]]; x = [r["opened_from_pct"] + 5 for r in q]
        bars(ax, x, [{"pct": r["passed_pct"], "lo": r["passed_lo"], "hi": r["passed_hi"]} for r in q], color=c, marker="o", ms=7, label=f"{NM[s]}の盤（密度20%、1手目が印でなかった盤）", zorder=4)
        ax.set_xticks(range(0, 101, 20)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("初めて止まった時に、開けていた割合（%、10%刻み）"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    axes[0].set_ylabel("あとは手がかりだけで解けた割合（%）"); fig.suptitle("1手で済みやすいのは、90%以上開けて止まった盤", fontsize=13, y=.97)
    save(fig, f"a{NO}_by_opened_share.png", src() + "。黒い棒は95%の幅")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
