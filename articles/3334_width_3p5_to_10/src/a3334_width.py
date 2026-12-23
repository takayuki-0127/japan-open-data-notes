"""3334 ±20%ばらつく粒を詰めるとき、容器の幅を粒の直径の3.5倍から10倍に広げると、粒の占める割合は何ポイント上がるのか？（粒の詰まり方）

8つの幅で占める割合を数え、幅の分の1の線と照らす。粒の数・ばらつき・測る高さ・置き方を変えて、差がどれだけ動くかも数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3333）。平らな容器に円い粒を並べた値"
REMAKE = tuple(333301 + i for i in range(5))
SAFE = 1e-6                                # 食い込みがこれより小さければ重なりなしとみなす


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def grains_of(kind, n, seed=FIELD_SEED, reps=REPS, spread=SPREAD, small=0.5):
    """粒の直径と、横の場所用の乱数。kind：spread＝ばらつく、same＝そろった、mixed＝大小"""
    u, v, x = draws(seed, reps, n)
    return {"spread": lambda: spread_size(u, spread), "same": lambda: same_size(u),
            "mixed": lambda: mixed_size(v, 0.25, small)}[kind](), x


def round_overlap(X, Y, D, W):
    """回ごとの、いちばん大きい食い込み"""
    return np.array([worst_overlap(X[i:i + 1], Y[i:i + 1], D[i:i + 1], W) for i in range(len(D))])


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def draw_box(ax, X, Y, D, W, color, high, lid=None, cut=None):
    """詰めた粒の見本：容器の壁と床は INK。縦横の目盛りの長さはそろえる"""
    for a, b, d in zip(X, Y, D):
        if b - d / 2 < high:
            ax.add_patch(plt.Circle((a, b), d / 2, fc=color, ec="white", lw=0.6))
    ax.plot([0, 0, W, W], [high, 0, 0, high], color=INK, lw=1.4)
    if lid:
        ax.plot([0, W], [lid, lid], color=INK, lw=1, ls=":")
    ax.set_xlim(-0.15, W + 0.15); ax.set_ylim(-0.15, high); ax.set_aspect("equal"); ax.axis("off")


WIDE = (3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 14.0)


def packed(W, n=None, mode=LOWEST, seed=FIELD_SEED, spread=SPREAD):
    D, x = grains_of("spread", n or int(26 * W), seed, spread=spread); X, Y = pack(D, x, W, mode)
    assert worst_overlap(X, Y, D, W) < SAFE     # どの置き方・大きさでも、粒は重なっていない
    return D, X, Y


def row(name, a, b):
    """幅3.5の列 a と幅10の列 b：同じ番号の回どうしの差"""
    m = mean_band(b - a)
    return {"case": name, "w3.5": float(a.mean()), "w10": float(b.mean()), "diff": m[0], "low": m[1], "high": m[2]}


def main():
    out = {"field_check": checked()}; keep, share, rows, over = {}, {}, [], []
    for W in WIDE:
        q = keep[W] = packed(W); share[W] = s = fill_share(q[2], q[0], W); m = mean_band(s)
        over.append(worst_overlap(q[1], q[2], q[0], W)); assert over[-1] < SAFE
        rows.append({"width": W, "grains": q[0].shape[1], "fill_pct": m[0], "low": m[1], "high": m[2], "sway": float(s.std(ddof=1))})
    inv = 1 / np.array(WIDE); mid = np.array([r["fill_pct"] for r in rows]); slope, base = np.polyfit(inv, mid, 1)
    for r, v in zip(rows, slope * inv + base):
        r["line_pct"] = float(v); r["off_line"] = r["fill_pct"] - float(v)
    d = row("主", share[3.5], share[10.0])
    step = {f"{a:g}→{b:g}": mean_band(share[b] - share[a]) for a, b in ((3.5, 5.0), (5.0, 7.0), (7.0, 10.0), (8.0, 10.0), (10.0, 14.0))}
    out["main"] = {**d, "w10_not_higher_rounds": int((share[10.0] <= share[3.5]).sum()), "worst_overlap": max(over)}
    out["by_width"], out["steps"] = rows, step
    out["line"] = {"at_very_wide": float(base), "slope": float(slope), "largest_off": float(max(abs(r["off_line"]) for r in rows))}

    # 上から届く所だけの置き方（囲まれたすき間へ入れない）
    above = {W: fill_share(q[2], q[0], W) for W in (3.5, 5.0, 10.0) for q in [packed(W, mode=ABOVE)]}
    out["above"] = [{"width": W, "fill_pct": m[0], "low": m[1], "high": m[2], "main_minus_above": float((share[W] - above[W]).mean())}
                    for W in above for m in [mean_band(above[W])]]
    pair = lambda name, cut=CUT, floor=0.0, **k: row(name, *(fill_share(q[2], q[0], W, cut, floor) for W in (3.5, 10.0) for q in [packed(W, **k)]))
    ways = [{**d, "case": "いちばん低い所まで動ける（主）"}, row("上から届く所だけ", above[3.5], above[10.0]), pair("落とした所の近くで止まる", mode=ROLL),
            pair("粒の数はどちらも130個", n=130), pair("粒の数はどちらも250個", n=250), pair("ばらつき±10%", spread=0.1), pair("ばらつき±30%", spread=0.3)]
    for name, cut, floor in (("てっぺんまで測る", 1.0, 0.0), ("2割〜8割で測る", CUT, 0.2)):
        ways.append(row(name, *(fill_share(keep[W][2], keep[W][0], W, cut, floor) for W in (3.5, 10.0))))
    again = [pair(f"種{s}", seed=s) for s in REMAKE]; v = [r["diff"] for r in again]
    out["ways"], out["remake"] = ways, {"rows": again, "diff_min": min(v), "diff_max": max(v)}
    write_csv(RES / "by_width.csv", rows); write_csv(RES / "ways.csv", ways); write_csv(RES / "remake.csv", again)
    write_csv(DATA / "fill_per_round.csv", [{"round": i + 1, **{f"w{W:g}": float(share[W][i]) for W in WIDE}} for i in range(REPS)])
    with open(RES / "a3334_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：1回目の見本 ----
    show = (3.5, 5.0, 10.0); fig, axes = plt.subplots(1, 3, figsize=(9.5, 6.2), gridspec_kw={"width_ratios": [w + 0.3 for w in show]})
    for ax, W in zip(axes, show):
        D, X, Y = keep[W]; draw_box(ax, X[0], Y[0], D[0], W, BLUE, 12); ax.set_title(f"幅{W:g}", fontsize=12)
    fig.suptitle("幅のちがう容器に詰めた粒（1回目の、高さ12まで）", y=0.97)
    save(fig, "a3334_three_widths.png", SRC, y=0.06)

    # ---- 図2：幅と占める割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); g = np.linspace(3.3, 14.3, 200)
    ax.plot(g, base + slope / g, color=BLUE, lw=1.3, ls="--", label="幅の分の1で引いた線")
    ax.errorbar(WIDE, mid, [mid - [r["low"] for r in rows], [r["high"] for r in rows] - mid], fmt="o", color=BLUE, ecolor=INK, elinewidth=1, capsize=3, label="いちばん低い所まで動ける置き方（主）")
    ax.plot(list(above), [r["fill_pct"] for r in out["above"]], "s", mfc="white", mec=BLUE, ms=9, zorder=1.5, label="上から届く所だけの置き方")
    for r in rows:
        ax.annotate(two(r["fill_pct"], 1), (r["width"], r["fill_pct"]), textcoords="offset points", xytext=(6, -15), fontsize=9)
    ax.set_xlabel("容器の幅（粒の直径の平均の何倍か）"); ax.set_ylabel("占める割合（%）"); ax.set_ylim(73, 82); ax.set_xticks(WIDE); ax.set_xticklabels([f"{w:g}" for w in WIDE])
    ax.text(0.01, 0.95, "縦の軸は73%から", transform=ax.transAxes, fontsize=9); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("広げるほど上がるが、上がり方は小さくなる（数えた8つの幅）")
    save(fig, "a3334_by_width.png", SRC + "。±20%の粒・1,000回ずつ", y=-0.03)

    # ---- 図3：条件を変えたときの差 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, r in enumerate(ways):
        c, f = (PURPLE, PURPLE) if "近くで" in r["case"] else (BLUE, "white") if "上から" in r["case"] else (BLUE, BLUE)
        ax.barh(i, r["diff"], color=f, ec=c, lw=1.5, height=0.62); ax.errorbar(r["diff"], i, xerr=err((r["diff"], r["low"], r["high"])), color=INK, lw=1, capsize=3)
        ax.text(r["diff"] + 0.12, i, two(r["diff"]), va="center", fontsize=9)
    h = [plt.Rectangle((0, 0), 1, 1, fc=f, ec=c) for f, c in ((BLUE, BLUE), ("white", BLUE), (PURPLE, PURPLE))]
    ax.legend(h, ["いちばん低い所まで動ける", "上から届く所だけ", "落とした所の近くで止まる"], frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="置き方", title_fontsize=9)
    ax.set_yticks(range(len(ways))); ax.set_yticklabels([r["case"] for r in ways], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 6.2)
    ax.set_xlabel("幅3.5から10に広げたときの上がり（ポイント）"); ax.set_title("数えた条件では、どれも4〜5ポイントほど上がる")
    save(fig, "a3334_ways.png", SRC + "。±20%の粒（ばらつきを変えた2本を除く）。細い線は平均の幅", y=-0.03)


if __name__ == "__main__":
    main()
