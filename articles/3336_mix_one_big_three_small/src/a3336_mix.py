"""3336 大きい粒1に対して直径が半分の粒3をまぜると、そろった粒だけのときより、粒の占める割合は何ポイント上がるのか、下がるのか？（粒の詰まり方）

幅5で差を数え、幅・測る高さ・始め方・小さい粒の大きさ・粒の数・置き方を変えて、向きが入れかわる所を探す。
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


WIDE = (3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0)
CUTS = (("8割まで", CUT, 0.0), ("てっぺんまで", 1.0, 0.0), ("2割〜8割", CUT, 0.2))
FEWER = 300                                # 上から届く所だけの置き方を、幅ごとに数える回数（1,000回の頭の300回）


def mixed_n(base, small=0.5):
    """面積の合計を、直径1の粒 base 個とそろえた大小の粒の数"""
    return int(math.floor(base / (0.25 + 0.75 * small ** 2) + 0.5))


def packed(kind, W, base=None, small=0.5, mode=LOWEST, seed=FIELD_SEED, reps=REPS, wall=False, uneven=0.0):
    """uneven：大きさのわずかなずれ（0.001 なら、どの粒の直径も 0.999〜1.001倍）。wall：最初の1個を左の壁に付ける"""
    base = base or int(26 * W); D, x = grains_of(kind, base if kind == "same" else mixed_n(base, small), seed, small=small)
    if uneven:
        D = D * spread_size(draws(seed, REPS, D.shape[1])[0], uneven)
    D, x = D[:reps], x[:reps]
    if wall:
        x = 0 * x
        if kind == "same":
            D, x = D[:1], x[:1]
    X, Y = pack(D, x, W, mode)
    return D, X, Y


def fill(kind, W, **k):
    D, X, Y = packed(kind, W, **k)
    return fill_share(Y, D, W)


def row(name, a, b):
    """そろった粒の列 a と大小の列 b：同じ番号の回どうしの差"""
    m = mean_band(b - a)
    return {"case": name, "same": float(a.mean()), "mixed": float(b.mean()), "diff": m[0], "low": m[1], "high": m[2], "mixed_lower_pct": float(100 * (b < a).mean())}


def main():
    out = {"field_check": checked()}; keep, share, rows, over = {}, {}, [], []
    for W in WIDE:
        A, B = keep[W] = packed("same", W), packed("mixed", W); r = {"width": W, "same_grains": A[0].shape[1], "mixed_grains": B[0].shape[1]}
        over += [worst_overlap(q[1], q[2], q[0], W) for q in (A, B)]
        for name, cut, floor in CUTS:
            a, b = (fill_share(q[2], q[0], W, cut, floor) for q in (A, B)); t = row(name, a, b)
            if cut == CUT and not floor:
                share[W] = a, b; r |= {"same": t["same"], "mixed": t["mixed"], "same_sway": float(a.std(ddof=1)), "mixed_sway": float(b.std(ddof=1)), "mixed_lower_pct": t["mixed_lower_pct"]}
            key = {"8割まで": "d80", "てっぺんまで": "dtop", "2割〜8割": "d20_80"}[name]
            r |= {key: t["diff"], key + "_low": t["low"], key + "_high": t["high"]}
        rows.append(r)
    assert max(over) < SAFE
    a, b = share[5.0]; out["main"] = {**row("幅5", a, b), "same_band": mean_band(a), "mixed_band": mean_band(b), "worst_overlap": max(over)}
    out["by_width"] = rows

    # 始め方：最初の1個を左の壁に付ける
    out["wall_start"] = []
    for W in (5.0, 10.0):
        s, m = float(fill("same", W, wall=True)[0]), mean_band(fill("mixed", W, wall=True))
        out["wall_start"].append({"width": W, "same_wall": s, "mixed_wall": m[0], "mixed_random": float(share[W][1].mean()),
                                  "mixed_random_minus_same_wall": float(share[W][1].mean()) - s, "mixed_wall_minus_same_wall": m[0] - s})
    # 小さい粒の大きさ
    out["small"] = [row(f"幅{W:g}・小さい粒{t}", share[W][0], fill("mixed", W, small=s)) | {"width": W, "small": s} for t, s in (("3分の1", 1 / 3), ("0.7倍", 0.7)) for W in (5.0, 10.0)]
    out["small"] += [row(f"幅{W:g}・小さい粒{t}・直径に±0.1%のずれ", fill("same", W, uneven=1e-3), fill("mixed", W, small=s, uneven=1e-3)) | {"width": W, "small": s} for t, s in (("3分の1", 1 / 3), ("0.7倍", 0.7)) for W in (5.0, 10.0)]
    # 粒の数
    out["amount"] = []
    for n in (60, 250):
        A, B = packed("same", 5.0, base=n), packed("mixed", 5.0, base=n)
        out["amount"] += [row(f"そろった粒{n}個・{t}", *(fill_share(q[2], q[0], 5.0, c, f) for q in (A, B))) for t, c, f in CUTS[:2]]
    # 上から届く所だけの置き方
    # ちょうど触れ合う所の丸めで、置き方の計算が粒を重ねてしまう回が少しある。その回は、そろった粒・大小の両方から外す
    ab = []
    for W, reps in ((5.0, REPS), (7.0, FEWER), (8.0, FEWER), (10.0, FEWER)):
        q = [packed(k, W, mode=ABOVE, reps=reps) for k in ("same", "mixed")]; bad = [round_overlap(X, Y, D, W) >= SAFE for D, X, Y in q]; good = ~(bad[0] | bad[1])
        t = row(f"幅{W:g}", *(fill_share(Y, D, W)[good] for D, X, Y in q)); m = row("", *(z[:reps][good] for z in share[W]))
        ab.append({**t, "width": W, "rounds": reps, "rounds_used": int(good.sum()), "dropped_same": int(bad[0].sum()), "dropped_mixed": int(bad[1].sum()), "main_diff_same_rounds": m["diff"]})
    out["above"] = ab
    # 大きさがわずかにずれているとき（そろった粒・大小の両方に同じ割合のずれを入れる）
    un = [row(f"±{100 * e:g}%・幅{W:g}", fill("same", W, uneven=e), fill("mixed", W, uneven=e)) | {"width": W, "uneven_pct": 100 * e} for e, w in ((1e-3, WIDE), (1e-2, (5.0, 7.0, 8.0, 10.0))) for W in w]
    un += [row(f"±0.0001%・幅{W:g}", fill("same", W, uneven=1e-6), fill("mixed", W, uneven=1e-6)) | {"width": W, "uneven_pct": 1e-4} for W in (5.0, 8.0, 10.0)]
    out["uneven"] = un; write_csv(RES / "uneven.csv", un)
    again = [row(f"種{s}・幅{W:g}", fill("same", W, seed=s), fill("mixed", W, seed=s)) | {"width": W} for W in (5.0, 8.0, 10.0) for s in REMAKE]
    out["remake"] = {"rows": again, "range": {f"{W:g}": [min(v), max(v)] for W in (5.0, 8.0, 10.0) for v in [[r["diff"] for r in again if r["width"] == W]]}}
    write_csv(RES / "by_width.csv", rows); write_csv(RES / "remake.csv", again); write_csv(RES / "above.csv", ab); write_csv(RES / "small.csv", out["small"])
    write_csv(DATA / "fill_per_round.csv", [{"round": i + 1, **{f"{k}_w{W:g}": float(share[W][j][i]) for W in (5.0, 8.0, 10.0) for j, k in enumerate(("same", "mixed"))}} for i in range(REPS)])
    with open(RES / "a3336_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：見本 ----
    fig, axes = plt.subplots(1, 4, figsize=(11, 5.0), gridspec_kw={"width_ratios": [5.3, 5.3, 10.3, 10.3]})
    for ax, (W, j, t, c) in zip(axes, ((5.0, 0, "そろった粒", ORANGE), (5.0, 1, "大小の粒", GREEN), (10.0, 0, "そろった粒", ORANGE), (10.0, 1, "大小の粒", GREEN))):
        D, X, Y = keep[W][j]; draw_box(ax, X[0], Y[0], D[0], W, c, 12); ax.set_title(f"幅{W:g}・{t}\n{two(share[W][j][0])}%", fontsize=11)
    fig.suptitle("詰めた粒の見本（1回目の、高さ12まで）", y=1.0)
    save(fig, "a3336_four_boxes.png", SRC + "。数字は、1回目の占める割合", y=0.06)

    # ---- 図2：幅ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, c, mk, t in (("same", ORANGE, "o", "そろった粒"), ("mixed", GREEN, "s", "大小の粒（大1に対し、半分の粒3）")):
        ax.plot(WIDE, [r[k] for r in rows], color=c, marker=mk, label=t)
        ax.plot(WIDE, [r[k] for r in un if r["uneven_pct"] == 0.1], color=c, ls="--", lw=1.2, label=f"{t.split('（')[0]}・直径に±0.1%のずれ")
        ax.plot([r["width"] for r in ab], [r[k] for r in ab], ls="none", marker=mk, ms=11, mfc="none", mec=c, label=f"{t.split('（')[0]}・上から届く所だけ")
    ax.set_xlabel("容器の幅（大きい粒の直径の何倍か）"); ax.set_ylabel("占める割合（%）"); ax.set_ylim(73, 85); ax.set_xticks(WIDE); ax.set_xticklabels([f"{w:g}" for w in WIDE])
    ax.text(0.01, 0.95, "縦の軸は73%から", transform=ax.transAxes, fontsize=9); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("ちょうど同じ大きさの粒では、幅7と8の間で上下が入れかわる")
    save(fig, "a3336_by_width.png", SRC + "。最初の1個はでたらめな場所。白抜きは幅5が1,000回、\nほかは300回。緑の破線は、緑の実線とほとんど重なっている", y=-0.03)

    # ---- 図3：差（測り方ごと） ----
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for ax, (name, _, _), key in zip(axes, CUTS, ("d80", "dtop", "d20_80")):
        for i, r in enumerate(rows):
            ax.bar(i, r[key], color="white", ec=INK, width=0.6); ax.errorbar(i, r[key], err((r[key], r[key + "_low"], r[key + "_high"])), color=INK, lw=1, capsize=3)
            z = r[key]; ax.text(i, z + (0.3 if z > 0 else -0.3), ("+" if z > 0 else "−") + two(abs(z)), ha="center", va="bottom" if z > 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=1.2, ls=":"); ax.set_ylim(-3.8, 6); ax.set_ylabel("差（ポイント）"); ax.set_title(f"測る高さ：{name}" if "割" not in name[-2:] else f"測る高さ：てっぺんの{name}", fontsize=11, loc="left")
    axes[2].set_xticks(range(len(WIDE))); axes[2].set_xticklabels([f"幅{w:g}" for w in WIDE])
    fig.suptitle("大小の割合−そろった粒の割合（上は大小の方が高い）", y=0.98); fig.subplots_adjust(hspace=0.32)
    save(fig, "a3336_diff.png", SRC + "。白抜きの棒は2つの差、細い線は平均の幅。\n同じ種類の粒の直径がぴったりそろったときの値（±0.1%のずれがあると、幅8と10でも上になる）", y=0.04)


if __name__ == "__main__":
    main()
