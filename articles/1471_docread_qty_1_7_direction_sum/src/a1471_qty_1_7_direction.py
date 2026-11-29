"""1471 数量の欄で「1」と「7」の読み違えが片方の向きに寄ると、数量の合計はどちらにどれだけずれるのか？（架空のデータ）

作成者が置いた架空の紙の伝票。1枚に明細10行、各行の「数量」の欄は 1〜99 の整数（10未満は1文字、10以上は2文字。前に0は付けない）。
・数量の分布（基本「小さい数が多い」）：q＝1〜99 に q^-1.3 に比例する重み。確かめで「一様 1〜99」「1桁だけ（1〜9 で一様）」
・読み取りの仕組みは、数量の欄の1文字を、どの数字でも同じ e＝1% で読み違える（1文字の正しさはどの置き方でも99%）
・読み違えた先は、似た形の数字（作成者が決めた表）の中から選ぶ：
    0→8,6,9  1→7,4  2→7,3  3→8,5  4→9,1  5→6,3  6→5,8,0  7→1,2  8→0,3,6  9→4,0（基本は等しい確からしさ）
  向きの寄り w：「1」の読み違えのうち w を「7」へ、1−w を「4」へ。「7」の読み違えのうち 1−w を「1」へ、w を「2」へ。
  w＝0.5 が等しい確からしさ（基本の表のまま）。w＝0.9 は「1→7 寄り」、w＝0.1 は「7→1 寄り」
・くらべ：どの数字へも等しい確からしさで読み違える「でたらめな数字へ」
・伝票 20,000 枚（明細 200,000 行）を 1回とし、20回くり返す。合計のずれ＝（読んだ数量の合計−本当の合計）÷本当の合計
・式：数量の分布から、位ごとの数字の出やすさ×e×（読み違えた先の数字−元の数字）の平均×位の重み（1 か 10）を足した見込み
確かめ：数量の分布3通り × w（0・0.1・0.3・0.5・0.7・0.9・1）7通り＝21通り、各20回。e を 0.5%・2% にした確かめ（式どおり e に比例）。
seed 1471
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1471
SRC = "架空の伝票の数量の欄（作成者が置いた数量の分布と読み違えの表からの乱数、seed 1471）"
LOOK = {0: [8, 6, 9], 1: [7, 4], 2: [7, 3], 3: [8, 5], 4: [9, 1], 5: [6, 3], 6: [5, 8, 0], 7: [1, 2], 8: [0, 3, 6], 9: [4, 0]}
E_BASE = 0.01
SLIPS, LINES, REPS = 20000, 10, 20
QV = np.arange(1, 100)
DISTS = {"小さい数が多い": QV ** -1.3, "一様1〜99": np.ones(99), "1桁だけ": (QV <= 9).astype(float)}
WS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
MAIN = [("7→1 寄り（w=0.1）", 0.1), ("等しい（w=0.5）", 0.5), ("1→7 寄り（w=0.9）", 0.9), ("でたらめな数字へ", None)]


def r(x, d=3):
    return round(float(x), d) + 0.0


def conf_matrix(w):
    """M[d, d'] = 読み違えたときに d' になる確からしさ（w=None はでたらめな数字へ）"""
    M = np.zeros((10, 10))
    for d in range(10):
        if w is None:
            M[d] = 1 / 9; M[d, d] = 0
        else:
            for t in LOOK[d]:
                M[d, t] = 1 / len(LOOK[d])
    if w is not None:
        M[1] = 0; M[1, 7] = w; M[1, 4] = 1 - w
        M[7] = 0; M[7, 1] = 1 - w; M[7, 2] = w
    return M


def digits_of(q):
    """位ごと（1の位・10の位）の数字。10の位がない数は −1"""
    return q % 10, np.where(q >= 10, q // 10, -1)


def formula(dist_w, M, e):
    p = dist_w / dist_w.sum()
    u, t = digits_of(QV)
    shift = M @ np.arange(10) - np.arange(10)  # 読み違えたときの平均の動き
    mean_q = (p * QV).sum()
    up = (p * shift[u]).sum() * e
    tp = (p * np.where(t >= 0, shift[np.maximum(t, 0)], 0) * 10).sum() * e
    return (up + tp) / mean_q, {"ones_place": up / mean_q, "tens_place": tp / mean_q}


def misread(rng, dig, M, e):
    """dig（−1 は無い位）を、e で読み違える"""
    has = dig >= 0
    err = has & (rng.random(dig.shape) < e)
    out = dig.copy().ravel()
    idx = np.flatnonzero(err)
    cum = np.cumsum(M, axis=1)
    cum[:, -1] = 1.0
    rr = rng.random(len(idx))
    out[idx] = (rr[:, None] > cum[out[idx]]).sum(axis=1)
    return out.reshape(dig.shape), err


def run_once(rng, dist_w, M, e, keep=False):
    p = dist_w / dist_w.sum()
    q = rng.choice(QV, size=(SLIPS, LINES), p=p)
    u, t = digits_of(q)
    u2, eu = misread(rng, u, M, e)
    t2, et = misread(rng, t, M, e)
    qr = u2 + 10 * np.where(t2 >= 0, t2, 0)
    nchar = (u >= 0).sum() + (t >= 0).sum()
    nerr = eu.sum() + et.sum()
    out = {"bias": (qr.sum() - q.sum()) / q.sum(), "char_acc": 1 - nerr / nchar, "field_acc": float((qr == q).mean()),
           "line_err_share": float((qr != q).mean())}
    if keep:
        out["q"], out["qr"], out["u"], out["u2"], out["t"], out["t2"] = q, qr, u, u2, t, t2
    return out


def main():
    rng = np.random.default_rng(SEED)
    dist_base = DISTS["小さい数が多い"]
    # 数字の出やすさ（基本の分布）
    p = dist_base / dist_base.sum()
    u, t = digits_of(QV)
    freq = np.zeros(10)
    for d in range(10):
        freq[d] = (p * (u == d)).sum() + (p * (t == d)).sum()
    freq = freq / freq.sum()
    mean_q = float((p * QV).sum())
    pd.DataFrame({"digit": range(10), "share_of_chars_pct": np.round(freq * 100, 2)}).to_csv(RES / "digit_share.csv", index=False)

    # 主な4つの置き方
    rows, keepers = [], {}
    for name, w in MAIN:
        M = conf_matrix(w)
        reps = [run_once(rng, dist_base, M, E_BASE, keep=(i == 0)) for i in range(REPS)]
        f, parts = formula(dist_base, M, E_BASE)
        b = np.array([x["bias"] for x in reps]) * 100
        keepers[name] = reps[0]
        # 100枚ずつの束のずれ（1回目）
        q0, qr0 = reps[0]["q"], reps[0]["qr"]
        bb = (qr0.reshape(-1, 100, LINES).sum(axis=(1, 2)) - q0.reshape(-1, 100, LINES).sum(axis=(1, 2))) / q0.reshape(-1, 100, LINES).sum(axis=(1, 2)) * 100
        # 1→7 と 7→1 の取り違えの件数と、合計のずれへの寄与（1回目、1の位と10の位）
        R = reps[0]
        n17 = int(((R["u"] == 1) & (R["u2"] == 7)).sum() + ((R["t"] == 1) & (R["t2"] == 7)).sum())
        n71 = int(((R["u"] == 7) & (R["u2"] == 1)).sum() + ((R["t"] == 7) & (R["t2"] == 1)).sum())
        d_all = (R["qr"] - R["q"]).sum()
        d17 = 6 * (((R["u"] == 1) & (R["u2"] == 7)).sum() + 10 * ((R["t"] == 1) & (R["t2"] == 7)).sum()) \
            - 6 * (((R["u"] == 7) & (R["u2"] == 1)).sum() + 10 * ((R["t"] == 7) & (R["t2"] == 1)).sum())
        rows.append({"setting": name, "w": "" if w is None else w,
                     "char_accuracy_pct": r(np.mean([x["char_acc"] for x in reps]) * 100, 3),
                     "field_accuracy_pct": r(np.mean([x["field_acc"] for x in reps]) * 100, 3),
                     "sum_shift_pct": r(b.mean(), 3), "sum_shift_pct_min_of_20": r(b.min(), 3), "sum_shift_pct_max_of_20": r(b.max(), 3),
                     "formula_pct": r(f * 100, 3), "formula_ones_place_pct": r(parts["ones_place"] * 100, 3),
                     "formula_tens_place_pct": r(parts["tens_place"] * 100, 3),
                     "batch100_shift_pct_p10": r(np.percentile(bb, 10), 3), "batch100_shift_pct_p90": r(np.percentile(bb, 90), 3),
                     "batch100_share_above_0": r((bb > 0).mean() * 100, 1),
                     "count_1_to_7_rep1": n17, "count_7_to_1_rep1": n71,
                     "share_of_shift_from_1_7_pair_rep1_pct": r(d17 / d_all * 100, 1) if d_all != 0 else ""})
    main_df = pd.DataFrame(rows)
    main_df.to_csv(RES / "main_settings.csv", index=False)

    # e を変えた確かめ（基本の分布、w=0.9）
    erows = []
    for e in [0.005, 0.01, 0.02]:
        M = conf_matrix(0.9)
        b = np.array([run_once(rng, dist_base, M, e)["bias"] for _ in range(REPS)]) * 100
        erows.append({"char_error_pct": e * 100, "sum_shift_pct": r(b.mean(), 3), "formula_pct": r(formula(dist_base, M, e)[0] * 100, 3)})
    pd.DataFrame(erows).to_csv(RES / "error_rate_check.csv", index=False)

    # 確かめ：分布3通り × w 7通り
    grows = []
    for dn, dw in DISTS.items():
        for w in WS:
            M = conf_matrix(w)
            reps = [run_once(rng, dw, M, E_BASE) for _ in range(REPS)]
            b = np.array([x["bias"] for x in reps]) * 100
            pp = dw / dw.sum()
            grows.append({"quantity_dist": dn, "w": w, "mean_quantity": r((pp * QV).sum(), 2),
                          "char_accuracy_pct": r(np.mean([x["char_acc"] for x in reps]) * 100, 3),
                          "sum_shift_pct": r(b.mean(), 3), "formula_pct": r(formula(dw, M, E_BASE)[0] * 100, 3)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    # データ：基本の分布・1→7 寄りの1回目の最初の 2,000 枚（明細ごと）
    R = keepers["1→7 寄り（w=0.9）"]
    n = 2000
    pd.DataFrame({"slip_id": np.repeat(np.arange(1, n + 1), LINES), "line": np.tile(np.arange(1, LINES + 1), n),
                  "true_qty": R["q"][:n].ravel(), "read_qty": R["qr"][:n].ravel()}).to_csv(DATA / "slips_1to7_first2000.csv", index=False)

    res = {"setup": {"slips": SLIPS, "lines_per_slip": LINES, "reps": REPS, "char_error": E_BASE,
                     "mean_quantity_base": r(mean_q, 3), "share_digit_1": r(freq[1] * 100, 2), "share_digit_7": r(freq[7] * 100, 2),
                     "share_one_char_qty": r((p * (QV < 10)).sum() * 100, 2), "share_qty_1": r(p[0] * 100, 2)},
           "main": rows, "main_max_abs_gap_to_formula_pct": r(max(abs(x["sum_shift_pct"] - x["formula_pct"]) for x in rows), 3),
           "error_rate_check": erows,
           "grid_range": {dn: {"sum_shift_pct_min": r(g["sum_shift_pct"].min(), 3), "sum_shift_pct_max": r(g["sum_shift_pct"].max(), 3),
                               "max_abs_gap_to_formula_pct": r((g["sum_shift_pct"] - g["formula_pct"]).abs().max(), 3)}
                          for dn, g in grid.groupby("quantity_dist", sort=False)},
           "grid_char_accuracy_pct_range": [r(grid["char_accuracy_pct"].min(), 3), r(grid["char_accuracy_pct"].max(), 3)]}
    with open(RES / "a1471_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：置き方ごとの合計のずれ
    fig, ax = plt.subplots(figsize=(7.2, 4))
    names = [x["setting"] for x in rows]; vals = [x["sum_shift_pct"] for x in rows]
    cols = [BLUE, GRAY, ORANGE, GREEN]
    ax.bar(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.02 if v >= 0 else -0.02), f"{v:+.3f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("数量の合計のずれ（%）")
    lo, hi = min(vals + [0]), max(vals + [0])
    ax.set_ylim(lo - 0.12, hi + 0.12)
    ax.set_title("1文字の正しさはどれも99%。小さい数が多い数量では、どの向きでも合計は上にずれた", fontsize=10.5)
    save(fig, "a1471_shift.png", "出典：" + SRC + "。伝票20,000枚×20回の平均")

    # 図2：数字ごとの出やすさ
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(range(10), freq * 100, color=[ORANGE if d in (1, 7) else LIGHT for d in range(10)])
    for d in range(10):
        ax.text(d, freq[d] * 100 + 0.4, f"{freq[d]*100:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(range(10)); ax.set_xlabel("数量の欄に出てくる数字"); ax.set_ylabel("文字のうちの割合（%）")
    ax.set_ylim(0, freq.max() * 100 + 4)
    ax.set_title("小さい数が多い数量では「1」が多い（基本の分布）", fontsize=12)
    save(fig, "a1471_digits.png", "出典：" + SRC + "。数量の分布の式から計算", y=-0.05)

    # 図3：w と合計のずれ（分布ごと）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (dn, g), c in zip(grid.groupby("quantity_dist", sort=False), [ORANGE, BLUE, GREEN]):
        ax.plot(g["w"], g["sum_shift_pct"], "o", color=c, label=dn + "（20回の平均）")
        ax.plot(g["w"], g["formula_pct"], "-", color=c, lw=1, alpha=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("向きの寄り w（「1」の読み違えが「7」へ行く割合。「7」→「1」は 1−w）")
    ax.set_ylabel("数量の合計のずれ（%）")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("線は式の見込み、点は20回の平均", fontsize=12)
    save(fig, "a1471_grid.png", "出典：" + SRC + "。数量の分布3通り×w 7通り")


if __name__ == "__main__":
    main()
