"""1467 金額の明細の合計と、書類に書かれた合計が合うかを確かめると、読み取りの誤りの何割が見つかり、打ち消し合う誤りや合計の欄の誤りはどれだけ残るのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1つの置き方ごとに40,000枚）。欄の値はすべて架空の品番と数字。
置いたもの（基本）：
  - 1枚に明細8行。1行は 品番（英字2つ＋数字4つの6文字）・数量（1〜12）・金額（数量×単価、単価は100〜4,980円の10円きざみ）
  - 1枚に 日付（6けた）と 合計（明細の金額の合計、書いた人の計算違いはなし）
  - 読み取りの仕組みは1文字ごとに読み違える。基本の割合は1%で、紙ごとの読みにくさを掛ける
    （読みにくさは平均1の右に長い形の乱数。ばらつきの強さ 0.7。0 なら全部の紙が同じ）
  - 数字の読み違えは、80%が似た形の字へ（1→7、7→1、3→8、8→3か0、0→8か6、6→5か0、5→6、4→9、9→4、2→7）、
    残りはほかの数字のどれか。英字はほかの英字のどれか
  - 確かめ：読んだ明細の金額の合計 と 読んだ合計の欄 が同じなら「合う」。合わなければ「見つかった」
確かめ：1文字の読み違えの割合（0.3・1・3%）× 紙のかたまりの強さ（0・0.7・1.4）× 似た形へ行く割合（50・80・95%）の27通り。
明細の行の数（4・8・16行）も変えた。seed 1467
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1467
SRC = "出典：架空の紙の伝票（作成者が置いた読み違えの割合・似た形の字・紙の読みにくさからの乱数、seed 1467）"
N = 40000
PARTNER = {0: [8, 6], 1: [7], 2: [7], 3: [8], 4: [9], 5: [6], 6: [5, 0], 7: [1], 8: [3, 0], 9: [4]}


def r(x, d=4):
    return round(float(x), d) + 0.0


def digits_of(v, w):
    """整数の配列 v（形 (..)）を、下の位から w けたの数字に分ける。けたの数も返す"""
    out = np.zeros(v.shape + (w,), dtype=np.int64)
    x = v.copy()
    for j in range(w):
        out[..., j] = x % 10
        x = x // 10
    ln = np.maximum(1, np.floor(np.log10(np.maximum(v, 1))).astype(int) + 1)
    return out, ln


def misread_digits(rng, dg, err, q):
    """数字の配列 dg を、err が真の所だけ読み違える"""
    out = dg.copy()
    idx = np.nonzero(err)
    cur = dg[idx]
    u = rng.random(cur.size)
    newv = np.empty_like(cur)
    for k in range(cur.size):
        c = cur[k]
        if u[k] < q:
            p = PARTNER[c]
            newv[k] = p[int(rng.integers(len(p)))]
        else:
            o = [d for d in range(10) if d != c]
            newv[k] = o[int(rng.integers(9))]
    out[idx] = newv
    return out


def simulate(rng, p=0.01, spread=0.7, q=0.8, lines=8, keep=False):
    # 書類の中身
    qty = rng.integers(1, 13, (N, lines))
    unit = rng.integers(10, 499, (N, lines)) * 10
    amt = qty * unit
    total = amt.sum(axis=1)
    # 紙ごとの読みにくさ（平均1）
    if spread > 0:
        d = rng.lognormal(-spread ** 2 / 2, spread, N)
    else:
        d = np.ones(N)
    pc = np.minimum(p * d, 0.5)
    # 金額の欄（明細）
    adg, aln = digits_of(amt, 6)
    amask = np.arange(6)[None, None, :] < aln[..., None]
    aerr = (rng.random(adg.shape) < pc[:, None, None]) & amask
    adg_r = misread_digits(rng, adg, aerr, q)
    amt_r = (adg_r * (10 ** np.arange(6))[None, None, :]).sum(axis=2)
    # 合計の欄
    tdg, tln = digits_of(total, 7)
    tmask = np.arange(7)[None, :] < tln[:, None]
    terr = (rng.random(tdg.shape) < pc[:, None]) & tmask
    tdg_r = misread_digits(rng, tdg, terr, q)
    tot_r = (tdg_r * (10 ** np.arange(7))[None, :]).sum(axis=1)
    # 照合に入らない欄：品番6文字・数量・日付6けた（間違えたかどうかだけを数える）
    qln = np.where(qty >= 10, 2, 1)
    code_err = (rng.random((N, lines, 6)) < pc[:, None, None]).any(axis=2)
    qty_err = ((rng.random((N, lines, 2)) < pc[:, None, None]) & (np.arange(2)[None, None, :] < qln[..., None])).any(axis=2)
    date_err = (rng.random((N, 6)) < pc[:, None]).any(axis=1)
    # 欄ごとの誤り（値が変わった欄）
    amt_field_wrong = amt_r != amt
    tot_field_wrong = tot_r != total
    other_wrong = code_err.sum(axis=1) + qty_err.sum(axis=1) + date_err.astype(int)
    n_amt_wrong = amt_field_wrong.sum(axis=1)
    money_wrong = (n_amt_wrong > 0) | tot_field_wrong
    any_wrong = money_wrong | (other_wrong > 0)
    flagged = amt_r.sum(axis=1) != tot_r
    out = dict(flagged=flagged, money_wrong=money_wrong, any_wrong=any_wrong, n_amt_wrong=n_amt_wrong,
               tot_wrong=tot_field_wrong, other_wrong=other_wrong, d=d)
    if keep:
        out.update(amt=amt, amt_r=amt_r, total=total, tot_r=tot_r, qty=qty, unit=unit)
    return out


def summarize(s):
    fl, mw, aw = s["flagged"], s["money_wrong"], s["any_wrong"]
    na, tw, ow = s["n_amt_wrong"], s["tot_wrong"], s["other_wrong"]
    n_any = aw.sum(); n_money = mw.sum()
    # 金額の欄に誤りのある伝票の内訳
    missed = mw & ~fl
    cancel_lines = missed & ~tw            # 明細どうしで打ち消し、合計の欄は正しい
    cancel_total = missed & tw             # 明細のずれと合計の欄のずれが同じだけ
    only_total = mw & (na == 0) & tw       # 合計の欄だけを読み違えた（明細は正しい）
    one_line_only = mw & (na == 1) & ~tw
    two_plus = mw & ((na + tw.astype(int)) >= 2)
    fields_money_wrong = na.sum() + tw.sum()
    fields_money_wrong_flagged = (na * fl).sum() + (tw & fl).sum()
    fields_other_wrong = ow.sum()
    k = na + tw.astype(int)
    by_k = []
    for lo, hi, lab in [(1, 1, "1"), (2, 2, "2"), (3, 99, "3+")]:
        sel = mw & (k >= lo) & (k <= hi)
        by_k.append(dict(money_fields_wrong=lab, slips=int(sel.sum()), missed=int((sel & ~fl).sum()),
                         missed_pct=r(100 * (sel & ~fl).sum() / max(sel.sum(), 1), 3)))
    return dict(
        slips=int(N), by_money_fields_wrong=by_k, slips_any_error=int(n_any), slips_any_error_pct=r(100 * n_any / N, 3),
        slips_money_error=int(n_money), slips_money_error_pct=r(100 * n_money / N, 3),
        slips_only_other_error=int((aw & ~mw).sum()),
        slips_only_other_error_pct_of_any=r(100 * (aw & ~mw).sum() / n_any, 3),
        found_of_money_error_pct=r(100 * (mw & fl).sum() / n_money, 3),
        missed_of_money_error_pct=r(100 * missed.sum() / n_money, 3),
        missed_cancel_lines=int(cancel_lines.sum()), missed_cancel_with_total=int(cancel_total.sum()),
        found_of_any_error_pct=r(100 * (aw & fl).sum() / n_any, 3),
        missed_of_any_error_pct=r(100 * (aw & ~fl).sum() / n_any, 3),
        only_total_wrong=int(only_total.sum()), only_total_wrong_share_of_found_pct=r(100 * only_total.sum() / fl.sum(), 3),
        one_amount_field_only=int(one_line_only.sum()), one_amount_field_only_found_pct=r(100 * (one_line_only & fl).sum() / max(one_line_only.sum(), 1), 3),
        two_or_more_money_fields=int(two_plus.sum()),
        missed_of_two_or_more_pct=r(100 * (two_plus & ~fl).sum() / max(two_plus.sum(), 1), 3),
        flagged_slips=int(fl.sum()), flagged_without_error=int((fl & ~mw).sum()),
        wrong_fields_money=int(fields_money_wrong), wrong_fields_money_found_pct=r(100 * fields_money_wrong_flagged / fields_money_wrong, 3),
        wrong_fields_other=int(fields_other_wrong), wrong_fields_all=int(fields_money_wrong + fields_other_wrong),
        wrong_fields_all_found_pct=r(100 * fields_money_wrong_flagged / (fields_money_wrong + fields_other_wrong), 3),
    )


def main():
    rng = np.random.default_rng(SEED)
    base = simulate(rng, keep=True)
    m = summarize(base)
    main_ = dict(setting=dict(slips=N, lines=8, char_error_pct=1.0, paper_spread=0.7, similar_shape_pct=80), base=m)
    # 見逃した伝票の例（打ち消しの例）
    fl, mw, tw = base["flagged"], base["money_wrong"], base["tot_wrong"]
    miss_idx = np.nonzero(mw & ~fl)[0]
    ex = []
    for i in miss_idx[:12]:
        wrong = np.nonzero(base["amt_r"][i] != base["amt"][i])[0]
        ex.append(dict(slip=int(i + 1), lines_wrong=";".join(f"{j + 1}行目 {base['amt'][i, j]}→{base['amt_r'][i, j]}" for j in wrong),
                       total_true=int(base["total"][i]), total_read=int(base["tot_r"][i]),
                       diff_lines=int(base["amt_r"][i].sum() - base["amt"][i].sum()), diff_total=int(base["tot_r"][i] - base["total"][i])))
    pd.DataFrame(ex).to_csv(RES / "missed_examples.csv", index=False)
    # data：先頭2,000枚の明細（本当の値と読んだ値）
    rows = []
    for i in range(2000):
        for j in range(8):
            rows.append((i + 1, j + 1, int(base["qty"][i, j]), int(base["unit"][i, j]), int(base["amt"][i, j]), int(base["amt_r"][i, j])))
    dl = pd.DataFrame(rows, columns=["slip", "line", "qty", "unit_price", "amount_true", "amount_read"])
    dl.to_csv(DATA / "lines_first2000.csv", index=False)
    pd.DataFrame({"slip": np.arange(1, 2001), "paper_difficulty": np.round(base["d"][:2000], 3),
                  "total_true": base["total"][:2000], "total_read": base["tot_r"][:2000],
                  "flagged": base["flagged"][:2000].astype(int), "amount_fields_wrong": base["n_amt_wrong"][:2000],
                  "other_fields_wrong": base["other_wrong"][:2000]}).to_csv(DATA / "slips_first2000.csv", index=False)
    # 紙のかたまりの強さだけを変えた（ほかは基本）
    sp = []
    rs = np.random.default_rng(SEED + 2)
    for spread in [0.0, 0.7, 1.4]:
        s = summarize(simulate(rs, spread=spread))
        sp.append(dict(paper_spread=spread, **{k: s[k] for k in ["slips_money_error_pct", "found_of_money_error_pct", "missed_of_money_error_pct",
                                                                  "missed_cancel_lines", "missed_cancel_with_total", "found_of_any_error_pct",
                                                                  "missed_of_two_or_more_pct", "only_total_wrong_share_of_found_pct"]}))
    main_["by_spread"] = sp
    pd.DataFrame(sp).to_csv(RES / "by_paper_spread.csv", index=False)
    # 行の数
    ln = []
    rl = np.random.default_rng(SEED + 3)
    for L in [4, 8, 16]:
        s = summarize(simulate(rl, lines=L))
        ln.append(dict(lines=L, **{k: s[k] for k in ["slips_any_error_pct", "slips_money_error_pct", "found_of_money_error_pct",
                                                      "missed_of_money_error_pct", "found_of_any_error_pct", "only_total_wrong_share_of_found_pct"]}))
    pd.DataFrame(ln).to_csv(RES / "by_lines.csv", index=False)
    main_["by_lines"] = ln
    # 確かめ 27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for p in [0.003, 0.01, 0.03]:
        for spread in [0.0, 0.7, 1.4]:
            for q in [0.5, 0.8, 0.95]:
                s = summarize(simulate(rg, p=p, spread=spread, q=q))
                grid.append(dict(char_error_pct=r(100 * p, 1), paper_spread=spread, similar_shape_pct=int(round(100 * q)),
                                 slips_money_error_pct=s["slips_money_error_pct"], slips_any_error_pct=s["slips_any_error_pct"],
                                 found_of_money_error_pct=s["found_of_money_error_pct"],
                                 missed_of_money_error_pct=s["missed_of_money_error_pct"],
                                 missed_cancel_lines=s["missed_cancel_lines"], missed_cancel_with_total=s["missed_cancel_with_total"],
                                 found_of_any_error_pct=s["found_of_any_error_pct"],
                                 only_total_wrong_share_of_found_pct=s["only_total_wrong_share_of_found_pct"]))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    main_["grid"] = dict(
        missed_of_money_min_pct=r(gdf.missed_of_money_error_pct.min(), 3), missed_of_money_max_pct=r(gdf.missed_of_money_error_pct.max(), 3),
        found_of_any_min_pct=r(gdf.found_of_any_error_pct.min(), 3), found_of_any_max_pct=r(gdf.found_of_any_error_pct.max(), 3),
        only_total_share_min_pct=r(gdf.only_total_wrong_share_of_found_pct.min(), 3), only_total_share_max_pct=r(gdf.only_total_wrong_share_of_found_pct.max(), 3),
        by_char_error={str(k): dict(missed_of_money_min_pct=r(g.missed_of_money_error_pct.min(), 3), missed_of_money_max_pct=r(g.missed_of_money_error_pct.max(), 3))
                       for k, g in gdf.groupby("char_error_pct")},
        by_similar={str(k): dict(missed_of_money_min_pct=r(g.missed_of_money_error_pct.min(), 3), missed_of_money_max_pct=r(g.missed_of_money_error_pct.max(), 3))
                    for k, g in gdf.groupby("similar_shape_pct")},
    )
    with open(RES / "a1467_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：誤りのある伝票の内訳（棒）
    n_any = m["slips_any_error"]
    found = int(round(m["found_of_any_error_pct"] * n_any / 100))
    cats = [("合わず見つかった", found, BLUE),
            ("明細どうしで\n打ち消し合った", m["missed_cancel_lines"], ORANGE),
            ("明細と合計の欄が\n同じだけずれた", m["missed_cancel_with_total"], GREEN),
            ("品番・数量・日付だけの誤り\n（照合に入らない）", m["slips_only_other_error"], GRAY)]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(len(cats))
    ax.bar(xs, [c[1] for c in cats], color=[c[2] for c in cats])
    for x, c in zip(xs, cats):
        ax.text(x, c[1] + n_any * 0.01, f"{c[1]:,}枚\n（{100 * c[1] / n_any:.3f}%）", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in cats], fontsize=8.5)
    ax.set_ylim(0, max(c[1] for c in cats) * 1.25)
    ax.set_ylabel("伝票の枚数")
    ax.set_title(f"読み違えのある伝票{n_any:,}枚（40,000枚中）の内訳")
    save(fig, "a1467_breakdown.png", SRC + "　基本の置き方、40,000枚。割合は読み違えのある伝票に対する%")
    # 図2：金額の欄の誤りの数ごとの、すり抜けた割合
    kdf = pd.DataFrame(m["by_money_fields_wrong"])
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(len(kdf))
    ax.bar(xs, kdf.missed_pct, color=[GRAY, ORANGE, ORANGE])
    for x, mp, ms, n in zip(xs, kdf.missed_pct, kdf.missed, kdf.slips):
        ax.text(x, mp + 0.05, f"{mp:g}%\n（{n:,}枚中{ms}枚）", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(["1つ", "2つ", "3つ以上"])
    ax.set_ylim(0, max(kdf.missed_pct.max() * 1.4, 1))
    ax.set_xlabel("1枚の中で読み違えた金額の欄（明細と合計）の数")
    ax.set_ylabel("照合で合ってしまった割合（%）")
    ax.set_title("1つだけの読み違えは必ず見つかり、すり抜けたのは2つ以上の伝票だけ")
    save(fig, "a1467_by_count.png", SRC + "　基本の置き方、40,000枚")
    # 図3：27通り
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(gdf))
    cmap = {0.3: LIGHT, 1.0: BLUE, 3.0: INK}
    ax.bar(xx, gdf.missed_of_money_error_pct, color=[cmap[v] for v in gdf.char_error_pct])
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{a:g}%/{b:g}/{c}%" for a, b, c in zip(gdf.char_error_pct, gdf.paper_spread, gdf.similar_shape_pct)], rotation=90, fontsize=7)
    ax.set_ylim(0, gdf.missed_of_money_error_pct.max() * 1.2)
    ax.set_ylabel("金額の誤りのある伝票のうち\n照合で合ってしまった割合（%）")
    ax.set_xlabel("1文字の読み違え / 紙のばらつきの強さ / 似た形へ行く割合")
    ax.set_title("27通りの置き方で、合計の照合をすり抜けた割合")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cmap[k], label=f"1文字の読み違え{k:g}%") for k in cmap], fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1467_grid.png", SRC + "　27通り、各40,000枚", y=-0.2)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(gdf.to_string())
    print(pd.DataFrame(ex).to_string())


if __name__ == "__main__":
    main()
