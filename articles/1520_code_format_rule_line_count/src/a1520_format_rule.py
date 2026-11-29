"""1520 書き方の整え方の決まり（1行の長さ・字下げ）を変えると、行数と、その月の変更の量はどれだけ動くのか？（架空のデータ）

作成者が置いた架空のアプリのソース（部分A〜H）。コードを「文」（1つの命令のまとまり）の並びとして置く。
・部分ごとの文の数・入れ子の深さの平均・文の長さ（字数、字下げを除く）の中央値を置く（PARTS）
  深さは平均どおりのでたらめな整数（数え上げの分布）、長さは対数の標準偏差0.6（5〜400字で切る）
・整え方の決まり：1行の長さの上限 L 字と、1段の字下げ w 字
  1行目に入る字数 = max(L − 深さ×w, 30)、続きの行は 2段ぶん深く字下げして max(1行目の字数 − 2w, 20) 字
  文の行数 = 長さが1行目に収まれば1行、収まらなければ 1 ＋ 残りを続きの行の字数で割って切り上げ
・前の決まりは L=80・w=4。7月の初めに L=120・w=2 へ変える（基本）
・毎月の変更：文の3%を書きかえ（長さを中央値1倍・対数の標準偏差0.25で変える）、文の数の1%を新しく足し、0.5%を消す
  変更の量は「足した行＋消した行」。書きかえた文は、前の行をすべて消し、新しい行をすべて足したと数える（作りどおりの単純化）
・整え直しの変更（7月の初めに1回）は、文ごとに、前と後の行が1字でも違えば、前の行を消し後の行を足したと数える
  数え方 ① 行をそのまま比べる、② 行の頭と中の空白の違いを無視して比べる、③ 中身の変わった文の数で数える（整え直しは0）
・決まりを変えない1年も、同じ乱数の変更で動かして比べる
・確かめ：文の長さ（0.75・1・1.4倍）× 深さ（0.5・1・1.5倍）× 変え方（字下げだけ4→2、長さだけ80→120、両方）の27通り
seed 1520
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1520
SRC = "架空のアプリのソース（部分A〜H、作成者が置いた文の長さ・深さと整え方の決まりからの乱数、seed 1520）"
PARTS = {  # 文の数, 深さの平均, 長さの中央値（字）
    "A": (6000, 1.2, 30), "B": (9000, 2.5, 34), "C": (4000, 3.5, 40), "D": (7000, 1.5, 48),
    "E": (3000, 2.0, 26), "F": (8000, 3.0, 36), "G": (5000, 1.0, 55), "H": (2500, 4.0, 32)}
OLD = (80, 4)
NEW = (120, 2)
RULES = [(80, 4), (80, 2), (100, 4), (100, 2), (120, 4), (120, 2)]
CHANGES = {"indent_only": (80, 2), "length_only": (120, 4), "both": (120, 2)}
MOD, ADD, DEL = 0.03, 0.01, 0.005
SWITCH_MONTH = 7


def r(x, d=2):
    return round(float(x), d) + 0.0


def make_code(rng, len_scale=1.0, depth_scale=1.0):
    rows = []
    for p, (n, dm, lm) in PARTS.items():
        d = rng.poisson(dm * depth_scale, n)
        ln = np.clip(np.round(np.exp(np.log(lm * len_scale) + 0.6 * rng.standard_normal(n))), 5, 400).astype(int)
        rows.append(pd.DataFrame({"part": p, "depth": d, "length": ln}))
    return pd.concat(rows, ignore_index=True)


def widths(depth, rule):
    L, w = rule
    first = np.maximum(L - depth * w, 30)
    cont = np.maximum(first - 2 * w, 20)
    return first, cont


def nlines(depth, length, rule):
    first, cont = widths(depth, rule)
    extra = np.maximum(length - first, 0)
    return 1 + np.ceil(extra / cont).astype(int)


def reformat_volume(depth, length, old, new):
    """整え直しで変わる行。返り値：(①行をそのまま比べる, ②空白の違いを無視して比べる)"""
    n0 = nlines(depth, length, old); n1 = nlines(depth, length, new)
    f0, c0 = widths(depth, old); f1, c1 = widths(depth, new)
    single = (n0 == 1) & (n1 == 1)
    same_breaks = single | ((f0 == f1) & ((n0 == 1) | (c0 == c1)) & (n0 == n1))
    same_indent = (old[1] == new[1]) | ((depth == 0) & single)
    changed_plain = ~(same_breaks & same_indent)
    changed_ws = ~same_breaks
    return int((n0 + n1)[changed_plain].sum()), int((n0 + n1)[changed_ws].sum()), int(changed_plain.sum()), int(changed_ws.sum())


def year(code0, rng_seed, switch_to, len_scale=1.0):
    """12か月の変更を動かす。switch_to=None なら決まりを変えない。同じ乱数の変更を使う"""
    rng = np.random.default_rng(rng_seed)
    depth = code0["depth"].to_numpy().copy(); length = code0["length"].to_numpy().copy()
    part = code0["part"].to_numpy().copy()
    rule = OLD
    rows = []
    for m in range(1, 13):
        ref_plain = ref_ws = ref_stmts = 0
        if switch_to is not None and m == SWITCH_MONTH:
            ref_plain, ref_ws, ref_stmts, _ = reformat_volume(depth, length, OLD, switch_to)
            rule = switch_to
        n = len(length)
        # 書きかえ
        imod = rng.choice(n, size=int(round(MOD * n)), replace=False)
        newlen = np.clip(np.round(length[imod] * np.exp(0.25 * rng.standard_normal(len(imod)))), 5, 400).astype(int)
        v_mod = int((nlines(depth[imod], length[imod], rule) + nlines(depth[imod], newlen, rule)).sum())
        length[imod] = newlen
        # 消す
        idel = rng.choice(n, size=int(round(DEL * n)), replace=False)
        v_del = int(nlines(depth[idel], length[idel], rule).sum())
        keep = np.ones(n, bool); keep[idel] = False
        depth, length, part = depth[keep], length[keep], part[keep]
        # 足す（部分は今の文の数の割合で選ぶ）
        k = int(round(ADD * n))
        pk = rng.choice(len(part), size=k)
        ap = part[pk]
        dm = np.array([PARTS[p][1] for p in ap]); lm = np.array([PARTS[p][2] for p in ap]) * len_scale
        ad = rng.poisson(dm); al = np.clip(np.round(np.exp(np.log(lm) + 0.6 * rng.standard_normal(k))), 5, 400).astype(int)
        v_add = int(nlines(ad, al, rule).sum())
        depth = np.concatenate([depth, ad]); length = np.concatenate([length, al]); part = np.concatenate([part, ap])
        edit = v_mod + v_add + v_del
        rows.append({"month": m, "edit_lines": edit, "reformat_lines_plain": ref_plain, "reformat_lines_ignore_space": ref_ws,
                     "count1_plain": edit + ref_plain, "count2_ignore_space": edit + ref_ws,
                     "count3_statements": len(imod) + k + len(idel),
                     "code_lines_end": int(nlines(depth, length, rule).sum()), "statements_end": int(len(length))})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    code = make_code(rng)
    code.to_csv(DATA / "statements_start.csv", index_label="statement_id")

    # 部分ごとの行数（6つの決まり）
    rows = []
    for p in PARTS:
        s = code[code["part"] == p]
        row = {"part": p, "statements": len(s)}
        for rl in RULES:
            row[f"lines_L{rl[0]}_w{rl[1]}"] = int(nlines(s["depth"].to_numpy(), s["length"].to_numpy(), rl).sum())
        rows.append(row)
    tot = {"part": "全体", "statements": len(code)}
    for rl in RULES:
        tot[f"lines_L{rl[0]}_w{rl[1]}"] = int(sum(rw[f"lines_L{rl[0]}_w{rl[1]}"] for rw in rows))
    parts = pd.DataFrame(rows + [tot])
    for rl in RULES:
        parts[f"ratio_L{rl[0]}_w{rl[1]}"] = (parts[f"lines_L{rl[0]}_w{rl[1]}"] / parts["lines_L80_w4"]).round(3)
    parts.to_csv(RES / "lines_by_part.csv", index=False)
    pp = parts[parts["part"] != "全体"]
    new_ratio = pp["ratio_L120_w2"]
    old_rank = pp["lines_L80_w4"].rank(ascending=False, method="first").astype(int).to_numpy()
    new_rank = pp["lines_L120_w2"].rank(ascending=False, method="first").astype(int).to_numpy()
    lo, hi = pp["lines_L80_w4"].to_numpy(), pp["lines_L120_w2"].to_numpy()
    swaps = sum(1 for i in range(8) for j in range(i + 1, 8) if (lo[i] - lo[j]) * (hi[i] - hi[j]) < 0)

    # 1年：決まりを変える／変えない（同じ乱数の変更）
    yb = year(code, SEED + 1, NEW)
    yk = year(code, SEED + 1, None)
    mon = yb.copy()
    mon["edit_lines_keep_rule"] = yk["edit_lines"]
    mon["code_lines_end_keep_rule"] = yk["code_lines_end"]
    mon.to_csv(RES / "monthly.csv", index=False)
    pre = yb.loc[yb["month"] < SWITCH_MONTH, "edit_lines"].mean()
    jul = yb.loc[yb["month"] == SWITCH_MONTH].iloc[0]
    post_ratio = yb.loc[yb["month"] >= SWITCH_MONTH, "edit_lines"].sum() / yk.loc[yk["month"] >= SWITCH_MONTH, "edit_lines"].sum()
    same_stmt = bool((yb["count3_statements"] == yk["count3_statements"]).all())
    ref = reformat_volume(code["depth"].to_numpy(), code["length"].to_numpy(), OLD, NEW)
    tl0 = int(tot["lines_L80_w4"]); tl1 = int(tot["lines_L120_w2"])
    base = {
        "statements": int(len(code)), "lines_old_rule": tl0, "lines_new_rule": tl1, "ratio_new_over_old": r(tl1 / tl0, 3),
        "ratio_over_old_other5_rules": [r(min(tot[f"lines_L{a}_w{b}"] for a, b in RULES[1:]) / tl0, 3),
                                        r(max(tot[f"lines_L{a}_w{b}"] for a, b in RULES[1:]) / tl0, 3)],
        "part_ratio_new_over_old": [r(new_ratio.min(), 3), r(new_ratio.max(), 3)],
        "part_ratio_min_part": pp.loc[new_ratio.idxmin(), "part"], "part_ratio_max_part": pp.loc[new_ratio.idxmax(), "part"],
        "part_pairs_swapped_order": int(swaps), "part_pairs_total": 28,
        "old_rank": dict(zip(pp["part"], old_rank.tolist())), "new_rank": dict(zip(pp["part"], new_rank.tolist())),
        "reformat_at_start_plain_lines": ref[0], "reformat_at_start_ignore_space_lines": ref[1],
        "reformat_statements_changed_plain_pct": r(100 * ref[2] / len(code), 2),
        "reformat_statements_changed_ignore_space_pct": r(100 * ref[3] / len(code), 2),
        "edit_lines_mean_jan_jun": r(pre, 1),
        "july_reformat_plain": int(jul["reformat_lines_plain"]), "july_reformat_ignore_space": int(jul["reformat_lines_ignore_space"]),
        "july_count1_over_mean_jan_jun": r(jul["count1_plain"] / pre, 2),
        "july_count2_over_mean_jan_jun": r(jul["count2_ignore_space"] / pre, 2),
        "july_reformat_plain_over_code_lines_before": r(jul["reformat_lines_plain"] / yb.loc[yb["month"] == 6, "code_lines_end"].iloc[0], 3),
        "edit_lines_jul_dec_ratio_switch_over_keep": r(post_ratio, 3),
        "statements_count_same_both_years": same_stmt,
    }
    # 変え方ごと（基本のコード、7月の初めのコードではなく最初のコードで）
    by_change = []
    for name, rl in CHANGES.items():
        rp = reformat_volume(code["depth"].to_numpy(), code["length"].to_numpy(), OLD, rl)
        ln = int(nlines(code["depth"].to_numpy(), code["length"].to_numpy(), rl).sum())
        by_change.append({"change": name, "L": rl[0], "w": rl[1], "lines_after": ln, "ratio_lines": r(ln / tl0, 3),
                          "reformat_plain": rp[0], "reformat_ignore_space": rp[1],
                          "reformat_plain_over_lines_before": r(rp[0] / tl0, 3), "reformat_ignore_space_over_lines_before": r(rp[1] / tl0, 3)})
    by_change = pd.DataFrame(by_change)
    by_change.to_csv(RES / "by_change.csv", index=False)

    # 確かめ：27通り
    grid = []
    i = 0
    for ls in [0.75, 1.0, 1.4]:
        for ds in [0.5, 1.0, 1.5]:
            for name, rl in CHANGES.items():
                i += 1
                g_rng = np.random.default_rng(SEED + 100 + i)
                c2 = make_code(g_rng, ls, ds)
                y1 = year(c2, SEED + 200 + i, rl, ls); y0 = year(c2, SEED + 200 + i, None, ls)
                pre2 = y1.loc[y1["month"] < SWITCH_MONTH, "edit_lines"].mean()
                j2 = y1.loc[y1["month"] == SWITCH_MONTH].iloc[0]
                l0 = int(nlines(c2["depth"].to_numpy(), c2["length"].to_numpy(), OLD).sum())
                l1 = int(nlines(c2["depth"].to_numpy(), c2["length"].to_numpy(), rl).sum())
                grid.append({"len_scale": ls, "depth_scale": ds, "change": name, "ratio_lines": r(l1 / l0, 3),
                             "july_count1_over_mean_jan_jun": r(j2["count1_plain"] / pre2, 2),
                             "july_count2_over_mean_jan_jun": r(j2["count2_ignore_space"] / pre2, 2),
                             "edit_lines_jul_dec_ratio_switch_over_keep": r(
                                 y1.loc[y1["month"] >= SWITCH_MONTH, "edit_lines"].sum() / y0.loc[y0["month"] >= SWITCH_MONTH, "edit_lines"].sum(), 3)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gs = {}
    for name in CHANGES:
        s = grid[grid["change"] == name]
        gs[name] = {c: [r(s[c].min(), 3), r(s[c].max(), 3)] for c in
                    ["ratio_lines", "july_count1_over_mean_jan_jun", "july_count2_over_mean_jan_jun", "edit_lines_jul_dec_ratio_switch_over_keep"]}
    res = {"base": base, "by_change": by_change.to_dict(orient="records"), "grid_summary": gs}
    with open(RES / "a1520_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：部分ごとの行数（前の決まり・後の決まり）
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = np.arange(8); w = 0.38
    ax.bar(x - w / 2, pp["lines_L80_w4"] / 1000, w, color=GRAY, label="前の決まり（1行80字・字下げ4字）")
    ax.bar(x + w / 2, pp["lines_L120_w2"] / 1000, w, color=BLUE, label="後の決まり（1行120字・字下げ2字）")
    for xi, v, rt in zip(x, pp["lines_L120_w2"] / 1000, new_ratio):
        ax.text(xi + w / 2, v + 0.15, f"{rt:.3f}倍", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"部分{p}" for p in PARTS])
    ax.set_ylabel("行数（千行）"); ax.set_ylim(0, pp["lines_L80_w4"].max() / 1000 * 1.18)
    ax.set_title("同じ中身でも、決まりを変えると行数が減る。減り方は部分で違う")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1520_lines_by_part.png", "出典：" + SRC + "。数字は後÷前")

    # 図2：月ごとの変更の量（2つの数え方と、決まりを変えない1年）
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    m = mon["month"].to_numpy()
    ax.bar(m - 0.2, mon["count1_plain"] / 1000, 0.4, color=ORANGE, label="① 行をそのまま比べる")
    ax.bar(m + 0.2, mon["count2_ignore_space"] / 1000, 0.4, color=GREEN, label="② 空白の違いを無視する")
    ax.set_xticks(m); ax.set_xticklabels([f"{k}" for k in m]); ax.set_xlabel("月")
    ax.set_ylabel("変更の量（千行、足した行＋消した行）"); ax.set_ylim(0, mon["count1_plain"].max() / 1000 * 1.12)
    ax.set_title("7月の整え直しで、その月だけ大きく出る", fontsize=11.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax = axes[1]
    ax.plot(m, mon["edit_lines"] / 1000, marker="o", color=BLUE, label="決まりを7月に変えた1年（整え直しを除く）")
    ax.plot(m, mon["edit_lines_keep_rule"] / 1000, marker="s", color=GRAY, label="決まりを変えない1年")
    ax.axvline(SWITCH_MONTH - 0.5, color=INK, lw=0.8, ls=":")
    ax.set_xticks(m); ax.set_xlabel("月"); ax.set_ylabel("ふだんの変更の量（千行）")
    ax.set_ylim(0, mon["edit_lines_keep_rule"].max() / 1000 * 1.25)
    ax.set_title("同じ変更でも、7月からは少なく出る", fontsize=11.5)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, "a1520_monthly.png", "出典：" + SRC + "。左右とも、毎月同じ割合で文を書きかえ・足し・消した")

    # 図3：27通り（整え直しの月の量÷ふだんの月）
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    lab = {"indent_only": "字下げだけ 4→2字", "length_only": "1行の長さだけ 80→120字", "both": "両方"}
    for j, name in enumerate(CHANGES):
        s = grid[grid["change"] == name]
        xs = j + np.linspace(-0.1, 0.1, len(s))
        ax.scatter(xs - 0.14, s["july_count1_over_mean_jan_jun"], color=ORANGE, s=18, label="① 行をそのまま比べる" if j == 0 else None)
        ax.scatter(xs + 0.14, s["july_count2_over_mean_jan_jun"], color=GREEN, s=18, label="② 空白の違いを無視する" if j == 0 else None)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels([lab[k] for k in CHANGES])
    ax.set_ylim(0, grid["july_count1_over_mean_jan_jun"].max() * 1.3)
    ax.set_ylabel("7月の変更の量 ÷ 1〜6月の平均")
    ax.set_title("変え方で、整え直しの月のふくらみ方が違う（27通り）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)
    save(fig, "a1520_grid.png", "出典：" + SRC + "。文の長さと深さを変えた9通り×変え方3つ")
    print(json.dumps(res, ensure_ascii=False, indent=0))
    print(parts.to_string()); print(mon.to_string())


if __name__ == "__main__":
    main()
