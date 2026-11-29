"""1468 枠から少しはみ出た字が隣の欄に入る誤りは、文字ごとの正しさでは見えず、欄の値の取り違えとしてどれだけ出るのか？（架空のデータ）

作成者が置いた架空の手書きの紙の伝票（1つの置き方ごとに20,000枚）。欄の値はすべて架空の品番と数字。
置いたもの（基本）：
  - 1枚に明細8行。1行は左から 品番（英字2つ＋数字4つの6文字・枠は7文字分）・数量（1〜24、1〜2けた・枠は2文字分）・単価（120〜9,800円、3〜4けた・枠は4文字分）・金額（数量×単価、3〜6けた・枠は6文字分）
  - 枠の幅は「文字の数＋余白」。基本の余白は0.5文字分
  - 書く人（紙）ごとの字の幅は平均1文字分の右に長い形の乱数（ばらつきの強さ0.12）。1文字ごとに幅が±6%ほど揺れる
  - 書き始めの位置は枠の左から0.1〜0.5文字分（平らに散らばる）
  - 字の中心が枠の右の線を越えたら、読み取りの仕組みはその字を右どなりの欄の先頭に入れる（金額は右どなりがないので入れない）
  - 文字そのものの読み違えは1文字0.5%（ほかの字のどれかに読む）
  - 「文字ごとの正しさ」：1行の字を読む順に並べて、書いた字と1字ずつ突き合わせた割合（欄の区切りは見ない）
  - 「欄の値の正しさ」：欄ごとに、読んだ値が書いた値とまったく同じ割合
確かめ：字の幅のばらつき（0.06・0.12・0.2）× 余白（0.2・0.5・0.8文字分）× 文字の読み違え（0.2・0.5・1%）の27通り。seed 1468
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1468
SRC = "出典：架空の手書きの伝票（作成者が置いた字の幅・書き始めの位置・枠の余白・読み違えの割合からの乱数、seed 1468）"
N = 20000
LINES = 8
FIELDS = ["code", "qty", "unit", "amount"]
JP = {"code": "品番", "qty": "数量", "unit": "単価", "amount": "金額"}
CAP = {"code": 7, "qty": 2, "unit": 4, "amount": 6}
LET = "ABCDEFGHJKLMNPRSTUVWXYZ"
DIG = "0123456789"


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_values(rng):
    letters = rng.integers(0, len(LET), (N, LINES, 2))
    nums = rng.integers(0, 10, (N, LINES, 4))
    qty = rng.integers(1, 25, (N, LINES))
    unit = rng.integers(120, 9801, (N, LINES))
    amt = qty * unit
    return letters, nums, qty, unit, amt


def strings(letters, nums, qty, unit, amt, i, j):
    code = LET[letters[i, j, 0]] + LET[letters[i, j, 1]] + "".join(DIG[d] for d in nums[i, j])
    return [code, str(qty[i, j]), str(unit[i, j]), str(amt[i, j])]


def nlen(v):
    return np.floor(np.log10(v)).astype(int) + 1


def simulate(rng, wsd=0.12, margin=0.5, p=0.005, keep=False):
    letters, nums, qty, unit, amt = make_values(rng)
    W = rng.lognormal(-wsd ** 2 / 2, wsd, N)
    L = {"code": np.full((N, LINES), 6), "qty": nlen(qty), "unit": nlen(unit), "amount": nlen(amt)}
    jit = rng.normal(0, 0.06, (N, LINES, 4, 6))
    start = rng.uniform(0.1, 0.5, (N, LINES, 4))
    nover = {}
    for k, f in enumerate(FIELDS):
        widths = W[:, None, None] * (1 + jit[:, :, k, :])
        centers = start[:, :, k][..., None] + np.cumsum(widths, axis=2) - widths / 2
        inside = np.arange(6)[None, None, :] < L[f][..., None]
        over = (centers > CAP[f] + margin) & inside
        nover[f] = over.sum(axis=2) if f != "amount" else np.zeros((N, LINES), int)
    lost = {f: nover[f] for f in FIELDS}
    gained = {"code": np.zeros((N, LINES), int), "qty": nover["code"], "unit": nover["qty"], "amount": nover["unit"]}
    # 読んだ欄の文字の数と、文字の読み違え
    tot_chars = sum(L[f].sum() for f in FIELDS)
    subs = {}
    for f in FIELDS:
        nread = L[f] - lost[f] + gained[f]
        subs[f] = rng.binomial(nread, p)
    sub_chars = sum(subs[f].sum() for f in FIELDS)
    ovf = {f: (lost[f] > 0) | (gained[f] > 0) for f in FIELDS}
    wrong = {f: ovf[f] | (subs[f] > 0) for f in FIELDS}
    fields_total = 4 * N * LINES
    fields_wrong = sum(wrong[f].sum() for f in FIELDS)
    fields_wrong_overflow = sum(ovf[f].sum() for f in FIELDS)
    edit_err = sum((lost[f] + gained[f] + subs[f]).sum() for f in FIELDS)
    slip_any_overflow = np.any(np.stack([ovf[f] for f in FIELDS]), axis=(0, 2))
    slip_any_wrong = np.any(np.stack([wrong[f] for f in FIELDS]), axis=(0, 2))
    # はみ出しだけで読んだ金額と数量（文字の読み違えは入れない）
    g = gained["amount"]
    amt_read = np.where(g > 0, (unit % (10 ** g)) * (10 ** L["amount"]) + amt, amt)
    # 数量：品番の後ろの字（数字4つ）が入ると前に付く。単価へ出ていった字は消える
    gq = gained["qty"]; lq = lost["qty"]
    code_num = nums[..., 0] * 1000 + nums[..., 1] * 100 + nums[..., 2] * 10 + nums[..., 3]
    q_keep = qty // (10 ** lq)
    q_keep_len = L["qty"] - lq
    lettered = gq > 4
    qty_read = np.where(gq > 0, (code_num % (10 ** np.minimum(gq, 4))) * (10 ** q_keep_len) + q_keep, q_keep)
    qty_nonnum = lettered | (q_keep_len + gq == 0)
    res = dict(
        slips=N, fields=int(fields_total), chars=int(tot_chars),
        char_accuracy_reading_order_pct=r(100 * (1 - sub_chars / tot_chars), 3),
        char_accuracy_per_field_pct=r(100 * (1 - edit_err / tot_chars), 3),
        field_accuracy_pct=r(100 * (1 - fields_wrong / fields_total), 3),
        fields_wrong_pct=r(100 * fields_wrong / fields_total, 3),
        fields_wrong_from_overflow_pct=r(100 * fields_wrong_overflow / fields_total, 3),
        fields_wrong_sub_only_pct=r(100 * (fields_wrong - fields_wrong_overflow) / fields_total, 3),
        overflow_share_of_wrong_fields_pct=r(100 * fields_wrong_overflow / max(fields_wrong, 1), 3),
        slips_with_overflow_pct=r(100 * slip_any_overflow.mean(), 3),
        slips_with_wrong_field_pct=r(100 * slip_any_wrong.mean(), 3),
        amount_fields_gained_pct=r(100 * (g > 0).mean(), 3),
        amount_sum_overflow_only_vs_true_pct=r(100 * (amt_read.sum() / amt.sum() - 1), 3),
        amount_gained_mean_ratio=r((amt_read[g > 0] / amt[g > 0]).mean(), 2) if (g > 0).any() else 0.0,
        qty_fields_changed_pct=r(100 * ((gq > 0) | (lq > 0)).mean(), 3),
        qty_sum_overflow_only_vs_true_pct=r(100 * (qty_read[~qty_nonnum].sum() / qty[~qty_nonnum].sum() - 1), 3),
        by_field={JP[f]: dict(wrong_pct=r(100 * wrong[f].mean(), 3), wrong_from_overflow_pct=r(100 * ovf[f].mean(), 3),
                              lost_char_pct=r(100 * (lost[f] > 0).mean(), 3), gained_char_pct=r(100 * (gained[f] > 0).mean(), 3))
                  for f in FIELDS},
    )
    rows = []
    if keep:
        for i in range(1000):
            for j in range(LINES):
                vals = strings(letters, nums, qty, unit, amt, i, j)
                ks = [len(vals[k]) - (lost[f][i, j]) for k, f in enumerate(FIELDS)]
                seg = []
                for k in range(4):
                    inc = vals[k - 1][ks[k - 1]:] if k > 0 else ""
                    seg.append(inc + vals[k][:ks[k]])
                rows.append([i + 1, j + 1] + vals + seg + [int(any(ovf[f][i, j] for f in FIELDS))])
    return res, rows


def _edit(a, b):
    """2つの文字列の、足りない字・余分な字・違う字の最も少ない数"""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for x in range(1, la + 1):
        cur = [x] + [0] * lb
        for y in range(1, lb + 1):
            cur[y] = min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (a[x - 1] != b[y - 1]))
        prev = cur
    return prev[lb]


def main():
    rng = np.random.default_rng(SEED)
    base, rows = simulate(rng, keep=True)
    pd.DataFrame(rows, columns=["slip", "line", "code_true", "qty_true", "unit_true", "amount_true",
                                "code_split", "qty_split", "unit_split", "amount_split", "overflow_in_line"]).to_csv(
        DATA / "lines_first1000_slips.csv", index=False)
    main_ = dict(setting=dict(slips=N, lines=LINES, width_spread=0.12, margin_chars=0.5, char_error_pct=0.5), base=base)
    # 文字の読み違えだけ（はみ出しなし）と比べるため：余白を十分に広くした
    rz = np.random.default_rng(SEED + 2)
    nomargin, _ = simulate(rz, margin=5.0)
    main_["no_overflow_wide_margin"] = {k: nomargin[k] for k in ["char_accuracy_reading_order_pct", "char_accuracy_per_field_pct",
                                                                 "field_accuracy_pct", "fields_wrong_pct", "slips_with_wrong_field_pct"]}
    bf = pd.DataFrame([dict(field=k, **v) for k, v in base["by_field"].items()])
    bf.to_csv(RES / "by_field.csv", index=False)
    # 確かめ 27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for wsd in [0.06, 0.12, 0.2]:
        for mg in [0.2, 0.5, 0.8]:
            for p in [0.002, 0.005, 0.01]:
                g, _ = simulate(rg, wsd=wsd, margin=mg, p=p)
                grid.append(dict(width_spread=wsd, margin_chars=mg, char_error_pct=r(100 * p, 1),
                                 char_accuracy_reading_order_pct=g["char_accuracy_reading_order_pct"],
                                 char_accuracy_per_field_pct=g["char_accuracy_per_field_pct"],
                                 field_accuracy_pct=g["field_accuracy_pct"], fields_wrong_pct=g["fields_wrong_pct"],
                                 fields_wrong_from_overflow_pct=g["fields_wrong_from_overflow_pct"],
                                 overflow_share_of_wrong_fields_pct=g["overflow_share_of_wrong_fields_pct"],
                                 slips_with_wrong_field_pct=g["slips_with_wrong_field_pct"],
                                 amount_sum_overflow_only_vs_true_pct=g["amount_sum_overflow_only_vs_true_pct"]))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    main_["grid"] = dict(
        char_acc_min_pct=r(gdf.char_accuracy_reading_order_pct.min(), 3), char_acc_max_pct=r(gdf.char_accuracy_reading_order_pct.max(), 3),
        field_wrong_min_pct=r(gdf.fields_wrong_pct.min(), 3), field_wrong_max_pct=r(gdf.fields_wrong_pct.max(), 3),
        overflow_share_min_pct=r(gdf.overflow_share_of_wrong_fields_pct.min(), 3), overflow_share_max_pct=r(gdf.overflow_share_of_wrong_fields_pct.max(), 3),
        amount_sum_min_pct=r(gdf.amount_sum_overflow_only_vs_true_pct.min(), 3), amount_sum_max_pct=r(gdf.amount_sum_overflow_only_vs_true_pct.max(), 3),
        by_margin={str(k): dict(overflow_wrong_min_pct=r(g.fields_wrong_from_overflow_pct.min(), 3),
                                overflow_wrong_max_pct=r(g.fields_wrong_from_overflow_pct.max(), 3))
                   for k, g in gdf.groupby("margin_chars")},
        by_char_error={str(k): dict(char_acc_min_pct=r(g.char_accuracy_reading_order_pct.min(), 3), char_acc_max_pct=r(g.char_accuracy_reading_order_pct.max(), 3))
                       for k, g in gdf.groupby("char_error_pct")},
    )
    with open(RES / "a1468_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：2つの物差し（文字ごと・欄の値）、はみ出しあり（基本）となし
    nm = main_["no_overflow_wide_margin"]
    labels = ["文字ごとの誤り\n（読む順に突き合わせ）", "文字ごとの誤り\n（欄ごとに突き合わせ）", "値が違う欄"]
    a = [100 - base["char_accuracy_reading_order_pct"], 100 - base["char_accuracy_per_field_pct"], base["fields_wrong_pct"]]
    b = [100 - nm["char_accuracy_reading_order_pct"], 100 - nm["char_accuracy_per_field_pct"], nm["fields_wrong_pct"]]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(3); w = 0.38
    ax.bar(xs - w / 2, b, w, color=LIGHT, label="余白を広くした（はみ出しなし）")
    ax.bar(xs + w / 2, a, w, color=ORANGE, label="基本の余白0.5文字分（はみ出しあり）")
    for x, u, v in zip(xs, b, a):
        ax.text(x - w / 2, u + 0.05, f"{u:.3f}%", ha="center", va="bottom", fontsize=8.5)
        ax.text(x + w / 2, v + 0.05, f"{v:.3f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, max(a + b) * 1.25)
    ax.set_ylabel("誤りの割合（%）")
    ax.set_title("読む順の文字の誤りは同じでも、値が違う欄ははみ出しで増えた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1468_two_measures.png", SRC + "　各20,000枚・160,000行。文字の読み違えはどちらも0.5%")
    # 図2：欄ごとの、値が違う割合（はみ出しによるもの・文字の読み違えだけ）
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(len(bf))
    ov = bf.wrong_from_overflow_pct.values; sb = (bf.wrong_pct - bf.wrong_from_overflow_pct).values
    ax.bar(xs, sb, color=LIGHT, label="文字の読み違えだけ")
    ax.bar(xs, ov, bottom=sb, color=ORANGE, label="字が出ていった・入ってきた")
    for x, t in zip(xs, bf.wrong_pct):
        ax.text(x, t + 0.1, f"{t:.3f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{f}\n（左から{i + 1}番目）" for i, f in enumerate(bf.field)])
    ax.set_ylim(0, bf.wrong_pct.max() * 1.25)
    ax.set_ylabel("値が違う欄の割合（%）")
    ax.set_title("枠いっぱいの単価から出た字が、右どなりの金額の値を変えた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1468_by_field.png", SRC + "　基本の置き方、20,000枚")
    # 図3：27通り
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(gdf))
    sub_only = gdf.fields_wrong_pct - gdf.fields_wrong_from_overflow_pct
    ax.bar(xx, sub_only, color=LIGHT, label="文字の読み違えだけで値が違う欄")
    ax.bar(xx, gdf.fields_wrong_from_overflow_pct, bottom=sub_only, color=ORANGE, label="はみ出しで値が違う欄")
    ax.plot(xx, 100 - gdf.char_accuracy_reading_order_pct, "o", color=INK, ms=4, label="文字ごとの誤り（読む順）")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{a:g}/{b:g}/{c:g}%" for a, b, c in zip(gdf.width_spread, gdf.margin_chars, gdf.char_error_pct)], rotation=90, fontsize=7)
    ax.set_ylim(0, gdf.fields_wrong_pct.max() * 1.2)
    ax.set_ylabel("割合（%）")
    ax.set_xlabel("字の幅のばらつき / 余白（文字分） / 文字の読み違え")
    ax.set_title("27通りの置き方で、値が違う欄と文字ごとの誤り")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1468_grid.png", SRC + "　27通り、各20,000枚", y=-0.2)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(gdf.to_string())


if __name__ == "__main__":
    main()
