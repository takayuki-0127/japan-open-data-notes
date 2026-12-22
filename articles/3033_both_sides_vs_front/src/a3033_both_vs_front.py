"""3033 手本が十分にあるとき、両隣から補うと前の字だけの何倍当たり、いちばんよく出る字で埋めるのとは何ポイント違うか（欠け文字の補い）

置いた続き方の表そのものから、当たる割合を足し算で出す（式の値）。
同じ表で実際に10万か所を補い、式の値と合うかを数える。この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_links, blank_runs, find_blanks, ceiling, per_set, rate_band, diff_band, times_band, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, RATE50, KINDS, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3033
SRC = "出典：作成者が置いた架空のデータ（記事3033）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def share(a, b):
    return pct(rate_band(a, b))


def gap(x, y):
    """（当たり, 欠けの数）2つの差。同じ組どうしを対にする（ポイント）"""
    return pct(diff_band(*x, *y))


def times(x, y):
    """（当たり, 欠けの数）2つの割合の比。同じ組どうしを対にする"""
    return [float(v) for v in times_band(*x, *y)]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3033）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}



def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key] for r in rows if r["kind"] == "remake"]
    return [min(v), max(v)]


def exact(Q):
    """置いた続き方の表から出す、当たる割合（%）。後ろの字だけは、右の字ごとにいちばん多い左の字を足す"""
    b, f, t = ceiling(Q)
    return {"both": 100 * b, "front": 100 * f, "back": 100 * float(Q.max(0).sum()), "top": 100 * t, "times": b / f, "diff_top": 100 * (b - t)}


def fill(Q, B):
    """置いた表で補う。欠けごとの、補った字（4つの補い方）"""
    T = Q / Q.sum(1, keepdims=True)
    both = (T[:, :, None] * T[None]).argmax(1)          # ［左の字×右の字］→ 補う字
    return {"both": both[B["a"], B["b"]], "front": T.argmax(1)[B["a"]], "back": Q.argmax(0)[B["b"]], "top": np.full(len(B["s"]), RATE50.argmax())}


def exact_together(Q):
    """置いた続き方の表から出す、両隣と前の字だけの当たり外れの組み合わせ（%）。左・本当の字・右の並びの出る割合を足す"""
    T = Q / Q.sum(1, keepdims=True); W = Q[:, :, None] * T[None]          # ［左×本当の字×右］の出る割合
    k = np.arange(KINDS); pick = W.argmax(1); one = T.argmax(1)            # 両隣で選ぶ字［左×右］、前の字だけで選ぶ字［左］
    b = pick[:, None, :] == k[None, :, None]; f = (one[:, None] == k)[:, :, None]; same = (pick == one[:, None])[:, None, :]
    v = lambda m: float(100 * (W * m).sum()); s = v(same)
    return {"both_right": v(b & f), "only_both": v(b & ~f), "only_front": v(~b & f), "neither": v(~b & ~f), "same_letter": s,
            "when_same": 100 * v(b & same) / s, "when_different_both": 100 * v(b & ~same) / (100 - s), "when_different_front": 100 * v(f & ~same) / (100 - s)}


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); Q = f["Q"]; X = f["doc"]; n = len(X)
    out["formula"] = exact(Q)
    B = find_blanks(X, blank_runs(n)); g = fill(Q, B); ok = {k: v == B["true"] for k, v in g.items()}
    h = {k: per_set(v, B, n) for k, v in ok.items()}
    out["counted"] = {k: share(*v) for k, v in h.items()}
    out["counted"].update(times=times(h["both"], h["front"]), diff_front=gap(h["both"], h["front"]), diff_top=gap(h["both"], h["top"]), blanks=int(len(B["s"])))
    # 両隣と前の字だけの、当たり外れの組み合わせ
    one = np.ones(len(B["s"]))
    both, fr = ok["both"], ok["front"]
    out["together"] = {k: share(*per_set(v, B, n)) for k, v in (("both_right", both & fr), ("only_both", both & ~fr), ("only_front", ~both & fr), ("neither", ~both & ~fr), ("same_letter", g["both"] == g["front"]))}
    same = g["both"] == g["front"]
    out["when_different"] = {k: pct(rate_band(per_set(v & ~same, B, n)[0], per_set(one * ~same, B, n)[0])) for k, v in (("both", both), ("front", fr))}
    out["when_same"] = pct(rate_band(per_set(both & same, B, n)[0], per_set(one * same, B, n)[0]))
    out["formula_together"] = exact_together(Q)
    # 左の残った字ごとの、式の値と数えた値
    T = Q / Q.sum(1, keepdims=True)
    fb = 100 * (T[:, :, None] * T[None]).max(1).sum(1); ff = 100 * T.max(1)
    c = np.bincount(B["a"], minlength=KINDS)
    left = [{"left": k, "blanks": int(c[k]), "formula_both": float(fb[k]), "counted_both": float(100 * both[B["a"] == k].mean()),
             "formula_front": float(ff[k]), "counted_front": float(100 * fr[B["a"] == k].mean())} for k in range(KINDS)]
    out["by_left"] = {"both_min_max": [float(fb.min()), float(fb.max())], "front_min_max": [float(ff.min()), float(ff.max())],
                      "max_gap_both": max(abs(r["formula_both"] - r["counted_both"]) for r in left), "max_gap_front": max(abs(r["formula_front"] - r["counted_front"]) for r in left),
                      "both_not_lower": int((fb >= ff).sum())}
    # 1か所だけの例（1組目の、はじめの3か所）
    out["example"] = []
    for q in range(3):
        a, b = B["a"][q], B["b"][q]; w = T[a] * T[:, b]; w = w / w.sum(); o = np.argsort(-w)[:3]
        out["example"].append({"place": int(B["t"][q]), "left": int(a), "right": int(b), "true": int(B["true"][q]), "top3_both": [[int(k), float(100 * w[k])] for k in o],
                               "pick_front": int(g["front"][q]), "front_chance": float(100 * T[a].max()), "pick_back": int(g["back"][q])})
    out["strength"] = [{"sd": sd, **exact(make_links(sd=sd))} for sd in (.5, 1., 1.5, 2., 2.5, 3., 3.5, 4.)]
    out["remake"] = []
    for j in REMAKE:
        q = make_links(j); y = make_field(seed=j * 10 + 1, sets=100, link_seed=j)["doc"]; b = find_blanks(y, blank_runs(100)); e = {k: per_set(v == b["true"], b, 100) for k, v in fill(q, b).items()}
        out["remake"].append({"kind": "remake", "link_seed": j, **exact(q), "counted_both": share(*e["both"])[0], "counted_front": share(*e["front"])[0], "counted_top": share(*e["top"])[0], "counted_times": times(e["both"], e["front"])[0]})
    out["remake_range"] = {k: spread(out["remake"], k) for k in ("both", "front", "back", "times", "diff_top", "counted_both", "counted_front", "counted_top", "counted_times")}
    # 素朴な足し算（3重のくり返し）と照らす
    P = [[float(v) for v in r] for r in T]
    s = sum(float(RATE50[a]) * max(P[a][x] * P[x][b] for x in range(KINDS)) for a in range(KINDS) for b in range(KINDS))
    out["naive_gap"] = abs(100 * s - out["formula"]["both"])
    (RES / "a3033_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "strength.csv", out["strength"]); write_csv(RES / "remade_fields.csv", out["remake"])
    write_csv(DATA / "by_left_letter.csv", left)
    write_csv(DATA / "by_set.csv", [{"set": i + 1, "blanks": int(h["both"][1][i]), **{k: int(h[k][0][i]) for k in h}} for i in range(n)])

    # ---- 図1：式の値と、数えた値 ----
    F, C = out["formula"], out["counted"]; ks = ["both", "front", "back", "top"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (k, col, ha, nm) in enumerate(zip(ks, (BLUE, ORANGE, "white", GRAY), (None, None, "//", None), ("両隣", "前の字だけ", "後ろの字だけ", "いちばんよく出る字"))):
        ax.bar(i, C[k][0], width=.56, color=col, hatch=ha, edgecolor=ORANGE if ha else col, label=nm)
        ax.plot([i - .36, i + .36], [F[k]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None)
        ax.plot([i, i], C[k][1:], color=INK, lw=1.4)
        ax.text(i, F[k] + 2, f"数えた {num(C[k][0])}%\n式 {num(F[k])}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["両隣から", "前の字だけから", "後ろの字だけから", "いちばんよく出る\n字で埋める"])
    ax.set_ylim(0, 84); ax.set_ylabel("当たる割合（%）")
    H, L = ax.get_legend_handles_labels(); o = [1, 2, 3, 4, 0] if L[0] == "式の値" else range(5)
    ax.legend([H[i] for i in o], [L[i] for i in o], frameon=False, fontsize=9, loc="upper right")
    ax.set_title("置いた表で10万か所を補うと、式の値とほぼ同じになる")
    save(fig, "a3033_formula_vs_counted.png", SRC + "細い縦線は、200組から出した95%の幅")

    # ---- 図2：組ごとの当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(-.5, 81, 1)
    for k, col, nm in (("top", GRAY, "いちばんよく出る字"), ("front", ORANGE, "前の字だけ"), ("both", BLUE, "両隣")):
        ax.hist(100 * h[k][0] / h[k][1], bins=bins, color=col, label=nm)
        ax.axvline(F[k], color=INK, ls=":", lw=1.4, label="式の値" if k == "both" else None)
    ax.set_xlim(0, 80); ax.set_xlabel("1組（500か所）の中で当たった割合（%）"); ax.set_ylabel("組の数（200組のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.545, 1)); ax.set_title("1組ごとの値は振れるが、3つの補い方は重ならない")
    save(fig, "a3033_by_set.png", SRC + "200組、1ポイントきざみ")

    # ---- 図3：つながりの強さ ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3)); S = out["strength"]; x = [r["sd"] for r in S]
    for k, col, mk, nm in (("both", BLUE, "o", "両隣"), ("front", ORANGE, "s", "前の字だけ"), ("top", GRAY, "^", "いちばんよく出る字")):
        ax[0].plot(x, [r[k] for r in S], color=col, marker=mk, label=nm)
    ax[0].set_ylim(0, 100); ax[0].set_ylabel("当たる割合（%、式の値）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[0].set_title("当たる割合")
    ax[1].plot(x, [r["times"] for r in S], color=INK, marker="o", label="両隣 ÷ 前の字だけ")
    for r in S:
        ax[1].text(r["sd"] + (.24 if r["sd"] == 2.5 else 0), r["times"] + .06, num(r["times"]), ha="center", fontsize=9)
    ax[1].set_ylim(0, 2.2); ax[1].set_ylabel("倍率（式の値）"); ax[1].legend(frameon=False, fontsize=9.5, loc="lower right"); ax[1].set_title("何倍か")
    for a in ax:
        a.axvline(2.5, color=INK, ls=":", lw=1); a.set_xticks(x); a.set_xlabel("つながりの強さ（主な場は2.5）")
    fig.tight_layout()
    save(fig, "a3033_strength.png", SRC + "点線は主な場の強さ")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
