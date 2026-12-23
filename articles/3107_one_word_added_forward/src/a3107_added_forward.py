"""3107 80語の段落の真ん中に1語足すと、前から詰める決め方では行の区切りが平均何行先まで動き、1行も先へ動かない段落は何%あるのか（行の折り返し）

40語目の後ろに1語足して前から詰め直し、元の区切りのうち動いた最後のものが、足した語の入った行の終わりから数えて何番目かを数える。
行の幅・足す語の長さ・足す場所・段落の長さ・語の長さの置き方を変えた場合も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SHORT, WIDTH, MIDDLE, PARAS, DATA, RES, ORANGE, INK)

NO = 3107
SRC = "出典：作成者が置いた架空の段落（乱数の種 3105）。"
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), min(100 * t[2], 100.0)]


def pt(t):
    """割合の差の［値, 下, 上］をポイントにする"""
    return [100 * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else "" if r[k] is None else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def moved(L, x, w=WIDTH, at=MIDDLE, cut=False):
    """at 語目の後ろに1語足す（cut なら at+1 語目を削る）前とあとで、行の始まりを元の語の番号でそろえて比べる。
    ahead 何行先まで動いたか（0なら動かない）、rest 後ろにあった元の区切りの数、gone 動いた区切りの数、end 後ろの区切りの終わりまで動いたか、
    before 足した所より前で変わった区切りの数、more 行の数の増え、touch 足した所のすぐ後ろの語（比べない語）が元から行の頭だったか"""
    N, n = L.shape; a = wrap_front(L, w); B = np.zeros((N, n), bool); lo = at + 1
    if cut:
        b = wrap_front(np.delete(L, at, 1), w); B[:, :at] = b[:, :at]; B[:, lo:] = b[:, at:]
    else:
        b = wrap_front(np.concatenate([L[:, :at], x[:, None], L[:, at:]], 1), w); B[:, :at] = b[:, :at]; B[:, lo:] = b[:, at + 2:]
    o = np.cumsum(a[:, lo:], 1); gone = a[:, lo:] & ~B[:, lo:]; ahead = np.where(gone, o, 0).max(1); rest = o[:, -1]
    return dict(ahead=ahead, rest=rest, gone=gone.sum(1), end=(ahead == rest) & (ahead > 0), before=(a[:, :at] != B[:, :at]).sum(1), more=b.sum(1) - a.sum(1), touch=a[:, at])


def line(r):
    a = r["ahead"]; m = a > 0
    return {**flat("mean_ahead", list(mean_band(a))), **flat("stay_pct", pct(mean_band(~m))), **flat("moved_mean", list(mean_band(a[m]))), **flat("to_end_pct", pct(mean_band(r["end"]))),
            **flat("rest_mean", list(mean_band(r["rest"]))), "median": int(q_inv(a, .5)), "p90": int(q_inv(a, .9)), "paras": len(a)}


def main():
    out = {"field_check": check_field()}; L, x = make_field(); r = moved(L, x); a = r["ahead"]; stay = a == 0
    # ---- 主な値 ----
    out["main"] = {**line(r), "more_lines_pct": pct(mean_band(r["more"] > 0)), "fewer_lines": int((r["more"] < 0).sum()), "stay_and_more_lines_pct": pct(mean_band(stay & (r["more"] > 0))),
                   "stay_same_lines_pct": pct(mean_band(stay & (r["more"] == 0))), "breaks_before_changed": int(r["before"].sum()), "all_moved_in_a_row": bool((r["gone"] == a).all()),
                   "no_break_after_word41": int((r["rest"] == 0).sum()), "word41_was_head_pct": pct(mean_band(r["touch"])), "max_ahead": int(a.max())}
    spread = [{"ahead": i, **flat("pct", pct(mean_band(a == i))), "to_end_pct": float(100 * ((a == i) & r["end"]).mean()), "not_to_end_pct": float(100 * ((a == i) & ~r["end"]).mean())} for i in range(int(a.max()) + 1)]
    # ---- 足す語の長さ ----
    pick = lambda i: {k: v[i] for k, v in r.items()}
    length = [{"added": "%d字" % k, **line(pick(x == k))} for k in range(1, 13)]
    group = [{"added": "%d〜%d字" % (p, q), **line(pick((x >= p) & (x <= q)))} for p, q in ((1, 4), (5, 8), (9, 12))]
    # ---- 置き方 ----
    rob = [{"setting": "主な場（幅30字）", **line(r)}] + [{"setting": "幅%d字" % w, **line(moved(L, x, w))} for w in (20, 40, 60)]
    rob += [{"setting": "1語削る（41語目）", **line(moved(L, x, cut=True))}, {"setting": "10語目の後ろに足す", **line(moved(L, x, at=10))}, {"setting": "70語目の後ろに足す", **line(moved(L, x, at=70))}]
    M, y = make_field(share=SHORT); rob.append({"setting": "短い語が多い", **line(moved(M, y))})
    M, y = make_field(words=40); rob.append({"setting": "1本40語の20語目の後ろ", **line(moved(M, y, at=20))})
    M, y = make_field(words=160); rob += [{"setting": "1本160語の80語目の後ろ", **line(moved(M, y, at=80))}, {"setting": "1本160語の40語目の後ろ", **line(moved(M, y))}]
    remake = [{"seed": s, **line(moved(*make_field(s)))} for s in REMAKE]
    out.update(spread=spread, by_added_length=length, by_added_group=group, robust=rob, remake=remake)
    with open(RES / "a3107_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "spread.csv", spread); write_csv(RES / "by_added_length.csv", length + group); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "paragraphs_breaks_moved.csv", [{"paragraph": i + 1, "added_chars": int(x[i]), "lines_ahead": int(a[i]), "breaks_after": int(r["rest"][i]), "added_lines": int(r["more"][i])} for i in range(PARAS)])

    # ---- 図1：何行先まで動いたかの分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); t = [s["ahead"] for s in spread]; p = [s["not_to_end_pct"] for s in spread]; e = [s["to_end_pct"] for s in spread]
    ax.bar(t[:1], p[:1], color="white", edgecolor=ORANGE, lw=1.6, width=.72, label="1行も先へ動かない")
    ax.bar(t[1:], p[1:], color=ORANGE, width=.76, label="途中で元の区切りに戻る")
    ax.bar(t[1:], e[1:], bottom=p[1:], color=ORANGE, edgecolor="white", hatch="///", lw=0, width=.76, label="段落の終わりまで動く")
    for s in spread:
        ax.text(s["ahead"], s["pct"] + .5, show(s["pct"], 1 if s["pct"] >= .1 else 2), ha="center", fontsize=9)
    m = out["main"]["mean_ahead"]; ax.plot([m, m], [7.6, 28], color=INK, ls=":", lw=1.4); ax.text(m + .12, 25.5, f"平均{show(m, 2)}行先", fontsize=10)
    ax.set_xticks(t); ax.set_ylim(0, 32); ax.set_xlabel("行の区切りが何行先まで動いたか"); ax.set_ylabel("段落の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("平均は4行ほどでも、動かない段落と終わりまで動く段落に分かれる", fontsize=12.5)
    save(fig, "a3107_spread.png", SRC + "幅30字、80語の段落20,000本の40語目の後ろに1語足し、前から詰め直す")

    # ---- 図2：足す語の長さごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); t = range(1, 13)
    for ax, key, top, yl in ((axes[0], "mean_ahead", 7.4, "何行先まで動いたかの平均（行）"), (axes[1], "stay_pct", 88, "1行も先へ動かない段落（%）")):
        ax.bar(t, [s[key] for s in length], width=.7, color=ORANGE if key == "mean_ahead" else "white", edgecolor=ORANGE, lw=1.4, yerr=err(length, key), ecolor=INK, error_kw={"elinewidth": 1}, label="前から詰める")
        for i, s in zip(t, length): ax.text(i, s[key + "_hi"] + top * .012, show(s[key]), ha="center", fontsize=8.8)
        ax.set_xticks(t); ax.set_ylim(0, top); ax.set_xlabel("足した語の長さ（字）"); ax.set_ylabel(yl); ax.legend(frameon=False, fontsize=9.5, loc="upper left" if key == "mean_ahead" else "upper right")
    fig.suptitle("長い語を足すと先まで動きやすく、動かない段落は少ない", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3107_added_length.png", SRC + "幅30字、80語の段落20,000本を足した語の長さで分けた。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図3：幅ごとの、動かない・途中まで・終わりまで ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); by = {s["setting"]: s for s in rob}
    pickup = [("幅20字", "幅20字"), ("主な場（幅30字）", "幅30字\n（主な場）"), ("幅40字", "幅40字"), ("幅60字", "幅60字"), ("短い語が多い", "短い語が多い\n（幅30字）"), ("1本160語の40語目の後ろ", "1本160語の\n40語目の後ろ")]
    q = [by[k] for k, _ in pickup][::-1]; t = np.arange(len(q)); s0 = np.array([s["stay_pct"] for s in q]); s2 = np.array([s["to_end_pct"] for s in q]); s1 = 100 - s0 - s2
    ax.barh(t, s0, color="white", edgecolor=ORANGE, lw=1.4, height=.62, label="1行も先へ動かない"); ax.barh(t, s1, left=s0, color=ORANGE, height=.62, label="途中で元の区切りに戻る")
    ax.barh(t, s2, left=s0 + s1, color=ORANGE, edgecolor="white", hatch="///", lw=0, height=.62, label="段落の終わりまで動く")
    box = dict(facecolor="white", edgecolor="none", pad=1.2)
    for i, s in enumerate(q):
        for v, c in ((s0[i], s0[i] / 2), (s1[i], s0[i] + s1[i] / 2), (s2[i], s0[i] + s1[i] + s2[i] / 2)):
            if v > 4: ax.text(c, i, show(v) + "%", ha="center", va="center", fontsize=9, bbox=box)
        ax.text(101.5, i, f"平均{show(s['mean_ahead'], 2)}行先（後ろの区切り{show(s['rest_mean'])}）", va="center", fontsize=9)
    ax.set_yticks(t); ax.set_yticklabels([v for _, v in pickup][::-1]); ax.set_xlim(0, 100); ax.set_xlabel("段落の割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    ax.set_title("幅が広いと後ろの区切りが少なく、終わりまで動く段落が多い", fontsize=12.5, pad=30)
    save(fig, "a3107_settings.png", SRC + "書いていない所は幅30字、80語の40語目の後ろに1語足す。20,000本。「後ろの区切り」は41語目より後ろにあった元の区切りの数の平均", y=-0.03)


if __name__ == "__main__":
    main()
