"""3108 段落全体で決める決め方では、真ん中に1語足したとき、足した所より前の行の区切りまで動く段落は何%で、何行前まで動くのか（行の折り返し）

40語目の後ろに1語足して段落全体で決め直し、足した所より前の行の始まりが変わった段落と、いちばん前の変わった所から足した所までにあった元の区切りの数を数える。
前の区切りを元のまま残すと、余りの2乗の合計が最小にならない段落も数え、同点の決め方で動いただけの分と分ける。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, whole_table, lines_of, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SHORT, WIDTH, MIDDLE, PARAS, DATA, RES, ORANGE, BLUE, INK)

NO = 3108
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


def moved(L, x, wrap=wrap_whole, w=WIDTH, at=MIDDLE, cut=False, **k):
    """at 語目の後ろに1語足す（cut なら at+1 語目を削る）前とあとで、行の始まりを元の語の番号でそろえて比べる。
    back 何行前まで動いたか（0なら動かない。動いたら少なくとも1）、room 前にあった元の区切りの数、ahead 何行先まで動いたか"""
    N, n = L.shape; a = wrap(L, w, **k); B = np.zeros((N, n), bool); lo = at + 1
    if cut:
        b = wrap(np.delete(L, at, 1), w, **k); B[:, :at] = b[:, :at]; B[:, lo:] = b[:, at:]
    else:
        b = wrap(np.concatenate([L[:, :at], x[:, None], L[:, at:]], 1), w, **k); B[:, :at] = b[:, :at]; B[:, lo:] = b[:, at + 2:]
    o = np.cumsum(a[:, lo:], 1); ahead = np.where(a[:, lo:] & ~B[:, lo:], o, 0).max(1)
    d = a[:, 1:at] != B[:, 1:at]; hit = d.any(1); first = np.where(hit, d.argmax(1) + 1, at)
    c = (a[:, :at] & (np.arange(at) >= first[:, None])).sum(1)
    return dict(back=np.where(hit, np.maximum(c, 1), 0), room=a[:, 1:at].sum(1), ahead=ahead)


def line(r):
    b, a = r["back"], r["ahead"]; m = b > 0
    return {**flat("moved_pct", pct(mean_band(m))), **flat("moved_mean_back", list(mean_band(b[m]))), "median_back": int(q_inv(b[m], .5)), "p90_back": int(q_inv(b[m], .9)),
            **flat("to_top_pct", pct(mean_band(m & (b >= r["room"])))), **flat("room_mean", list(mean_band(r["room"]))),
            **flat("ahead_mean", list(mean_band(a))), **flat("ahead_stay_pct", pct(mean_band(a == 0))), **flat("neither_pct", pct(mean_band((a == 0) & ~m))), "paras": len(b)}


def must_move(L, x):
    """前の区切りを元のまま残すと、余りの2乗の合計が最小にならない段落か。
    残したときの最小＝40語目の入った行より前の行の合計（元のまま）＋その行の始まりから後ろを決め直した最小"""
    a = wrap_whole(L); M = np.concatenate([L[:, :MIDDLE], x[:, None], L[:, MIDDLE:]], 1); best = whole_table(M)[0]
    p = np.where(a[:, :MIDDLE], np.arange(MIDDLE), 0).max(1); T = lines_of(L, a); g = a[:, :MIDDLE].sum(1) - 1
    keep = ((T["room"] ** 2) * (np.arange(T["room"].shape[1]) < g[:, None])).sum(1) + best[np.arange(len(L)), p]
    return keep > best[:, 0]


def kinds(r):
    """前だけ・先だけ・両方・どちらも動かない段落の割合"""
    m, f = r["back"] > 0, r["ahead"] > 0
    return {k: pct(mean_band(v)) for k, v in (("both", m & f), ("back_only", m & ~f), ("ahead_only", ~m & f), ("neither", ~m & ~f))}


def main():
    out = {"field_check": check_field()}; L, x = make_field(); r = moved(L, x); f = moved(L, x, wrap_front); m = r["back"] > 0; must = must_move(L, x); b = r["back"]
    # ---- 主な値 ----
    out["main"] = {**line(r), "must_pct": pct(mean_band(must)), "tie_only_pct": pct(mean_band(m & ~must)), "must_but_not_moved": int((must & ~m).sum()), "max_back": int(b.max()),
                   "kinds_whole": kinds(r), "kinds_front": kinds(f), "front": {**flat("ahead_mean", list(mean_band(f["ahead"]))), "back_moved_paras": int((f["back"] > 0).sum())},
                   "ahead_whole_minus_front": list(mean_band(r["ahead"] - f["ahead"])), "neither_whole_minus_front_pt": pt(mean_band(((r["ahead"] == 0) & ~m) * 1. - (f["ahead"] == 0)))}
    spread = [{"back": i, **flat("pct_of_moved", pct(mean_band(b[m] == i))), "pct_of_all": float(100 * (b == i).mean())} for i in range(1, int(b.max()) + 1)]
    # ---- 足す語の長さ ----
    pick = lambda i: {k: v[i] for k, v in r.items()}
    length = [{"added": "%d字" % k, **line(pick(x == k))} for k in range(1, 13)]
    group = [{"added": "%d〜%d字" % (p, q), **line(pick((x >= p) & (x <= q)))} for p, q in ((1, 4), (5, 8), (9, 12))]
    # ---- 置き方 ----
    rob = [{"setting": "主な場（幅30字）", **line(r)}] + [{"setting": "幅%d字" % w, **line(moved(L, x, w=w))} for w in (20, 40, 60)]
    rob += [{"setting": "同点を逆に決める", **line(moved(L, x, tie="back"))}, {"setting": "1語削る（41語目）", **line(moved(L, x, cut=True))}]
    rob += [{"setting": "10語目の後ろに足す", **line(moved(L, x, at=10))}, {"setting": "70語目の後ろに足す", **line(moved(L, x, at=70))}]
    M, y = make_field(share=SHORT); rob.append({"setting": "短い語が多い", **line(moved(M, y))})
    M, y = make_field(words=40); rob.append({"setting": "1本40語の20語目の後ろ", **line(moved(M, y, at=20))})
    M, y = make_field(words=160); rob.append({"setting": "1本160語の80語目の後ろ", **line(moved(M, y, at=80))})
    remake = []
    for s in REMAKE:
        M, y = make_field(s); remake.append({"seed": s, **line(moved(M, y)), **flat("must_pct", pct(mean_band(must_move(M, y))))})
    out.update(spread=spread, by_added_length=length, by_added_group=group, robust=rob, remake=remake)
    with open(RES / "a3108_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "spread.csv", spread); write_csv(RES / "by_added_length.csv", length + group); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "paragraphs_breaks_moved.csv", [{"paragraph": i + 1, "added_chars": int(x[i]), "lines_back": int(b[i]), "breaks_before": int(r["room"][i]), "must_move_back": int(must[i]), "lines_ahead": int(r["ahead"][i])} for i in range(PARAS)])

    # ---- 図1：何行前まで動いたかの分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 4.5)); t = [s["back"] for s in spread]; v = [s["pct_of_moved"] for s in spread]
    ax.bar(t, v, color=BLUE, width=.72, yerr=err(spread, "pct_of_moved"), ecolor=INK, error_kw={"elinewidth": 1}, label="段落全体で決める")
    for a, s in zip(t, spread): ax.text(a, s["pct_of_moved_hi"] + .5, show(s["pct_of_moved"], 1 if s["pct_of_moved"] >= .1 else 2), ha="center", fontsize=9)
    q = out["main"]["moved_mean_back"]; ax.plot([q, q], [12.6, 31], color=INK, ls=":", lw=1.4); ax.text(q + .12, 28, f"平均{show(q, 2)}行前", fontsize=10)
    ax.set_xticks(t); ax.set_ylim(0, 36); ax.set_xlabel("足した所から何行前の区切りまで動いたか"); ax.set_ylabel("前が動いた段落の中の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title(f"前の行が動くのは{show(out['main']['moved_pct'])}%の段落。その中では1行前までがいちばん多い", fontsize=12.5)
    save(fig, "a3108_spread.png", SRC + "幅30字、80語の段落20,000本の40語目の後ろに1語足し、全体で決め直す。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：前・先のどちらが動くか、2つの決め方 ----
    fig, ax = plt.subplots(figsize=(9.4, 3.9)); name = (("both", "前も先も動く"), ("back_only", "前だけ動く"), ("ahead_only", "先だけ動く"), ("neither", "どちらも動かない")); t = np.arange(4)
    for o, key, c, s in ((-.2, "kinds_front", ORANGE, "前から詰める"), (.2, "kinds_whole", BLUE, "段落全体で決める")):
        z = [out["main"][key][k] for k, _ in name]; ax.bar(t + o, [q[0] for q in z], width=.38, color=c, yerr=np.array([[q[0] - q[1] for q in z], [q[2] - q[0] for q in z]]), ecolor=INK, error_kw={"elinewidth": 1}, label=s)
        for a, q in zip(t, z): ax.text(a + o, q[2] + 1.2, "0" if q[0] == 0 else show(q[0]), ha="center", fontsize=9.5)
    ax.set_xticks(t); ax.set_xticklabels([s for _, s in name]); ax.set_ylim(0, 84); ax.set_ylabel("段落の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("全体で決めると、どちらも動かない段落は少なくなり、前の行も動く", fontsize=12.5)
    save(fig, "a3108_back_and_ahead.png", SRC + "幅30字、80語の段落20,000本の40語目の後ろに1語足す。細い線は値の幅（±1.96×標準誤差）", y=-0.05)

    # ---- 図3：置き方ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True); q = rob[::-1]; t = np.arange(len(q))
    for ax, key, top, xl, un in ((axes[0], "moved_pct", 60, "前の行が動いた段落（%）", 1), (axes[1], "moved_mean_back", 7, "動いた段落で、何行前まで動いたかの平均（行）", 2)):
        ax.barh(t, [s[key] for s in q], color=BLUE, height=.64, xerr=err(q, key), ecolor=INK, error_kw={"elinewidth": 1}, label="段落全体で決める")
        for a, s in zip(t, q):
            ax.text(s[key + "_hi"] + top * .015, a, show(s[key], un) + ("" if un == 1 else f"（前に{show(s['room_mean'])}）"), va="center", fontsize=9)
        ax.set_xlim(0, top * (1.15 if un == 2 else 1)); ax.set_xlabel(xl)
    axes[0].set_yticks(t); axes[0].set_yticklabels([s["setting"] for s in q], fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, 1.0)); fig.suptitle("前の行が動く段落の割合は、幅と足す場所と段落の長さで変わる", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3108_settings.png", SRC + "書いていない所は幅30字、80語の40語目の後ろに1語足す。20,000本。「前に」は足した所より前にあった元の区切りの数の平均", y=-0.01)


if __name__ == "__main__":
    main()
