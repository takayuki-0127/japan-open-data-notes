"""3109 語を途中で切ってよい決まり（切れ目の前後に2字以上残す）にすると、1行の余りの平均は何字から何字に減るか（行の折り返し）

前から詰める。入らない語は、前に入るだけ入れ、後ろに2字以上残す。前に2字以上入らないときは切らずに次の行へ送る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, lines_of, body, loose, room_sum, ratio_band, gap_band, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, EVEN, SHORT, WIDTH, DATA, RES, ORANGE, GREEN, GRAY, INK)

NO = 3109
KEEP = 2                                                # 切れ目の前後に残す字数
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の段落2万本"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(z) for z in t]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3105）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def wrap_split(L, w=WIDTH, keep=KEEP, mark=0):
    """前から詰める。入らない語は、切れ目の前後に keep 字以上残せるなら切って入るだけ入れる（mark は切れ目に付ける印の字数）。
    行ごとの余りと、その行に入りきらなかった語の長さ［段落×行］（ない行は−1）、行の数"""
    N, n = L.shape; room = np.full((N, n), -1); nxt = np.full((N, n), -1); m = np.zeros(N, int); col = L[:, 0].copy(); r = np.arange(N)
    for i in range(1, n):
        l = L[:, i]; free = w - col - 1; fit = l <= free
        put = np.minimum(free - mark, l - keep); put = np.where(~fit & (put >= keep), put, 0)
        left = np.where(put > 0, free - mark - put, w - col); j = ~fit
        room[r[j], m[j]] = left[j]; nxt[r[j], m[j]] = l[j]
        col = np.where(fit, col + 1 + l, l - put); m = m + j
    room[r, m] = w - col
    return room, nxt, m + 1


def split_long(w=WIDTH, keep=KEEP, share=EVEN):
    """別の作り：とても長い段落での余りの平均。行のどこまで埋まっているかの割合を、1語足すたびに動かして落ち着かせる"""
    p = np.array(share) / sum(share); M = np.zeros((w + 1, w + 1)); cost = np.zeros(w + 1); close = np.zeros(w + 1)
    for col in range(1, w + 1):
        for l in range(1, 13):
            q = p[l - 1]; free = w - col - 1
            if l <= free:
                M[col, col + 1 + l] += q; continue
            put = min(free, l - keep); put = put if put >= keep else 0
            close[col] += q; cost[col] += q * (free - put if put else w - col); M[col, l - put] += q
    s = np.zeros(w + 1); s[1:13] = p
    for _ in range(5000):
        s = s @ M
    return float(s @ cost / (s @ close))


def pieces(l, w=WIDTH, keep=KEEP, split=True):
    """見本の図のための、1本の段落の折り方。行ごとの［語のかけらの長さ］"""
    rows = [[l[0]]]
    for q in l[1:]:
        used = sum(rows[-1]) + len(rows[-1]) - 1; free = w - used - 1
        if q <= free:
            rows[-1].append(q); continue
        put = min(free, q - keep) if split else 0
        if put >= keep:
            rows[-1].append(put); rows.append([q - put])
        else:
            rows.append([q])
    return rows


def compare(L, w=WIDTH, **k):
    """切らないときと切るときの余りの平均・差・行の数・ひどい行など"""
    T = lines_of(L, wrap_front(L, w), w); R, nxt, m = wrap_split(L, w, **k); b = np.arange(R.shape[1]) < m[:, None] - 1; z = body(T)
    a, s = room_sum(T), ((R * b).sum(1), b.sum(1))
    short = b & (nxt < 2 * k.get("keep", KEEP))
    return {"room_whole_words": list(ratio_band(*a)), "room_split": list(ratio_band(*s)), "gap": list(gap_band(*s, *a)),
            "lines_whole_words": list(mean_band(T["m"])), "lines_split": list(mean_band(m)),
            "loose_whole_words_pct": pct(ratio_band(*loose(T, w))), "loose_split_pct": pct(ratio_band(((R > w / 4) & b).sum(1), b.sum(1))),
            "zero_whole_words_pct": pct(ratio_band(((T["room"] == 0) & z).sum(1), z.sum(1))), "zero_split_pct": pct(ratio_band(((R == 0) & b).sum(1), b.sum(1))),
            "largest_split": int(R[b].max()),
            "next_too_short_pct": pct(ratio_band(short.sum(1), b.sum(1))),
            "room_next_too_short": list(ratio_band((R * short).sum(1), short.sum(1))),
            "room_next_long": list(ratio_band((R * (b & ~short)).sum(1), (b & ~short).sum(1)))}, T["room"][z], R[b]


def main():
    out = {"field_check": check_field()}; L, _ = make_field()
    out["main"], ra, rb = compare(L)
    share = [{"room": i, "whole_words_pct": float(100 * np.mean(ra == i)), "split_pct": float(100 * np.mean(rb == i))} for i in range(13)]
    out["room_share"] = share; out["long_paragraph_split"] = {str(w): split_long(w) for w in (20, 30, 40, 60)}
    out["long_paragraph_split_short_words"] = split_long(share=SHORT)
    out["long_paragraph_split_keep"] = {str(k): split_long(keep=k) for k in (1, 2, 3, 4)}
    cases = {"幅30・前後2字（主な場）": out["main"]}
    for w in (20, 40, 60):
        cases[f"幅{w}"] = compare(L, w)[0]
    for k in (1, 3, 4):
        cases[f"前後{k}字以上残す"] = compare(L, keep=k)[0]
    cases["切れ目に印1字"] = compare(L, mark=1)[0]
    for nm, k in (("短い語が多い", dict(share=SHORT)), ("1本40語", dict(words=40)), ("1本160語", dict(words=160))):
        cases[nm] = compare(make_field(**k)[0])[0]
    out["cases"] = cases
    re = [compare(make_field(s)[0])[0] for s in REMAKE]
    out["remake"] = {k: span([r[k][0] for r in re]) for k in ("room_whole_words", "room_split", "gap")}
    write_json(out)
    write_csv(RES / "cases.csv", [{"case": n, **{k2: v2 for k in ("room_whole_words", "room_split", "gap") for k2, v2 in flat(k, c[k]).items()},
                                   "lines_whole_words": c["lines_whole_words"][0], "lines_split": c["lines_split"][0], "largest_split": c["largest_split"]} for n, c in cases.items()])
    write_csv(DATA / "room_share.csv", share)

    # ---- 図1：余りの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); x = np.arange(13); M = out["main"]
    ya, yb = [s["whole_words_pct"] for s in share], [s["split_pct"] for s in share]
    ax.bar(x - .2, ya, .4, color=ORANGE, label=f"語を切らない（平均{show(M['room_whole_words'][0])}字）")
    ax.bar(x + .2, yb, .4, color=GREEN, label=f"前後2字以上残して切る（平均{show(M['room_split'][0])}字）")
    for i in range(4):
        ax.text(i + .2, yb[i] + .8, show(yb[i], 1), ha="center", fontsize=8.5)
    ax.text(0 - .24, ya[0] + .8, show(ya[0], 1), ha="center", fontsize=8.5)
    ax.text(8, 22, "切るときは4字以上が0%（作りどおり）", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xlabel("1行の余り（字）。最後の行は除く"); ax.set_ylabel("行の割合（%）"); ax.set_ylim(0, 72)
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("行の余りの分かれ方（前から詰める、幅30字）")
    save(fig, "a3109_room_share.png", SRC)

    # ---- 図2：見本の段落 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0)); l = L[0].tolist()
    for ax, sp, c, t in ((axes[0], False, ORANGE, "語を切らない"), (axes[1], True, GREEN, "前後2字以上残して切る")):
        rows = pieces(l, split=sp)[:8]
        for i, r in enumerate(rows):
            at = 0
            for q in r:
                ax.barh(i, q, .62, left=at, color=GRAY, edgecolor="white", lw=.6); at += q + 1
            left = WIDTH - (at - 1); ax.barh(i, left, .62, left=at - 1, color=c)
            ax.text(WIDTH + .6, i, f"{left}字", va="center", fontsize=9)
        ax.axvline(WIDTH, color=INK, ls=":", lw=1); ax.invert_yaxis(); ax.set_yticks(range(8)); ax.set_yticklabels([f"{i + 1}行目" for i in range(8)], fontsize=9)
        ax.set_xlim(0, WIDTH + 4); ax.set_xticks([0, 10, 20, 30]); ax.set_xlabel("行の頭からの字数"); ax.set_title(t, fontsize=12)
        ax.bar(0, 0, color=GRAY, label="語"); ax.bar(0, 0, color=c, label="余り")
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16))
    fig.suptitle("1本目の段落の最初の8行（右の数字は余り）", y=1.02, fontsize=13)
    save(fig, "a3109_sample_lines.png", SRC, y=-.08)

    # ---- 図3：置き方を変える ----
    pick = ["前後1字以上残す", "幅30・前後2字（主な場）", "前後3字以上残す", "前後4字以上残す", "切れ目に印1字", "幅20", "幅60", "短い語が多い"]
    fig, ax = plt.subplots(figsize=(8.8, 5.0)); y = np.arange(len(pick))
    for d, k, c, lb in ((-.19, "room_whole_words", ORANGE, "語を切らない"), (.19, "room_split", GREEN, "切る")):
        v = [cases[n][k] for n in pick]; ax.barh(y + d, [z[0] for z in v], .37, color=c, label=lb)
        ax.errorbar([z[0] for z in v], y + d, xerr=[[z[0] - z[1] for z in v], [z[2] - z[0] for z in v]], fmt="none", ecolor=INK, elinewidth=1)
        for i, z in enumerate(v):
            ax.text(z[2] + .05, i + d, show(z[0]), va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(pick, fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 5.4); ax.set_xlabel("1行の余りの平均（字）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1.02, 0)); ax.set_title("残す字数と語の長さで変わる、切ったあとの余り")
    save(fig, "a3109_other_cases.png", SRC)


if __name__ == "__main__":
    main()
