"""3804 曲線8本＋直線4本をでたらめにつないでいくとき、残りの部品をうまく選べばまだ輪にできる割合は、6本目・8本目・10本目で何%ずつに下がるのか？（模型の線路）

先頭の部品の並びが、輪になる並べ順のどれかの始まりと同じかを、並べる順の全部で見る。ほかの箱でも数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (orders, is_loop, walk, outline, still_possible, shuffled, q_inv, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    BASIC, BOTH, CURVE_DEG, STRAIGHT, SHUFFLES, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

NO = 3804
SRC = f"出典：作成者が置いた架空の模型の線路（記事{NO}）。並べ方を全部数えた値"
BOXES = (("主な場（曲線8本＋直線4本）", BASIC, 45), ("直線を2本にする", (8, 0, 2, 0), 45), ("直線を6本にする", (8, 0, 6, 0), 45), ("直線を8本にする", (8, 0, 8, 0), 45),
         ("右の曲線も入れる（左10・右2・直線4）", BOTH, 45), ("30度の曲線12本＋直線4本", (12, 0, 4, 0), 30), ("60度の曲線6本＋直線4本", (6, 0, 4, 0), 60))


def text(one):
    """並べ方を、左・右・直の字にする"""
    return "".join("左右直半"[k] for k in one)


def dec(x, n=4):
    """図の字：四捨五入"""
    v = round_half_up(x, n)
    return str(int(v)) if v == int(v) else f"{v:.{n}f}".rstrip("0")


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def track(ax, one, lw=5, tick=.13, deg=CURVE_DEG, marks=False):
    """線路の絵：左の曲線は青、右の曲線は紫、直線はだいだい。つなぎ目に短い線を入れる"""
    q, who = outline(one, deg); p, h = walk(one, deg); p, h = p[0], np.radians(deg) * h[0]
    for i, k in enumerate(one):
        j = np.nonzero(who == i)[0]; e = q[j[0]:j[-1] + 2]
        ax.plot(e[:, 0], e[:, 1], color=(BLUE, PURPLE, ORANGE)[k], lw=lw, solid_capstyle="butt", zorder=2)
    for (x, y), a in zip(p, h):
        ax.plot([x - tick * np.sin(a), x + tick * np.sin(a)], [y + tick * np.cos(a), y - tick * np.cos(a)], color=INK, lw=.9, zorder=3)
    if marks:
        ax.plot(*p[-1], "o", color=INK, ms=8, zorder=4); ax.plot(*p[0], "o", color="white", mec=INK, mew=1.6, ms=8, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")


def same_scale(fig, axs, top=.86):
    """どの絵も同じ縮め方にそろえ、枠の真ん中に置く"""
    axs = [a for a in np.ravel(axs) if a.lines]; half = 1.08 * max(max(a.dataLim.width, a.dataLim.height) for a in axs) / 2
    for a in axs:
        x, y = (a.dataLim.x0 + a.dataLim.x1) / 2, (a.dataLim.y0 + a.dataLim.y1) / 2; a.set_xlim(x - half, x + half); a.set_ylim(y - half, y + half)
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=top, wspace=.05, hspace=.2)


def key(fig, y, right=False, marks=False):
    """線路の絵の凡例"""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, lw=5, label="曲線（左へ）")] + ([Line2D([], [], color=PURPLE, lw=5, label="曲線（右へ）")] if right else []) + [Line2D([], [], color=ORANGE, lw=5, label="直線")]
    if marks:
        hs += [Line2D([], [], ls="", marker="o", color="white", mec=INK, mew=1.6, ms=8, label="最初の端"), Line2D([], [], ls="", marker="o", color=INK, ms=8, label="最後の端")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=10, bbox_to_anchor=(.5, y))


def box(counts, deg=CURVE_DEG, straight=STRAIGHT):
    """箱の並べる順の全部と、輪になるか"""
    o = orders(counts); return o, is_loop(o, deg, straight)


def lost_at(o, l):
    """何本目をつないだ所で、もう輪にできなくなったか（輪になる順は0）"""
    m = o.shape[1]; w = 4 ** np.arange(m - 1, -1, -1, dtype=np.int64); at = np.zeros(len(o), int)
    for k in range(1, m + 1):
        h = o[:, :k] @ w[:k]; at[~np.isin(h, h[l]) & (at == 0)] = k
    return at


def try_all(o, k):
    """確かめ：先頭の k 本ごとに、残りの部品の並べ方を全部ためして、輪になるものがあるかを見る。返り値：始まりごとの、ある／ない と、その始まりの順の数"""
    head, cnt = np.unique(o[:, :k], axis=0, return_counts=True); ok = []
    for h in head:
        rest = orders(tuple(int(b - (h == i).sum()) for i, b in enumerate(BASIC))) if k < o.shape[1] else np.zeros((1, 0), np.int8)
        ok.append(bool(is_loop(np.hstack([np.repeat(h[None], len(rest), axis=0), rest])).any()))
    return np.array(ok), cnt


def main():
    o, l = box(BASIC); m = o.shape[1]; pct = still_possible(o, l); at = lost_at(o, l); lost = at[at > 0]
    chk = [try_all(o, k) for k in range(1, m + 1)]
    steps = [{"laid": k, "still_possible_pct": pct[k - 1], "still_possible_orders": int(round(pct[k - 1] / 100 * len(o))), "kinds_of_starts": len(ok), "live_starts": int(ok.sum()), "live_starts_pct": 100 * float(ok.mean()),
              "loop_pct_if_still_possible": 100 * int(l.sum()) / (pct[k - 1] / 100 * len(o)), "lost_here_orders": int((at == k).sum()), "lost_here_pct_of_not_loops": 100 * float((lost == k).mean())} for k, (ok, _) in enumerate(chk, 1)]
    boxes = []
    for name, c, d in BOXES:
        q, z = box(c, d); v = still_possible(q, z); a = lost_at(q, z); a = a[a > 0]; n = q.shape[1]
        boxes.append({"box": name, "pieces": n, "orders": len(q), "loops": int(z.sum()), "by_laid": v, "lost_median": q_inv(a, .5), "lost_mean": float(a.mean())})
    even = [{"box": b["box"], "pieces": b["pieces"], **{f"pct_at_{int(100 * f)}": b["by_laid"][int(b["pieces"] * f) - 1] for f in (.25, .5, .75, 1.)}} for b in boxes if b["pieces"] % 4 == 0]
    first = shuffled(BASIC, SHUFFLES, np.random.default_rng([FIELD_SEED, 0]))[0]; fa = int(at[(o == first).all(1)][0])
    dump({"main": {"at_6": pct[5], "at_8": pct[7], "at_10": pct[9], "loops": int(l.sum()), "not_loops": len(lost), "lost_mode": int(np.bincount(lost).argmax()), "lost_median": q_inv(lost, .5), "lost_mean": float(lost.mean())},
          "steps": steps, "try_all_same": all(bool(np.isclose(100 * c[ok].sum() / len(o), pct[k])) for k, (ok, c) in enumerate(chk)),
          "straight_length_same": all(still_possible(o, is_loop(o, CURVE_DEG, s)) == pct for s in (.7, 1.2)), "boxes": boxes, "same_progress": even, "example": {"order": text(first), "lost_at": fa}})
    wcsv(RES / "by_laid.csv", steps); wcsv(RES / "same_progress.csv", even)
    wcsv(RES / "other_boxes.csv", [{"box": b["box"], "pieces": b["pieces"], "laid": k + 1, "still_possible_pct": v} for b in boxes for k, v in enumerate(b["by_laid"])])
    wcsv(DATA / "lost_at_by_order.csv", [{"no": i + 1, "order": text(x), "loop": int(l[i]), "lost_at": int(at[i]) if at[i] else ""} for i, x in enumerate(o)])

    # ---- 図1：本数ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.3)); x = np.arange(1, m + 1); ax.bar(x, pct, color=[BLUE if k in (6, 8, 10) else LIGHT for k in x], width=.7)
    for k, v in zip(x, pct):
        ax.text(k, v + 1.5, dec(v), ha="center", fontsize=8.5, fontweight="bold" if k in (6, 8, 10) else None)
    ax.set_xticks(x); ax.set_ylim(0, 110); ax.set_xlabel("つないだ本数（全部で12本）"); ax.set_ylabel("まだ輪にできる割合（%）"); ax.set_title("残りをうまく選べばまだ輪にできる割合（曲線8本＋直線4本の495通り）", fontsize=12)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="6本目・8本目・10本目"), plt.Rectangle((0, 0), 1, 1, color=LIGHT, label="ほかの本数")], frameon=False); save(fig, f"a{NO}_by_laid.png", SRC)

    # ---- 図2：手遅れになった並べ順の途中 ----
    live = o[l & (o[:, 0] == first[0])]; same = (live[:, :fa - 1] == first[:fa - 1]).all(1); good = live[same][0]
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 4))
    for ax, q, t in ((axs[0], first[:fa - 1], f"{fa - 1}本目まで：まだ輪にできる"), (axs[1], first[:fa], f"{fa}本目に{'直線' if first[fa - 1] == 2 else '曲線'}：もう輪にできない"), (axs[2], good, f"{fa}本目に{'直線' if good[fa - 1] == 2 else '曲線'}を選び、うまく続けた輪")):
        track(ax, q, marks=len(q) < m); ax.set_title(t, fontsize=11)
    same_scale(fig, axs); key(fig, -.07, marks=True); fig.suptitle("でたらめに並べた1回目の、途中までの形", y=1.03); save(fig, f"a{NO}_example.png", SRC + "（でたらめな1回目は乱数の種 3801）", y=-.08)

    # ---- 図3：進み具合をそろえる ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); mk = {0: "o", 3: "s", 4: "^", 5: "D"}
    for i, b in enumerate(boxes):
        if i in mk:
            n = b["pieces"]; ax.plot(100 * np.arange(1, n + 1) / n, b["by_laid"], color=BLUE if i == 0 else GRAY, marker=mk[i], ms=6, lw=2.2 if i == 0 else 1.3, mfc=None if i in (0, 3) else "white", ls="-" if i in (0, 3) else "--" if i == 4 else ":", label=f"{b['box']}・全部で{n}本", zorder=3 if i == 0 else 2)
    ax.set_ylim(0, 105); ax.set_xlim(0, 102); ax.set_xlabel("進み具合（つないだ本数÷全部の本数、%）"); ax.set_ylabel("まだ輪にできる割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("進み具合でそろえて、箱を比べる", fontsize=12); save(fig, f"a{NO}_same_progress.png", SRC)


if __name__ == "__main__":
    main()
