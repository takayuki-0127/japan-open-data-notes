"""3868 1個だけ残す解き方のうち、最後の駒が始めに空けた穴に戻るのは、始めの空き方4通りで何%ずつなのか？（跳び越して抜く駒）

解き方の数は全部の局面の数え上げ（跳ぶ順まで分けて数える）。くり返して遊ぶのは照らし合わせだけ（種3868）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (triangle, STARTS, FIELD_EXPECTED, field_check, rounded, route_table, last_table, pegs, can_jump, play, draw_board, save, RES, DATA,
                    BLUE, GRAY, INK, ORANGE, GREEN, PURPLE)

SRC = "出典：作成者が置いた架空の盤（記事3868）。"
COL = dict(zip(STARTS, (BLUE, ORANGE, GREEN, PURPLE)))
RULES = {"even": "でたらめ（手から選ぶ）", "piece": "でたらめ（駒から選ぶ）", "most": "手の多い手"}
PLAYS = 200_000


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow(["" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def one_by_one(bd, start, so):
    """別の数え方：解き方を1本ずつたどり、最後の穴ごとに数える"""
    mv = list(zip(bd.look.tolist(), bd.need.tolist())); n = [0] * bd.n

    def go(s):
        if s & (s - 1) == 0:
            n[s.bit_length() - 1] += 1; return
        for look, need in mv:
            if s & look == need and so[s ^ look]:
                go(s ^ look)
    go(start)
    return n


def by_jump_set(bd, start, so):
    """使う跳び方の集まりが同じなら、順が違っても1つと数えた、最後の穴ごとの数"""
    now = {(start, 0)}
    for _ in range(int(pegs([start])[0]) - 1):
        now = {(s ^ int(bd.look[j]), m + (1 << 4 * int(j))) for s, m in now for j in np.flatnonzero(can_jump(bd, [s])[0]) if so[s ^ int(bd.look[j])]}
    n = [0] * bd.n
    for s, _ in now:
        n[s.bit_length() - 1] += 1
    return n


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); so = (route_table(bd)[:, 1] > 0).tolist(); st = {n: bd.start(h) for n, h in STARTS.items()}
    colour = np.array([(r + c) % 3 for r, c in bd.holes]); routes = last_table(bd); tabs = {r: last_table(bd, r) for r in RULES}
    rows, holes = [], []
    for name, h in STARTS.items():
        s = st[name]; w = routes[s]; one = one_by_one(bd, s, so); sets = by_jump_set(bd, s, so)
        e = play(bd, np.full(PLAYS, s), [3868, h]); last = e[pegs(e) == 1]; back = int((last == 1 << h).sum()); p = back / len(last); err = 1.96 * np.sqrt(p * (1 - p) / len(last)) * 100
        v = {r: t[s] for r, t in tabs.items()}
        rows.append({"start": name, "hole": h, "routes": int(w.sum()), "routes_back": int(w[h]), "back_pct": float(w[h] / w.sum() * 100), "same_one_by_one": one == w.astype(int).tolist(),
                     "jump_sets": sum(sets), "jump_sets_back": sets[h], "jump_sets_back_pct": sets[h] / sum(sets) * 100,
                     "even_back_of_solved_pct": float(v["even"][h] / v["even"].sum() * 100), "even_solved_pct": float(v["even"].sum() * 100), "even_back_of_all_pct": float(v["even"][h] * 100),
                     "piece_back_of_solved_pct": float(v["piece"][h] / v["piece"].sum() * 100), "most_solved_pct": float(v["most"].sum() * 100),
                     "most_back_of_solved_pct": float(v["most"][h] / v["most"].sum() * 100) if v["most"].sum() > 0 else None,
                     "played": PLAYS, "played_solved": len(last), "played_back": back, "played_back_pct": p * 100, "played_back_low95_pct": max(p * 100 - err, 0.0), "played_back_high95_pct": p * 100 + err})
        for x in range(bd.n):
            holes.append({"start": name, "last_hole": x, "same_colour": int(colour[x] == colour[h]), "routes": int(w[x]), "routes_pct": float(w[x] / w.sum() * 100), "jump_sets": sets[x],
                          "even_pct_of_solved": float(v["even"][x] / v["even"].sum() * 100), "played": int((last == 1 << x).sum())})
    out["main"] = rows
    out["outside_colour_routes"] = sum(r["routes"] for r in holes if not r["same_colour"])
    out["same_colour_holes"] = {n: np.flatnonzero(colour == colour[h]).tolist() for n, h in STARTS.items()}
    out["ending_holes"] = {n: [r["last_hole"] for r in holes if r["start"] == n and r["routes"]] for n in STARTS}
    # 15の穴を1つずつ空けたとき、全部の解き方を合わせた割合
    a = np.array([routes[bd.start(h)] for h in range(15)]); out["all15"] = {"routes": int(a.sum()), "back": int(np.trace(a)), "back_pct": float(np.trace(a) / a.sum() * 100),
                                                                          "mean_of_15_pct": float((np.diag(a) / a.sum(1)).mean() * 100)}
    # 1辺4・6の盤（始めに空けた穴ごと）
    b = triangle(4); q = last_table(b); out["side4"] = [{"hole": h, "routes": int(q[b.start(h)].sum()), "back": int(q[b.start(h), h])} for h in range(b.n)]
    json.dump(out, open(RES / "a3868_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "back_home.csv", rows); wcsv(RES / "last_hole.csv", holes)
    wcsv(DATA / "last_hole_15_starts.csv", [{"empty_hole": h, **{f"last{x}": int(a[h, x]) for x in range(15)}} for h in range(15)])

    # 図1：どこに残るか
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7)); fig.subplots_adjust(top=0.76, bottom=0.02, left=0.01, right=0.99, wspace=0.05)
    xy = [(c - r / 2, -r * np.sqrt(3) / 2) for r, c in bd.holes]
    for ax, (name, h) in zip(axes, STARTS.items()):
        z = [r for r in holes if r["start"] == name]
        for r, (x, y) in zip(z, xy):
            on = r["routes"] > 0
            ax.scatter([x], [y], s=860 if r["same_colour"] else 170, color=COL[name] if on else "white", edgecolor=INK if r["same_colour"] else GRAY, lw=2.6 if r["last_hole"] == h else 1.0 if r["same_colour"] else 0.8, zorder=2)
            t = f"{r['last_hole']}\n{format(round(r['routes_pct'], 1), 'g')}%" if r["same_colour"] else str(r["last_hole"])
            ax.text(x, y, t, ha="center", va="center", fontsize=6.8 if r["same_colour"] else 7, color="white" if on else INK if r["same_colour"] else GRAY, zorder=3)
        ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.16); q = [r for r in rows if r["start"] == name][0]
        ax.set_title(f"{name}（穴{h}）を空ける\n戻るのは{'0' if q['back_pct'] == 0 else format(q['back_pct'], '.2f')}%", fontsize=11)
    fig.suptitle("最後の駒が残る穴。大きい丸＝塗り分けで残れる5つの穴、塗った丸＝実際に残った穴、太い縁＝始めに空けた穴", y=1.0, fontsize=11)
    save(fig, "a3868_where_last.png", SRC + "割合は、1個だけ残す解き方（跳ぶ順まで分けた道）の全部が分母")
    # 図2：重みの違い
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(4); w = 0.38
    for i, r in enumerate(rows):
        c = COL[r["start"]]
        ax.bar(i - w / 2, r["back_pct"], w, color=c); ax.bar(i + w / 2, r["even_back_of_solved_pct"], w, color="white", edgecolor=c, hatch="///")
        for d, v in ((-w / 2, r["back_pct"]), (w / 2, r["even_back_of_solved_pct"])):
            ax.text(i + d, v + 1.5, f"{v:.1f}", ha="center", fontsize=9.5)
    ax.bar([0], [0], color=GRAY, label="解き方を1本ずつ同じ重みで割る"); ax.bar([0], [0], color="white", edgecolor=GRAY, hatch="///", label="でたらめに動かして、解けた回だけで割る")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n（穴{h}）" for n, h in STARTS.items()]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("最後の駒が始めの穴に戻る割合（%）")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_title("割り方を変えると、角では下がり、辺の真ん中では上がる")
    save(fig, "a3868_weights.png", SRC + "全部の局面の数え上げ")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
