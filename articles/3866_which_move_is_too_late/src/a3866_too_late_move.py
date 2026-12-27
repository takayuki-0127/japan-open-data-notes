"""3866 角を空けた盤ででたらめに3手・5手・7手進めたとき、まだ1個だけにできる盤にいる割合は何%ずつで、手遅れになるのは何手目がいちばん多いのか？（跳び越して抜く駒）

割合は全部の局面の数え上げ。分母は始めた遊びの全部（途中で止まった遊びも入れる）。
くり返して遊ぶのは、数え上げとの照らし合わせ（種3866）、作り直し5通り（種386601〜386605）、図1の例だけ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (triangle, STARTS, FIELD_EXPECTED, field_check, rounded, route_table, left_table, after, turning_point, pegs, can_jump,
                    weights, draw_board, save, RES, DATA, BLUE, GRAY, INK, ORANGE, GREEN, PURPLE)

SRC = "出典：作成者が置いた架空の盤（記事3866）。"
RULES = {"even": "でたらめ（手から選ぶ）", "piece": "でたらめ（駒から選ぶ）", "most": "手の多い手", "least": "手の少ない手", "centre": "真ん中に近い穴へ"}
COL = dict(zip(STARTS, (BLUE, ORANGE, GREEN, PURPLE)))
PLAYS = 100_000


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow(["" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def by_move(bd, start, so, rule="even"):
    """1手目から13手目まで：手遅れになった割合、まだ解ける割合、その手の前にまだ解ける回だけで割った割合（どれも%）"""
    t = np.zeros(13); a = turning_point(bd, start, so, rule); t[:len(a)] = a
    left = 1 - np.cumsum(t); left[left < 1e-9] = 0; before = np.r_[1, left[:-1]]
    return t * 100, left * 100, before * 100, np.divide(t, before, out=np.zeros(13), where=before > 0) * 100


def after_late(bd, start, so):
    """手遅れになった手ごとに、そのあと動けた手の数の平均と、残る駒の数の割合"""
    v = left_table(bd); k = np.arange(bd.n + 1); rows = []
    for n, (s, p) in enumerate(after(bd, start), 1):
        m = so[s]; s, p = s[m], p[m]; ok = can_jump(bd, s); live = ok.any(1); s, p, ok = s[live], p[live], ok[live]
        if not len(s):
            break
        w = ok / ok.sum(1, keepdims=True); i, j = np.nonzero(w); t = s[i] ^ bd.look[j]; q = p[i] * w[i, j]; late = ~so[t]
        if q[late].sum() == 0:
            continue
        d = (q[late][:, None] * v[t[late]]).sum(0); z = d.sum()
        rows.append({"late_move": n, "share_pct": float(z * 100), "pegs_at_that_time": int(pegs(t[late][:1])[0]), "pegs_at_end_mean": float(d @ k / z),
                     "jumps_after_mean": float(pegs(t[late][:1])[0] - d @ k / z), **{f"end_{x}_pct": float(d[x] / z * 100) for x in range(2, 9)}})
    return rows


def watch(bd, start, so, seed, size=2_000, plays=PLAYS):
    """くり返して遊び、手遅れになったのが何手目か（解けた回は0）を返す。乱数の引き方は共通の場と同じ"""
    rng = np.random.default_rng(seed); out = []; first = []
    for x in range(0, plays, size):
        s = np.full(size, start); late = np.zeros(size, np.int64); n = 0; path = [s.copy()]
        while True:
            ok = can_jump(bd, s); live = np.flatnonzero(ok.any(1))
            if not len(live):
                break
            n += 1; u = rng.random(size)[live]; w = np.cumsum(weights(bd, s[live], ok[live], "even"), 1)
            s[live] ^= bd.look[(w <= (u * w[:, -1])[:, None]).sum(1)]; late[(late == 0) & ~so[s]] = n; path.append(s.copy())
        out.append(late)
        if x == 0:
            first = np.array(path)
    return np.concatenate(out), first


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); so = route_table(bd)[:, 1] > 0; st = {n: bd.start(h) for n, h in STARTS.items()}
    rows = []; summary = []
    for r, rn in RULES.items():
        for n, s in st.items():
            t, left, before, risk = by_move(bd, s, so, r)
            rows += [{"rule": rn, "start": n, "move": k + 1, "still_before_pct": float(before[k]), "too_late_at_move_pct": float(t[k]),
                      "still_after_pct": float(left[k]), "risk_of_still_pct": float(risk[k]) if before[k] > 0 else None} for k in range(13)]
            summary.append({"rule": rn, "start": n, "after3_pct": float(left[2]), "after5_pct": float(left[4]), "after7_pct": float(left[6]),
                            "most_common_move": int(t.argmax()) + 1, "most_common_pct": float(t.max()), "riskiest_move": int(risk.argmax()) + 1, "riskiest_pct": float(risk.max()),
                            "mean_move_of_late": float(t @ np.arange(1, 14) / t.sum()), "solved_pct": float(left[-1])})
    out["by_move_corner"] = [r for r in rows if r["rule"] == RULES["even"] and r["start"] == "角"]
    out["summary"] = summary
    late = {n: after_late(bd, s, so) for n, s in st.items()}
    out["after_late_corner"] = late["角"]
    out["after_late_mean_jumps"] = {n: float(sum(r["share_pct"] * r["jumps_after_mean"] for r in v) / sum(r["share_pct"] for r in v)) for n, v in late.items()}
    # 手遅れになった手で、そのまま動けなくなった割合（手遅れになった遊びのうち）
    stop = tot = 0.0
    for s, p in after(bd, st["角"]):
        m = so[s]; s, p = s[m], p[m]; ok = can_jump(bd, s); live = ok.any(1); s, p, ok = s[live], p[live], ok[live]
        if not len(s):
            break
        w = ok / ok.sum(1, keepdims=True); i, j = np.nonzero(w); t = s[i] ^ bd.look[j]; q = p[i] * w[i, j]; b = ~so[t]
        tot += q[b].sum(); stop += q[b][~can_jump(bd, t[b]).any(1)].sum()
    out["late_and_stopped_at_once_pct"] = float(stop / tot * 100)
    # くり返して遊ぶ
    checks = []; first = None
    for sd in [3866] + [386600 + i for i in range(1, 6)]:
        x, path = watch(bd, st["角"], so, [sd, 0]); c = np.bincount(x, minlength=14); h = c[1:] / np.maximum(PLAYS - np.r_[0, np.cumsum(c[1:])[:-1]], 1) * 100
        if first is None:
            first = (x, path)
        checks.append({"seed": sd, "plays": PLAYS, "after3_pct": float(100 - c[1:4].sum() / PLAYS * 100), "after5_pct": float(100 - c[1:6].sum() / PLAYS * 100),
                       "after7_pct": float(100 - c[1:8].sum() / PLAYS * 100), "move3_pct": float(c[3] / PLAYS * 100), "most_common_move": int(c[1:].argmax()) + 1,
                       **{f"risk_move{k}_pct": float(h[k - 1]) for k in (3, 4, 5, 6, 7, 8, 9)}})
    out["plays"] = checks
    # 図1の例：3手目に手遅れになった最初の回
    ex = int(np.flatnonzero(first[0][:2000] == 3)[0]); path = first[1][:, ex]; end = int(path[-1]); n_end = int(pegs(path[:1])[0] - pegs(path[-1:])[0])
    out["example"] = {"play_number": ex + 1, "boards": [int(b) for b in path[:n_end + 1]], "left_at_end": int(pegs(path[-1:])[0]), "jumps": n_end}
    json.dump(out, open(RES / "a3866_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_move.csv", rows); wcsv(RES / "summary.csv", summary); wcsv(RES / "plays.csv", checks)
    wcsv(RES / "after_late.csv", [{"start": n, **r} for n, v in late.items() for r in v])
    wcsv(DATA / "boards_reached_corner.csv", [{"jumps": n, "boards": len(s), "solvable_boards": int(so[s].sum()), "games_reaching_pct": float(p.sum() * 100),
                                             "still_solvable_games_pct": float(p[so[s]].sum() * 100)} for n, (s, p) in enumerate(after(bd, st["角"]))])

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
    for ax, s, t in zip(axes, (path[0], path[2], path[3], end), ("始め（角の穴0が空き）", "2手のあと\nまだ1個だけにできる", "3手のあと\nもう1個だけにできない", f"{n_end}手で止まり、\n{out['example']['left_at_end']}個残った")):
        draw_board(ax, bd, int(s), number=True); ax.set_title(t, fontsize=11)
    fig.suptitle(f"3手目で手遅れになっても、そのあと{n_end - 3}手動けた回", y=1.0); fig.subplots_adjust(top=0.72, bottom=0.02, left=0.02, right=0.98, wspace=0.08)
    save(fig, "a3866_example.png", SRC + f"でたらめに遊んだ中で、3手目に手遅れになった最初の回（{ex + 1}回目。乱数の種 3866）。黒い丸＝駒、白い丸＝空いた穴")
    c = out["by_move_corner"]; x = np.arange(1, 14); fig, ax = plt.subplots(figsize=(9, 4.8))
    y = [r["too_late_at_move_pct"] for r in c]; ax.bar(x, y, color=BLUE, width=0.62, label="始めた遊びの全部で割る（どの手で手遅れになったか）")
    ax.plot(x[:12], [r["risk_of_still_pct"] for r in c][:12], color=BLUE, ls="--", marker="o", ms=5, mfc="white", label="その手の前にまだ解ける回だけで割る（その手の危なさ）")
    for a, b in zip(x, y):
        if b > 0:
            ax.text(a, b - (3.4 if a == 3 else 1.8) if b > 4 else b + 0.6, f"{b:.1f}", ha="center", fontsize=8.5, color="white" if b > 4 else INK)
    ax.set_xticks(x); ax.set_xlabel("何手目か"); ax.set_ylabel("割合（%）"); ax.set_ylim(0, 66); ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("いちばん多いのは3手目。けれども、解ける回が受ける危なさは7〜9手目が高い")
    save(fig, "a3866_two_denominators.png", SRC + "角の穴を空け、でたらめに動かす。全部の局面の数え上げ。1・2手目と13手目は0%")
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for (n, col), mk in zip(COL.items(), "osD^"):
        r = [z["still_after_pct"] for z in rows if z["rule"] == RULES["even"] and z["start"] == n]
        ax.plot(range(14), [100] + r, color=col, marker=mk, ms=5, label=n)
    ax.set_xticks(range(14)); ax.set_ylim(0, 105); ax.set_xlabel("進めた手の数（手）"); ax.set_ylabel("まだ1個だけにできる割合（%）"); ax.legend(title="始めに空けた穴", frameon=False)
    ax.set_title("望みの残る割合の下がり方は、始めに空ける穴で違う")
    save(fig, "a3866_still_by_start.png", SRC + "でたらめに動かす。始めた遊びの全部が分母。全部の局面の数え上げ")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
