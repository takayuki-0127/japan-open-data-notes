"""2827 調べた局面を覚えておき、別の順の手で同じ局面に着いたときに読み直さないと、深さ5で調べる局面の数は何割減るのか？（先読みの深さ）

b＝20 の盤（種2827）を深さ2の相手どうしで20手進めた局面から、違う局面（面も点差も同じものを1つと数える）を数える。
"""
import json
import time
from math import comb, factorial
import numpy as np
import matplotlib.pyplot as plt
from common import (Boards, positions, layers, prune_read, full_count, field_check, FIELD_EXPECTED, B_COUNT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT, GREEN)

NO = 2827
SRC = "出典：作成者が置いた架空の盤のゲーム（乱数の種 2827）"


def distinct(bd, i, taken, d):
    """深さ d まで、手ごとの違う局面（盤の面と点差の組）の数"""
    lay, child, _ = layers(bd.b, d)
    keys, out = np.array([0]), []
    for k in range(d):
        s = keys // 1000
        df = keys % 1000 - 500 if k else np.zeros(1, int)
        nk = []
        for j in range(bd.b):
            gain = bd.pt[i, j, taken[j] + lay[k][s, j]].astype(int) * (1 if k % 2 == 0 else -1)
            nk.append(child[k][s, j] * 1000 + df + gain + 500)
        keys = np.unique(np.concatenate(nk))
        out.append(len(keys))
    return out


def board_only(b, d):
    """面だけで同じとみなすときの違う面の数（式）"""
    return sum(comb(b + k - 1, k) for k in range(1, d + 1))


def order_factor(d):
    """5手とも別の列のとき、自分の手どうし・相手の手どうしを入れかえた順の数（式）"""
    return factorial((d + 1) // 2) * factorial(d // 2)


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, per, plies = [], [], None
    for name, b, t in (("主", B_COUNT, 20), ("始まりの局面", B_COUNT, 0), ("1手で選べる手10", 10, 20)):
        bd = Boards(NO, 20, b)
        tk = positions(bd, t, 2) if t else np.zeros((20, b), np.int64)
        for d in (3, 4, 5):
            n = 10 if (d == 5 and b == B_COUNT) else 20
            c = np.array([distinct(bd, i, tk[i], d) for i in range(n)])
            tot, f, bo = c.sum(1), full_count(b, d), board_only(b, d)
            assert bo == sum(len(x) for x in layers(b, d)[0][1:])
            rows.append({"name": name, "b": b, "moves_done": t, "depth": d, "n": n, "full": f, "distinct_mean": float(tot.mean()),
                         "distinct_min": int(tot.min()), "distinct_max": int(tot.max()), "cut_wari": float(10 * (1 - tot.mean() / f)),
                         "cut_wari_min": float(10 * (1 - tot.max() / f)), "cut_wari_max": float(10 * (1 - tot.min() / f)),
                         "order_factor": order_factor(d), "order_cut_wari": float(10 * (1 - 1 / order_factor(d))),
                         "board_only": bo, "board_only_cut_wari": float(10 * (1 - bo / f))})
            if name == "主":
                per += [{"board": i + 1, "depth": d, "distinct": int(v)} for i, v in enumerate(tot)]
                if d == 5:
                    plies = [{"ply": k + 1, "full": b ** (k + 1), "distinct_mean": float(c[:, k].mean()),
                              "cut_wari": float(10 * (1 - c[:, k].mean() / b ** (k + 1))), "board_only": comb(b + k, k + 1)} for k in range(5)]
        print(name, round(time.time() - t0, 1), flush=True)
    out["distinct"], out["by_ply_depth5"] = rows, plies

    bd = Boards(NO, 20, B_COUNT); tk = positions(bd, 20, 2)
    pr = []
    for d in (4, 5):
        a = [prune_read(bd, i, tk[i], d) for i in range(20)]
        m = [prune_read(bd, i, tk[i], d, memory=True) for i in range(20)]
        ca, cm = np.mean([x[2] for x in a]), np.mean([x[2] for x in m])
        pr.append({"depth": d, "n": 20, "full": full_count(B_COUNT, d), "prune_mean": float(ca), "prune_memory_mean": float(cm),
                   "cut_wari": float(10 * (1 - cm / ca)), "same_pick": sum(x[0] == y[0] for x, y in zip(a, m)),
                   "max_value_gap": float(max(abs(x[1] - y[1]) for x, y in zip(a, m)))})
        if d == 5:
            pc = [{"board": i + 1, "prune": x[2], "prune_memory": y[2]} for i, (x, y) in enumerate(zip(a, m))]
    out["prune"] = pr
    with open(RES / "a2827_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "distinct.csv", rows); wcsv(RES / "prune.csv", pr); wcsv(RES / "by_ply.csv", plies)
    wcsv(DATA / "distinct_by_board.csv", per); wcsv(DATA / "prune_by_board.csv", pc)

    r5 = next(r for r in rows if r["name"] == "主" and r["depth"] == 5)
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    lab = ["全部読む（式）", "同じ局面を読み直さない\n（面と点差が同じ）", "面だけで同じとみなす\n（式）"]
    v = [r5["full"], r5["distinct_mean"], r5["board_only"]]
    ax.barh([2, 1, 0], v, color=[GRAY, BLUE, LIGHT], height=0.55)
    ax.text(v[0] * 1.01, 2, f"{v[0]:,}", va="center", fontsize=9.5)
    ax.text(v[1] + v[0] * 0.01, 1, f"{v[1]:,.1f}（{r5['cut_wari']:.4f}割減）", va="center", fontsize=9.5)
    ax.text(v[2] + v[0] * 0.01, 0, f"{v[2]:,}（{r5['board_only_cut_wari']:.4f}割減）", va="center", fontsize=9.5)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(lab, fontsize=9.5); ax.set_xlim(0, v[0] * 1.17)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda z, _: f"{z / 1e4:,.0f}万")); ax.set_xlabel("深さ5で調べる局面の数（1〜5手目の合計）")
    ax.set_title("同じ局面を読み直さないと、9割あまり減る")
    save(fig, "a2827_depth5_count.png", SRC + "。1手で選べる手20、10局面の平均", y=-0.03)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    mr = [r for r in rows if r["name"] == "主"]
    for k, (key, col, lb) in enumerate((("cut_wari", BLUE, "数えた減り（面と点差が同じ）"), ("order_cut_wari", ORANGE, "式：手の順の入れかえだけの減り"))):
        yy = [r[key] for r in mr]
        ax.bar(x + (k - 0.5) * 0.36, yy, width=0.34, color=col, label=lb)
        for xi, vv in zip(x, yy):
            ax.text(xi + (k - 0.5) * 0.36, vv + 0.12, f"{vv:.2f}割", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"深さ{r['depth']}" for r in mr]); ax.set_ylim(0, 12); ax.set_ylabel("調べる局面の減り（割）")
    ax.set_yticks(range(0, 11, 2)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("減りのほとんどは、手の順の入れかえで説明できる")
    save(fig, "a2827_order_swap.png", SRC + "。式は、どの手も別の列を取るときの値")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    p5 = pr[1]
    v = [p5["prune_mean"], p5["prune_memory_mean"]]
    ax.bar([0, 1], v, color=[GRAY, GREEN], width=0.5)
    for i, vv in enumerate(v):
        ax.text(i, vv + 200, f"{vv:,.2f}" + (f"\n（{p5['cut_wari']:.4f}割減）" if i else ""), ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["見込みのない枝を捨てる", "それに加えて\n調べた面を覚えておく"]); ax.set_ylim(0, v[0] * 1.15)
    ax.set_ylabel("深さ5で調べる局面の数（20局面の平均）"); ax.set_title("枝を捨てる読みに足すと、減りは6割弱")
    save(fig, "a2827_with_prune.png", SRC + "。どちらも選ぶ手は20局面とも同じ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
