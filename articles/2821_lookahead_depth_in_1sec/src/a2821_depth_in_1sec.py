"""2821 選べる手が5の盤と30の盤とで、1手を1秒で読み切れる深さはそれぞれいくつなのか？（先読みの深さ）

全部読む局面の数（1手目〜d手目に着く局面の合計、式）×1局面の時間（置いた値10µs）が1秒以内のいちばん深い d を出す。
見込みのない枝を捨てて読むときの局面の数は、Boards(2821, 20, b) を深さ2の相手どうしで20手進めた局面で数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(float(x), n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got, _ = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2821）"
BS = (5, 10, 20, 30)


def deepest(b, us=c.US_PER_POS, sec=1):
    """全部読んで sec 秒以内に収まるいちばん深い d（µs の整数で比べる）"""
    d = 0
    while c.full_count(b, d + 1) * us <= sec * 1_000_000:
        d += 1
    return d


def main():
    t0 = time.time(); out = start()
    # ---- 式どおり ----
    rows = []
    for b in BS:
        d = deepest(b); n0, n1 = c.full_count(b, d), c.full_count(b, d + 1)
        rows.append({"choices": b, "deepest": d, "positions": n0, "sec": R(n0 * 10 / 1e6, 5), "use_pct": R(n0 / 1e5 * 100, 3),
                     "next_positions": n1, "next_sec": R(n1 * 10 / 1e6, 5), "us_limit_keep": R(1e6 / n0, 4), "us_limit_next": R(1e6 / n1, 4)})
    out["main"] = rows
    cond = [{"choices": b, **{f"us{u}_sec{s:g}": deepest(b, u, s) for u, s in ((5, 1), (10, 1), (20, 1), (10, 0.1), (10, 10))}} for b in BS]
    out["conditions"] = cond
    steps = [{"choices": b, "deepest": deepest(b), "positions": c.full_count(b, deepest(b))} for b in range(5, 31)]
    out["by_choices"] = steps
    ft = [{"choices": b, "depth": d, "positions": c.full_count(b, d), "sec": R(c.full_count(b, d) / 1e5, 5)} for b in (5, 30) for d in range(1, 9 if b == 5 else 6)]
    # ---- 新しく数える：枝を捨てて読む ----
    pr, each = [], []
    for b, ds in ((5, (7, 8, 9, 10, 11, 12, 13)), (30, (3, 4, 5, 6))):
        bd = c.Boards(2821, 20, b); tk = c.positions(bd, 20, 2)
        for d in ds:
            r = [c.prune_read(bd, i, tk[i], d) for i in range(20)]
            n = np.array([x[2] for x in r])
            same = gap = None                                    # 全部読むときと同じ手か（まとめて計算できる深さだけ）
            if b == 5 or d <= 4:
                q = c.read_moves(bd, tk, d); a = np.array([x[0] for x in r])
                same = int((a == q.argmax(1)).sum()); gap = R((q.max(1) - q[np.arange(20), a]).max(), 6)   # 選んだ手の値の差のいちばん大きいもの
            pr.append({"choices": b, "depth": d, "full": c.full_count(b, d), "mean": R(n.mean(), 2), "median": int(c.q_inv(n, 0.5)), "min": int(n.min()),
                       "max": int(n.max()), "mean_sec": R(n.mean() / 1e5, 5), "max_sec": R(n.max() / 1e5, 5), "within_1sec": int((n <= 100_000).sum()),
                       "first5_mean": R(n[:5].mean(), 2), "first5_max": int(n[:5].max()), "same_pick": same, "max_value_gap": gap})
            each += [{"choices": b, "depth": d, "board": i + 1, "positions": int(v)} for i, v in enumerate(n)]
            print(pr[-1], round(time.time() - t0, 1), flush=True)
    out["prune"] = pr
    dump(out, "a2821_main.json"); wcsv(c.RES / "main.csv", rows); wcsv(c.RES / "conditions.csv", cond); wcsv(c.RES / "prune.csv", pr)
    wcsv(c.DATA / "full_counts.csv", ft); wcsv(c.DATA / "deepest_by_choices.csv", steps); wcsv(c.DATA / "prune_each_board.csv", each)

    # 図1：深さと時間
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for b, col in ((5, c.BLUE), (30, c.ORANGE)):
        f = [r for r in ft if r["choices"] == b]; x = [r["depth"] for r in f]; y = [r["positions"] / 1e5 for r in f]; d = deepest(b)
        ax.plot(x, y, "-", color=col, lw=1.6); ax.plot(x[:d], y[:d], "o", color=col, ms=7, label=f"選べる手が{b}の盤（1秒で深さ{d}まで）")
        ax.plot(x[d:], y[d:], "o", color=col, ms=7, mfc="white")
    ax.axhline(1, color=c.INK, ls="--", lw=1.2); ax.text(1.0, 1.35, "1秒（10万局面）", fontsize=9.5)
    ax.annotate("深さ7：0.97655秒", (7, 0.97655), (7.1, 0.12), fontsize=9.5, color=c.BLUE, arrowprops=dict(arrowstyle="-", color=c.BLUE, lw=0.8))
    ax.annotate("深さ3：0.2793秒", (3, 0.2793), (3.15, 0.045), fontsize=9.5, color=c.ORANGE, arrowprops=dict(arrowstyle="-", color=c.ORANGE, lw=0.8))
    ax.set_yscale("log"); ax.set_xticks(range(1, 9)); ax.set_xlim(0.7, 8.6)
    ax.set_yticks([1e-4, 1e-2, 1, 1e2]); ax.set_yticklabels(["0.0001", "0.01", "1", "100"]); ax.minorticks_off()
    ax.set_xlabel("読む深さ（手）"); ax.set_ylabel("1手にかかる時間（秒、1目もりで100倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("全部読むと、1秒で届くのは深さ7と深さ3")
    c.save(fig, "a2821_depth_vs_sec.png", SRC + "。1局面10µs と置いた式の値。白い丸は1秒を超える深さ")

    # 図2：選べる手の数ごとの深さ
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = [r["choices"] for r in steps]; y = [r["deepest"] for r in steps]
    ax.bar(x, y, color=[c.BLUE if b == 5 else c.ORANGE if b == 30 else c.LIGHT for b in x], width=0.75)
    for a, v in zip(x, y):
        ax.text(a, v + 0.1, str(v), ha="center", fontsize=9)
    ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_ylim(0, 8); ax.set_xlabel("1手で選べる手の数"); ax.set_ylabel("1秒で読み切れる深さ（手）")
    ax.set_title("深さは整数なので、手の数が増えると段になって落ちる")
    c.save(fig, "a2821_depth_by_choices.png", SRC + "。1局面10µs、全部読むときの式の値")

    # 図3：枝を捨てたとき（盤ごと）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[7, 4]))
    for ax, b, col in ((axes[0], 5, c.BLUE), (axes[1], 30, c.ORANGE)):
        p = [r for r in pr if r["choices"] == b]
        for r in p:
            v = [e["positions"] / 1e5 for e in each if e["choices"] == b and e["depth"] == r["depth"]]
            ax.plot(np.full(20, r["depth"]) + np.linspace(-0.18, 0.18, 20), v, "o", ms=3.5, color=col, alpha=0.45, label="局面ごと（20局面）" if r is p[0] else None)
            ax.plot([r["depth"] - 0.3, r["depth"] + 0.3], [r["mean"] / 1e5] * 2, color=c.INK, lw=2, label="平均" if r is p[0] else None)
        ax.axhline(1, color=c.INK, ls="--", lw=1.1); ax.set_xticks([r["depth"] for r in p]); ax.set_xlabel("読む深さ（手）")
        ax.set_yscale("log"); ax.set_title(f"選べる手が{b}の盤", fontsize=12)
    axes[0].set_yticks([0.01, 0.1, 1]); axes[0].set_yticklabels(["0.01", "0.1", "1"]); axes[0].minorticks_off(); axes[1].minorticks_off()
    axes[0].set_ylabel("1手にかかる時間（秒、1目もりで10倍）"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].text(6.7, 1.15, "1秒", fontsize=9.5)
    fig.suptitle("見込みのない枝を捨てると深く読めるが、局面ごとに時間が振れる", y=1.01)
    c.save(fig, "a2821_prune_by_depth.png", SRC + "。1局面10µs、20手進めた局面")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
