"""記事3896：一筆で描けない図を、行ける所まで描いては次の画を始めるとき、画数が最少の何倍になるかを数える。
奇数の点から始める人と、どこからでも始める人を比べる。置き方は1つずつ流し、終わるごとにメモリを空ける。"""
import csv, gc, json
from common import *

SRC = "作成者が置いた架空の図（記事3896。乱数の種 3896）"
B34, B44, T34 = grid_board(3, 4), grid_board(4, 4), grid_board(3, 4, "triangle")
MAIN = [("12点14線", B34, 14, 200), ("16点20線", B44, 20, 20)]
OTHER = [("12点13線", B34, 13, 100), ("12点14線", B34, 14, 200), ("12点16線", B34, 16, 4000), ("16点18線", B44, 18, 3), ("斜めも引ける12点14線", T34, 14, 1)]


def r4(x):
    return round_half_up(x, 4)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1      # 読み直して、全行の列の数が同じかを見る


def check_field():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def go_on(board, figs, rng, odd_first, rule="random"):
    """行ける所まで描いては次の画を始める。画数と、奇数でない点から始めた画の数を返す。
    odd_first なら、奇数の点が残るあいだは奇数の点から（なくなったら線の残る点のどこからでも）始める"""
    rest = figs.copy(); c = np.zeros(len(figs), int); even = np.zeros(len(figs), int); live = np.arange(len(figs))
    while len(live):
        d = degrees(board, rest[live]); ok = d > 0; o = d % 2 == 1
        if odd_first:
            ok = np.where(o.any(axis=1)[:, None], o, ok)
        nth = np.floor(rng.random(len(live)) * ok.sum(axis=1)).astype(int); st = (np.cumsum(ok, axis=1) > nth[:, None]).argmax(axis=1)
        even[live] += ~o[np.arange(len(live)), st]; rest[live] = trace_random(board, rest[live], st, rng, rule); c[live] += 1; live = live[rest[live] > 0]
    return c, even


def summary(c, need, count, rounds):
    """count 枚の図を rounds 回ずつ。平均の幅は、図ごとの回の散らばりから出す（図は全部並べたので、図の選び方の散らばりはない）"""
    g = c.reshape(rounds, count).astype(float); h = 1.96 * np.sqrt((g.var(axis=0, ddof=1) / rounds).sum()) / count if rounds > 1 else None; m = need.mean()
    return {"strokes_mean": r4(c.mean()), "strokes_plus_minus": r4(h), "times": r4(c.mean() / m), "times_low": r4((c.mean() - h) / m), "times_high": r4((c.mean() + h) / m),
            "times_by_run": r4((c / need).mean()), "fewest_pct": r4(100 * (c == need).mean()),
            "extra_pct": {str(e): r4(100 * (c - need == e).mean()) for e in range(int((c - need).max()) + 1)}, "max_strokes": int(c.max())}


def sample_routes(fig, rng, odd_first):
    """見本を描くために、画ごとの道をたどる"""
    rest, routes = int(fig), []
    while rest:
        d = degrees(B34, [rest])[0]; can = np.nonzero(d % 2 == 1)[0] if odd_first and (d % 2).any() else np.nonzero(d > 0)[0]
        v = int(rng.choice(can)); path = []; start = v
        while True:
            go = [(int(i), int(w)) for i, w in zip(B34.slot[v], B34.goal[v]) if i >= 0 and rest >> int(i) & 1]
            if not go:
                break
            i, w = go[int(rng.integers(len(go)))]; path.append(i); rest ^= 1 << i; v = w
        routes.append((start, path))
    return routes


def main():
    out = {"field_check": check_field(), "main": {}}; dist, by_need = [], []
    for name, b, k, R in MAIN:
        f = all_figures(b, k); f = f[strokes_needed(b, f) > 1]; F = np.tile(f, R); need = strokes_needed(b, F); res = {"figures": len(f), "runs": len(F), "fewest_mean": r4(need.mean())}; rm = []
        for q in range(6):
            rng = np.random.default_rng([3896, 1] if q == 0 else [389600 + q, 1]); (x, ex), (y, ey) = go_on(b, F, rng, True), go_on(b, F, rng, False)
            assert (x - need == ex).all() and (y - need == ey).all()      # 最少より増えた画の数＝奇数でない点から始めた画の数
            sx, sy = summary(x, need, len(f), R), summary(y, need, len(f), R)
            if q == 0:
                res["from_odd"], res["from_anywhere"] = sx, sy; res["runs_anywhere_fewer_than_odd_pct"] = r4(100 * (y < x).mean()); res["runs_equal_pct"] = r4(100 * (y == x).mean())
                gx, gy = x.reshape(R, -1).mean(axis=0), y.reshape(R, -1).mean(axis=0)
                res["figures_where_odd_is_not_fewer"] = int((gx >= gy).sum())
                res["times_per_figure_anywhere"] = [r4((gy / need[:len(f)]).min()), r4((gy / need[:len(f)]).max())]; res["times_per_figure_odd"] = [r4((gx / need[:len(f)]).min()), r4((gx / need[:len(f)]).max())]
                for who, c in (("奇数の点から", x), ("どこからでも", y)):
                    dist += [{"figure": name, "start": who, "extra_strokes": e, "runs": int((c - need == e).sum())} for e in range(int((c - need).max()) + 1)]
                for m in np.unique(need):
                    z = need == m; by_need.append({"figure": name, "fewest": int(m), "figures": int(z.sum() // R), "from_odd": r4(x[z].mean()), "from_anywhere": r4(y[z].mean()), "times_odd": r4(x[z].mean() / m), "times_anywhere": r4(y[z].mean() / m)})
            else:
                rm.append((sx, sy))
            print(name, q, sx["strokes_mean"], sx["times"], sy["strokes_mean"], sy["times"], flush=True)
        for i, w in enumerate(("from_odd", "from_anywhere")):
            res[w]["remake"] = {k2: [min(r[i][k2] for r in rm), max(r[i][k2] for r in rm)] for k2 in ("strokes_mean", "times", "times_by_run", "fewest_pct")}
        rng = np.random.default_rng([3896, 2]); x, y = go_on(b, F, rng, True, "later")[0], go_on(b, F, rng, False, "later")[0]
        res["dead_ends_later"] = {"from_odd": summary(x, need, len(f), R), "from_anywhere": summary(y, need, len(f), R)}
        print(name, "後回し", res["dead_ends_later"]["from_odd"]["times"], res["dead_ends_later"]["from_anywhere"]["times"], flush=True)
        out["main"][name] = res; del F, need, x, y; gc.collect()
    out["by_fewest"] = by_need
    # ---- 図を変える。1回流し、一筆で描ける図も入れた値と、除いた値の両方を出す ----
    other = []
    for name, b, k, R in OTHER:
        f = all_figures(b, k); F = np.tile(f, R); step = len(F) // 200_000 if len(F) > 300_000 else 1; F = F[::step]; need = strokes_needed(b, F)
        rng = np.random.default_rng([3896, 1]); x, y = go_on(b, F, rng, True)[0], go_on(b, F, rng, False)[0]; row = {"figure": name, "figures": len(f), "every": step, "runs": len(F)}
        for key, z in (("with_one_stroke", need > 0), ("without_one_stroke", need > 1)):
            row |= {f"runs_{key}": int(z.sum()), f"fewest_{key}": r4(need[z].mean()), f"times_odd_{key}": r4(x[z].mean() / need[z].mean()), f"times_anywhere_{key}": r4(y[z].mean() / need[z].mean())}
        other.append(row); print(row, flush=True); del F, need, x, y, f; gc.collect()
    out["other_figures"] = other
    write_csv(RES / "other_figures.csv", other); write_csv(RES / "by_fewest.csv", by_need); write_csv(DATA / "extra_strokes.csv", dist)

    # ---- 図1：見本 ----
    f = all_figures(B34, 14); pic = int(f[strokes_needed(B34, f) == 3].min()); rng = np.random.default_rng([3896, 3]); tries = 0
    while True:
        tries += 1; a, c = sample_routes(pic, rng, True), sample_routes(pic, rng, False)
        if len(a) == 3 and len(c) == 4:
            break
    out["sample_figure"] = {"number": pic, "tries": tries}
    json.dump(out, open(RES / "a3896_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    odd = odd_points(B34, [pic])[0]; fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, routes, col, tt in ((axes[0], a, ORANGE, "奇数の点から始める人：3画"), (axes[1], c, BLUE, "どこからでも始める人：4画")):
        for n, (st, path) in enumerate(routes):
            for i in path:
                p, q = (B34.xy[v] for v in B34.lines[i]); ax.plot(*zip(p, q), color=col, lw=2.2, zorder=1)
                ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, str(n + 1), ha="center", va="center", fontsize=11, color=INK, zorder=4, bbox=dict(boxstyle="circle,pad=.18", fc="white", ec=col))
        for v, (x, y) in enumerate(B34.xy):
            ax.scatter(x, y, s=130 if odd[v] else 30, color=INK, zorder=3)
        ax.set_title(tt + "\n始めの点：" + "・".join(f"{n + 1}画目は{'奇数' if o else 'ほか'}" for n, o in enumerate(start_kinds(pic, routes))), fontsize=11)
        ax.set_aspect("equal"); ax.axis("off"); ax.margins(.08)
    fig.suptitle("同じ図の描き方の例（線の数字＝何画目か、大きい丸＝始めに奇数の点）", y=1.02); fig.tight_layout()
    save(fig, "a3896_sample_drawing.png", SRC + "。3画で描ける、番号のいちばん若い図。3画と4画に分かれた、はじめの回を選んだ")
    # ---- 図2：画数と倍 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4)); x = np.arange(2); M = [out["main"][n[0]] for n in MAIN]
    for ax, key, tt, yl in ((axes[0], "strokes_mean", "画数の平均", "画数"), (axes[1], "times", "最少の何倍か（平均どうしの比）", "倍")):
        for dx, w, c, l in ((-.2, "from_odd", ORANGE, "奇数の点から始める人"), (.2, "from_anywhere", BLUE, "どこからでも始める人")):
            v = [m[w][key] for m in M]; ax.bar(x + dx, v, .38, color=c, label=l)
            for i, q in enumerate(v):
                ax.text(i + dx, q + (.08 if key == "strokes_mean" else .02), f"{round_half_up(q, 2):.2f}", ha="center", fontsize=10)
        for i, m in enumerate(M):
            t = m["fewest_mean"] if key == "strokes_mean" else 1; ax.plot([i - .42, i + .42], [t, t], color=INK, ls="--", lw=1.5, label="最少" if i == 0 else None)
        ax.set_xticks(x); ax.set_xticklabels([f"{n[0]}\n（一筆を除く{m['figures']:,}枚）" for n, m in zip(MAIN, M)]); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 8.2 if key == "strokes_mean" else 2); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3896_strokes_and_times.png", SRC + "。12点は200回ずつ、16点は20回ずつ")
    # ---- 図3：余分の内訳 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
    for ax, (name, *_), m in zip(axes, MAIN, M):
        for dx, w, c, l in ((-.2, "from_odd", ORANGE, "奇数の点から始める人"), (.2, "from_anywhere", BLUE, "どこからでも始める人")):
            for e in range(6):
                v = m[w]["extra_pct"].get(str(e), 0); ax.bar(e + dx, v, .38, color=c, label=l if e == 0 else None)
                if v > 0:
                    ax.text(e + dx, v + 1.2, f"{round_half_up(v, 1):.1f}" if v >= .05 else "<0.1", ha="center", fontsize=8)
        ax.set_title(name, fontsize=12); ax.set_xticks(range(6)); ax.set_xticklabels(["最少"] + [f"+{e}画" for e in range(1, 6)]); ax.set_ylim(0, 108); ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("回の割合（%）"); fig.suptitle("最少より何画多くなったか", y=1.0); fig.tight_layout(); save(fig, "a3896_extra_strokes.png", SRC + "。+6画以上は、どちらの図でも0.3%に届かないので略した")


def start_kinds(fig, routes):
    """画ごとに、始めた点がその時点で奇数の点だったか"""
    rest, out = int(fig), []
    for st, path in routes:
        out.append(bool(degrees(B34, [rest])[0][st] % 2)); rest ^= sum(1 << i for i in path)
    return out


if __name__ == "__main__":
    main()
