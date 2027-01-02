"""4093 注いでいる間も葉から色が出続けるとき、5杯へ順に注ぐのに10秒かけるのと40秒かけるのとでは、最後の杯は最初の杯の何倍ずつの濃さなのか？（注ぎ分けの濃さ）

葉から色が出続ける急須を、決めた秒数で注ぎ切る。主の場と、湯が減ると色も出にくい場の2つを、いつも並べて出す。
主な値は積分で出し、乱数を使わない。手元のぶれと、注ぐ速さが途中で変わる注ぎ方は、確かめとして足す。
"""
import csv, json
from common import *

NO = 4093
SRC = f"出典：作成者が置いた架空の急須（記事{NO}。葉に残る色は90秒で約37%に減ると置いた）"
SECS = (5, 10, 20, 30, 40, 60)
PLACES = (("main", "主の場", False), ("shrink", "湯が減ると色も出にくい場", True))


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、20万回は [記事番号, 2]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def checked_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def last_first(t, **k):
    x = leaf_cups(t, **k)
    return float(x[-1] / x[0])


def spread(t, order, **k):
    x = leaf_cups(t, order=order, **k)
    return float(x.max() / x.min())


class Flow:
    """注いだ割合 v までに出た色の合計を、細かい目盛りの上で積んでおく。注ぐ速さが途中で変わる場合と、手元がぶれる場合に使う。
    speed は (割合の区切り, 速さ) の列。注ぎ切る秒は times のまま変えない"""

    def __init__(self, times, wait=WAIT_S, steep=STEEP_S, shrink=False, speed=((1.0, 1.0),)):
        ends = [s[0] for s in speed]
        node = np.unique(np.concatenate([np.linspace(0, 1, 8001), 1 - np.geomspace(1, 1e-9, 4001), ends]))
        lo, hi = node[:-1], node[1:]; h = hi - lo
        rel = np.array([1 / speed[int(np.searchsorted(ends, m))][1] for m in (lo + hi) / 2])   # 1割合あたりの秒（比）
        per = rel * times / (rel * h).sum()
        left = 1 - (lo + hi) / 2 if shrink else np.ones(len(h))
        gone = np.concatenate([[0], np.cumsum(per * h * left)]) / steep
        l0 = math.exp(-wait / steep); gx, gw = np.polynomial.legendre.leggauss(6)
        c = np.empty(len(node)); y = np.empty(len(node)); c[0] = 1 - l0; y[0] = 0.0
        up = np.zeros(len(h)); area = np.zeros(len(h))
        for x, w in zip(gx, gw):
            u = lo + h * (x + 1) / 2
            part = (lambda a, b: (b - a) * (1 - (a + b) / 2))(lo, u) if shrink else u - lo
            out = l0 / steep * per * np.exp(-(gone[:-1] + per * part / steep)) * w / 2 * h
            up += out if shrink else out / (1 - u); area += out * (hi - u) * (1 if shrink else 1 / (1 - u))
        c[1:] = c[0] + np.cumsum(up); y[1:] = np.cumsum(c[:-1] * h + area)
        self.v, self.c, self.y = node, c, y

    def upto(self, v):
        return np.interp(v, self.v, self.y)

    def ratio(self, e):
        q = np.diff(e, axis=1, prepend=0.0); d = np.diff(self.upto(e), axis=1, prepend=0.0) / q
        return d[:, -1] / d[:, 0]


def step_by_step(times, dt, wait=WAIT_S, steep=STEEP_S, shrink=False, cups=CUPS):
    """照らし合わせ用の別の作り：dt 秒ずつ、葉から色を出し、急須を混ぜ、杯へ注ぐ"""
    leaf, water, color = 1.0, 1.0, 0.0
    for _ in range(int(round(wait / dt))):
        d = leaf * (1 - math.exp(-dt / steep)); leaf -= d; color += d
    n = int(round(times / dt)); got = [0.0] * cups
    for i in range(n):
        d = leaf * (1 - math.exp(-dt / steep * (water if shrink else 1))); leaf -= d
        color += d / 2; o = color / (n - i) if i < n - 1 else color
        color += d / 2
        if i == n - 1:
            o = color
        got[i * cups // n] += o; color -= o; water -= 1 / n
    return got[-1] / got[0]


def main():
    out = {"field_check": checked_field()}
    # 1. 主な値：最後の杯÷最初の杯（2つの場）
    grid = []
    kinds = [("30秒待つ（主）", {}), ("10秒待つ", dict(wait=10)), ("60秒待つ", dict(wait=60)), ("120秒待つ", dict(wait=120)),
             ("180秒待つ", dict(wait=180)), ("色の出る速さ2倍", dict(steep=45)), ("色の出る速さ半分", dict(steep=180)),
             ("3杯", dict(cups=3)), ("10杯", dict(cups=10))]
    for key, name, shrink in PLACES:
        out[key] = {}
        for label, k in kinds:
            r = [last_first(t, shrink=shrink, **k) for t in SECS]
            out[key][label] = dict(zip(SECS, r)); grid.append([name, label] + r)
    wcsv(RES / "last_over_first.csv", ["place", "setting"] + [f"sec_{t}" for t in SECS], grid)
    out["longer_always_wider"] = all(all(a < b for a, b in zip(r[2:], r[3:])) for r in grid)
    # 2. 杯ごとの濃さ
    cups = {(key, t): leaf_cups(t, shrink=s) for key, _, s in PLACES for t in (10, 40)}
    out["cups"] = {f"{k}_{t}": v for (k, t), v in cups.items()}
    wcsv(DATA / "cup_by_cup.csv", ["place", "sec", "cup", "dark"],
         [[k, t, i + 1, v[i]] for (k, t), v in cups.items() for i in range(CUPS)])
    # 3. 分けて注ぐ
    orders = [("くり返し1回", repeat_order(1)), ("くり返し2回", repeat_order(2)), ("くり返し4回", repeat_order(4)),
              ("折り返し2回", turn_order(2)), ("折り返し4回", turn_order(4))]
    out["orders"] = {n: {f"{k}_{t}": spread(t, o, shrink=s) for k, _, s in PLACES for t in (10, 40)} for n, o in orders}
    wcsv(RES / "orders.csv", ["order", "main_10s", "main_40s", "shrink_10s", "shrink_40s"], [[n] + list(v.values()) for n, v in out["orders"].items()])
    # 4. 濃さの形を置いた場の、順に1回（比べ）
    out["shapes_once"] = {s: float(plain(repeat_order(1), shape=s)[-1] / plain(repeat_order(1), shape=s)[0]) for s in SHAPES}
    # 5. 注ぐ速さが途中で変わる（注ぎ切る秒は同じ）
    speeds = [("一定（主）", ((1.0, 1.0),)), ("後ろ半分は半分の速さ", ((.5, 1.0), (1.0, .5))), ("後ろ半分は4分の1の速さ", ((.5, 1.0), (1.0, .25))),
              ("最後の1杯だけ4分の1の速さ", ((.8, 1.0), (1.0, .25))), ("後ろ半分は2倍の速さ", ((.5, 1.0), (1.0, 2.0)))]
    even = np.linspace(.2, 1, 5)[None]; out["speed"] = {}
    flows = {}
    for n, sp in speeds:
        out["speed"][n] = {}
        for k, _, s in PLACES:
            for t in (10, 40):
                f = Flow(t, shrink=s, speed=sp); out["speed"][n][f"{k}_{t}"] = float(f.ratio(even)[0])
                if n == speeds[0][0]:
                    flows[k, t] = f
    wcsv(RES / "speed.csv", ["speed", "main_10s", "main_40s", "shrink_10s", "shrink_40s"], [[n] + list(v.values()) for n, v in out["speed"].items()])
    out["grid_vs_integral_max"] = "%.1e" % max(abs(flows[k, t].ratio(even)[0] - last_first(t, shrink=s)) for k, _, s in PLACES for t in (10, 40))
    # 6. 手元のぶれ（1回の量が1割・2割ぶれる）
    out["hand"] = {}; rows = []
    for err in (.1, .2):
        for k, _, s in PLACES:
            for t in (10, 40):
                def one(seed=None):
                    return flows[k, t].ratio(edges(draw(gen(1, seed)), np.full(CUPS, .2), err))
                x = one(); redo = [float(np.nanmean(one(q))) for q in range(1, 6)]
                out["hand"][f"{k}_{t}_err{round(err * 100)}"] = d = {
                    "mean": float(np.nanmean(x)), "half": float(half_width(x[~np.isnan(x)])), "redo": [min(redo), max(redo)],
                    "q10_50_90": [float(v) for v in np.nanquantile(x, (.1, .5, .9))], "empty_last_cup_runs": int(np.isnan(x).sum())}
                rows.append([k, t, err, d["mean"], d["half"]] + d["redo"] + d["q10_50_90"])
                if err == .1:
                    flows[k, t, "x"] = x
    wcsv(RES / "hand_error.csv", ["place", "sec", "err", "mean", "half_width_95", "redo_min", "redo_max", "q10", "q50", "q90"], rows)
    out["hand_40s_wider_than_10s_percent"] = {k: float((flows[k, 40, "x"] > flows[k, 10, "x"]).mean() * 100) for k, _, _ in PLACES}
    # 7. 刻む作りとの照らし合わせ
    out["step_check"] = {f"{k}_{t}": {"integral": last_first(t, shrink=s), **{f"dt_{dt}": step_by_step(t, dt, shrink=s) for dt in (.1, .05, .025)}}
                         for k, _, s in PLACES for t in (10, 40)}
    out["step_check"] = {k: {a: round_half_up(b, 5) for a, b in v.items()} for k, v in out["step_check"].items()}
    # 待つ秒を細かく動かす
    waits = np.arange(10, 181, 2); lines = {(k, t): [last_first(t, wait=float(w), shrink=s) for w in waits] for k, _, s in PLACES for t in (10, 40)}
    wcsv(DATA / "by_wait.csv", ["wait_s", "main_10s", "main_40s", "shrink_10s", "shrink_40s"], [[int(w)] + [lines[q][i] for q in lines] for i, w in enumerate(waits)])
    step = tidy({k: v for k, v in out.items() if k != "step_check"}); step["step_check"] = out["step_check"]
    (RES / "a4093_main.json").write_text(json.dumps(step, ensure_ascii=False, indent=1))

    # 図1：杯ごとの濃さ
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for a, (k, name, _) in zip(ax, PLACES):
        for j, (t, col) in enumerate(((10, LIGHT), (40, BLUE))):
            x = cups[k, t]; b = a.bar(np.arange(5) + (j - .5) * .38, x, .36, color=col, label=f"{t}秒で注ぎ切る（最後÷最初 {round_half_up(x[-1] / x[0], 2):.2f}倍）")
            for i in (0, 4):
                a.text(i + (j - .5) * .38, x[i] + .012, f"{round_half_up(x[i], 2):.2f}", ha="center", fontsize=9, color=INK)
        a.set_xticks(range(5), [f"杯{i + 1}" for i in range(5)]); a.set_title(name); a.legend(frameon=False, fontsize=9.5, loc="upper left"); a.set_ylim(0, 1.13)
    ax[0].set_ylabel("杯の濃さ（葉の色が全部出たときを1とする）")
    fig.suptitle("葉から色が出続ける急須を、5杯へ順に注いだ濃さ（30秒待ってから）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a4093_cup_by_cup.png", SRC)
    # 図2：注ぐ秒
    ts = np.arange(1, 61); fig, a = plt.subplots(figsize=(8.6, 4.8))
    for (k, name, s), ls in zip(PLACES, ("-", "--")):
        y = [last_first(float(t), shrink=s) for t in ts]; a.plot(ts, y, ls, color=BROWN, lw=2.2)
        a.text(60.8, y[-1], name if not s else "湯が減ると色も\n出にくい場", va="center", fontsize=10, color=INK)
        for t, col in ((10, LIGHT), (40, BLUE)):
            v = last_first(t, shrink=s); a.plot([t], [v], "o", ms=9, color=col, mec=INK, mew=.8)
            a.annotate(f"{round_half_up(v, 2):.2f}倍", (t, v), xytext=(6, -15), textcoords="offset points", fontsize=10, color=INK)
    a.axhline(1, color=INK, lw=.8, ls=":"); a.set_xlim(0, 74); a.set_xticks(range(0, 61, 10)); a.set_ylim(.9, 3.5)
    a.set_xlabel("5杯に注ぎ切るまでの秒"); a.set_ylabel("最後の杯÷最初の杯（倍）")
    a.set_title("長くかけるほど最後の杯が濃くなるが、大きさは置き方しだい（30秒待ってから）", fontsize=12)
    save(fig, "a4093_by_seconds.png", SRC)
    # 図3：待つ秒
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for a, (k, name, _) in zip(ax, PLACES):
        for t, col in ((10, LIGHT), (40, BLUE)):
            a.plot(waits, lines[k, t], color=col, lw=2.8, label=f"{t}秒で注ぎ切る")
        a.axvline(30, color=INK, lw=.8, ls=":"); a.text(32, 6.6, "30秒（主な値）", fontsize=9, color=INK)
        a.axhline(1, color=INK, lw=.8, ls=":"); a.set_title(name); a.set_xlabel("注ぎ始めるまでに待つ秒"); a.set_xlim(10, 180); a.set_ylim(.8, 7); a.set_xticks((10, 30, 60, 90, 120, 150, 180))
    ax[0].set_ylabel("最後の杯÷最初の杯（倍）"); ax[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .9))
    fig.suptitle("待つ秒を変えると、同じ10秒・40秒でも倍率が大きく動く（横軸は10秒から）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a4093_by_wait.png", SRC)


if __name__ == "__main__":
    main()
