"""記事4164：長さを20〜40cmからでたらめに選んだ4・5・6個の振り子が、初めて9割以上そろうまでの秒を数える"""
import csv, json
from common import *

base = lengths_for()


def pct(hit):
    """当てはまる列の割合（%）"""
    return 100 * float(np.mean(hit))


def nice(x, nd=4):
    """json に書く形（四捨五入）"""
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd) if np.isfinite(x) else None
    return x


def write_csv(path, head, rows, nd=4):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r, nd) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def pair_sync(per, t):
    """別の作り：2個ずつの進み具合の差だけから、時刻 t のそろい具合を出す"""
    n = per.shape[1]; i, j = np.triu_indices(n, 1); f = 1 / per
    c = np.cos(2 * np.pi * (f[:, i] - f[:, j]) * t).sum(1)
    return np.sqrt(np.maximum(n + 2 * c, 0)) / n


def pair_best(per, center=TARGET, half=WINDOW, step=.05):
    return np.max([pair_sync(per, t) for t in times_around(center, half, step)], 0)


def formula(sd, phase=None):
    """式：進み具合（周）のぶれ sd から、ちょうどの時刻の、そろい具合の二乗の平均の平方根。phase はぶれなしの進み具合"""
    w = np.exp(-(2 * np.pi * np.asarray(sd)) ** 2 / 2); z = w * np.exp(2j * np.pi * (0 if phase is None else phase))
    return float(np.sqrt((len(w) + abs(z.sum()) ** 2 - (w ** 2).sum()) / len(w) ** 2))


OUT = {}
check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
SOURCE = "出典：作成者が置いた架空のデータ（記事4164）。長さは20〜40cmからでたらめ、1つの個数につき2,000回"
RUNS = 2000
NS = (4, 5, 6)
CAP = 3600.


def wait(per, line=LINE, first=10., dt=.1, cap=CAP):
    """first 秒から dt 秒おきに見て、初めて line 以上そろう時刻（cap 秒までに無ければ無限大）"""
    n = len(per); out = np.full(n, np.inf); alive = np.arange(n); m = 500; i = 0
    while len(alive) and first + dt * i <= cap:
        tab = sync_table(per[alive], first + dt * i, dt, m); hit = tab >= line; got = hit.any(1)
        out[alive[got]] = first + dt * (i + hit[got].argmax(1)); alive = alive[~got]; i += m
    out[out > cap + 1e-9] = np.inf
    return out


def draw(rng, k, n, lo=.2, hi=.4):
    return rng.uniform(lo, hi, (n, k))


def q(w, p):
    return float(np.quantile(w, p, method="inverted_cdf"))


def tell(w):
    return {"mid": float(np.median(w)), "low10": q(w, .1), "high10": q(w, .9), "none_20min_pct": pct(w > 1200), "none_60min_pct": pct(np.isinf(w))}


rng = scene_rng(4164); L = {k: draw(rng, k, RUNS) for k in NS}
w = {k: wait(period(L[k])) for k in NS}
OUT["main"] = {f"{k}個": tell(w[k]) for k in NS}
re = {k: [] for k in NS}
for r in range(1, 6):
    rng = scene_rng(4164, r)
    for k in NS: re[k].append(float(np.median(wait(period(draw(rng, k, RUNS))))))
OUT["remake_mid_range"] = {f"{k}個": [min(re[k]), max(re[k])] for k in NS}
big = {k: wait(period(draw(np.random.default_rng([4164, 9]), k, 10000))) for k in NS}
OUT["more_runs_10000"] = {f"{k}個": tell(big[k]) for k in NS}
boot = np.random.default_rng([4164, 3]); OUT["more_runs_mid_range95"] = {}
for k in NS:
    b = [np.median(boot.choice(big[k], 10000)) for _ in range(400)]; OUT["more_runs_mid_range95"][f"{k}個"] = [q(b, .025), q(b, .975)]
OUT["ratio_mid_10000"] = [OUT["more_runs_10000"][f"{k + 1}個"]["mid"] / OUT["more_runs_10000"][f"{k}個"]["mid"] for k in (4, 5)]
OUT["other_counts"] = {"3個": tell(wait(period(draw(scene_rng(4164), 3, 1000)))), "7個（300回）": tell(wait(period(draw(scene_rng(4164), 7, 300))))}

# 線の置き方（同じ2,000回。線が高いほど短い間しか越えないので、0.95 は0.05秒おき）
LINES = (.8, .85, .9, .95); by = {}
for line in LINES:
    for k in NS: by[line, k] = tell(w[k] if line == LINE else wait(period(L[k]), line=line, dt=.05 if line == .95 else .1))
write_csv(RES / "by_line.csv", ["line"] + [f"{c}_{k}" for k in NS for c in ("mid_s", "low10_s", "high10_s", "none_60min_pct")],
          [[line, *sum([[by[line, k][c] for c in ("mid", "low10", "high10", "none_60min_pct")] for k in NS], [])] for line in LINES])
OUT["by_line_mid"] = {str(line): [by[line, k]["mid"] for k in NS] for line in LINES}
OUT["by_line_none_60min_pct"] = {str(line): [by[line, k]["none_60min_pct"] for k in NS] for line in LINES}

# ほかの決まり
rules = [["主な場", *[w_["mid"] for w_ in OUT["main"].values()]]]
for s in (5., 20.): rules.append([f"始めの{s:g}秒を除く", *[tell(wait(period(L[k]), first=s))["mid"] for k in NS]])
for lo, hi in ((.25, .35), (.28, .32), (.1, .5)):
    rules.append([f"長さを{lo * 100:g}〜{hi * 100:g}cmから選ぶ", *[tell(wait(period(draw(scene_rng(4164), k, RUNS, lo, hi))))["mid"] for k in NS]])
row = ["いちばん近い2個の差が2mm以内の回だけ"]; row2 = ["いちばん近い2個の差が10mmより大きい回だけ"]; cnt = []
for k in NS:
    near = np.diff(np.sort(L[k], 1)).min(1); row.append(float(np.median(w[k][near <= .002]))); row2.append(float(np.median(w[k][near > .01]))); cnt += [int((near <= .002).sum()), int((near > .01).sum())]
rules += [row, row2]; OUT["near_pair_runs"] = cnt
write_csv(RES / "by_rule.csv", ["rule", "mid_s_4", "mid_s_5", "mid_s_6"], rules); OUT["by_rule"] = {r[0]: r[1:] for r in rules}

# そろっている長さ（初めて越えてから、0.9を下回るまで。0.01秒おき）
OUT["stay_over_line_s_mid"] = {}; stay_mean = {}
for k in NS:
    ok = np.isfinite(w[k]); tab = np.concatenate([sync_table(period(L[k][[i]]), w[k][i] - .1, .01, 400) for i in np.flatnonzero(ok)]); hit = tab >= LINE
    a = hit.argmax(1); stay = np.array([(~h[s:]).argmax() * .01 for h, s in zip(hit, a)]); OUT["stay_over_line_s_mid"][f"{k}個"] = float(np.median(stay)); stay_mean[k] = stay.mean()
# でたらめな向きが、たまたま0.9以上になる割合
OUT["random_over_line_pct"] = {}
for k in NS:
    ph = scene_rng(4164).random((4_000_000 // k, k)); OUT["random_over_line_pct"][f"{k}個"] = pct(np.abs(np.exp(2j * np.pi * ph).mean(1)) >= LINE)

# 近い見込み：そろった状態が「平均の続く秒÷でたらめにそろう割合」の間隔で、でたらめな時刻に来るとみたときの真ん中の値
OUT["stay_over_line_s_mean"] = {f"{k}個": stay_mean[k] for k in NS}
OUT["near_formula_mid"] = {f"{k}個": 10 + np.log(2) * stay_mean[k] / (OUT["random_over_line_pct"][f"{k}個"] / 100) for k in NS}

# 刻み（同じ2,000回）
OUT["step_mid"] = {str(d): [tell(w[k] if d == .1 else wait(period(L[k]), dt=d))["mid"] for k in NS] for d in (.1, .05, .025)}
# 打ち切りを伸ばす
lim = wait(period(L[6]), cap=7200.); OUT["cap_120min_6個"] = tell(lim); OUT["none_120min_pct_6個"] = pct(np.isinf(lim))


# 別の作り：2個ずつの差だけから、1刻みずつ見て、そろった回から抜いていく
def other_wait(per, dt=.1, first=10.):
    out = np.full(len(per), np.inf); alive = np.arange(len(per)); i = 0; n = per.shape[1]; a, b = np.triu_indices(n, 1); f = 1 / per; d = 2 * np.pi * (f[:, a] - f[:, b]); need = ((LINE * n) ** 2 - n) / 2
    while len(alive) and first + dt * i <= CAP:
        t = first + dt * (i + np.arange(200)); s = np.zeros((len(alive), 200))
        for j in range(d.shape[1]): s += np.cos(d[alive, j][:, None] * t)
        hit = s >= need; got = hit.any(1); out[alive[got]] = t[hit[got].argmax(1)]; alive = alive[~got]; i += 200
    return out


OUT["other_way"] = {}
for k in NS:
    same = other_wait(period(L[k][:1000])); g = np.random.Generator(np.random.MT19937(416400 + k))
    fin = np.isfinite(same) & np.isfinite(w[k][:1000])
    OUT["other_way"][f"{k}個"] = {"same_1000_runs_equal": int(((np.abs(np.where(fin, same, 0) - np.where(fin, w[k][:1000], 0)) < 1e-6) & (np.isfinite(same) == np.isfinite(w[k][:1000]))).sum()),
                                 "new_5000_runs_mid": float(np.median(other_wait(period(g.uniform(.2, .4, (5000, k))))))}

# 図1：待つ秒の散らばり
edges = np.arange(0, 1201, 30); fig, axs = plt.subplots(3, 1, figsize=(8.5, 6.6), sharex=True); hh = []
for ax, k in zip(axs, NS):
    h = np.histogram(w[k], edges)[0] / RUNS * 100; hh.append(h); d = OUT["main"][f"{k}個"]
    ax.bar(edges[:-1], h, width=30, align="edge", color=BLUE, edgecolor="white", lw=.4); ax.set_ylim(0, h.max() * 1.12)
    ax.axvline(d["mid"], color=INK, lw=1.2)
    ax.text(.99, .92, f"{k}個：真ん中{round_half_up(d['mid'], 0):.0f}秒（縦の線）\n早い1割は{round_half_up(d['low10'], 0):.0f}秒まで、遅い1割は{round_half_up(d['high10'], 0):.0f}秒から\n20分までにそろわない回{round_half_up(d['none_20min_pct'], 1)}%", transform=ax.transAxes, va="top", ha="right", fontsize=10)
    ax.set_ylabel("回の割合（%）")
axs[-1].set_xlabel("放してから、初めて9割以上そろうまでの秒（30秒ずつ）"); axs[-1].set_xlim(0, 1200); axs[-1].set_xticks(range(0, 1201, 120))
axs[0].set_title("待つ長さは、個数が同じでも大きく散らばる（縦の目盛りは段ごとに違う）", fontsize=12)
save(fig, "a4164_wait_spread.png", SOURCE)
write_csv(DATA / "wait_hist.csv", ["from_s", "to_s"] + [f"pct_{k}" for k in NS], [[edges[i], edges[i + 1], *[h[i] for h in hh]] for i in range(40)])

# 図2：線の置き方
fig, axs = plt.subplots(1, 3, figsize=(9.5, 4))
for ax, k in zip(axs, NS):
    v = [by[l, k]["mid"] for l in LINES]; ax.bar(range(4), v, color=BLUE, width=.65)
    for i, a in enumerate(v): ax.text(i, a + max(v) * .02, f"{round_half_up(a, 0):,.0f}秒", ha="center", fontsize=10, fontweight="bold" if LINES[i] == LINE else "normal")
    ax.set_xticks(range(4), [str(l) for l in LINES]); ax.set_title(f"{k}個", fontsize=12); ax.set_ylim(0, max(v) * 1.12); ax.set_xlabel("「そろう」とみなす線")
axs[0].set_ylabel("そろうまでの秒（真ん中の値）")
fig.suptitle("「そろう」の線を少し動かすと、待つ秒は大きく変わる（縦の目盛りは個数ごとに違う）", fontsize=12); fig.tight_layout()
save(fig, "a4164_by_line.png", SOURCE)

# 図3：真ん中に近い1回ずつ
fig, axs = plt.subplots(3, 1, figsize=(9, 6.2)); rows = []
for ax, k in zip(axs, NS):
    i = int(np.abs(w[k] - np.median(w[k])).argmin()); end = w[k][i]; n = int(round((end + 5) / .1)) + 1; tt = .1 * np.arange(n); s = sync_table(period(L[k][[i]]), 0., .1, n)[0]
    ax.plot(tt, s, color=BLUE, lw=.9); ax.axhline(LINE, color=INK, ls="--", lw=1); ax.axvspan(0, 10, color=LIGHT, alpha=.45, lw=0)
    ax.plot([end], [s[int(round(end / .1))]], "o", color=BLUE, mec=INK, ms=8, zorder=4); ax.set_ylim(0, 1.08); ax.set_xlim(0, end + 5)
    ax.set_title(f"{k}個：{round_half_up(end, 1)}秒で初めて0.9に届く", fontsize=11, loc="left"); ax.set_ylabel("そろい具合")
    rows.append([k, i + 1, end, *(list(L[k][i] * 100) + [""] * (6 - k))])
axs[-1].set_xlabel("放してからの秒（横の長さは段ごとに違う）")
fig.suptitle("待つ秒が真ん中の値にいちばん近い1回。薄い帯は見ない始めの10秒、破線は0.9の線", fontsize=12); fig.tight_layout()
save(fig, "a4164_example.png", SOURCE)
write_csv(DATA / "example_runs.csv", ["pendulums", "run", "wait_s"] + [f"length{i}_cm" for i in range(1, 7)], rows)

(RES / "a4164_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
