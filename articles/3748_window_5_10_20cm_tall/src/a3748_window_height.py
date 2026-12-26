"""3748 窓の縦を5cm・10cm・20cmと伸ばすと、1回に飲み込む数と、1平方cmに残る水はどう変わるか（窓のしずく）

流れる場で、窓の縦だけを50・100・200mm に変える（始めのしずくと新しいしずくは、広さあたり同じ）。
"""
import csv, json, time
from matplotlib.patches import Circle, Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3748）。場の乱数の種 3741"
REMAKE = [374101, 374102, 374103, 374104, 374105]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for q in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in q])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(q) for q in csv.reader(f)}) == 1


def pct(t):
    return [100 * v for v in t]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def say(*a):
    print(f"{time.process_time():7.1f}秒", *a, flush=True)

TALL = (50, 100, 200)


def run(height, runs, minutes=180, width=100, seed=FIELD_SEED, rate=NEW_RATE, **kw):
    """返り値：1分ごとの（水・数）と流れの記録。広さあたりのしずくの数は、どの大きさの窓でも同じ"""
    n = int(round(DROPS * height * width / (HEIGHT * WIDTH))); a, b = [], []
    for k in range(runs):
        o, f = grow_window(*first_drops(k, seed, n, float(width), float(height)), minutes, lambda t, x, y, r, j: (water(r), len(r)), np.arange(1, minutes + 1),
                           later=later_drops(k, minutes, seed, rate, float(width), float(height)), run_off=RUN_OFF, **kw)
        a.append(o); b.append(np.array(f).reshape(-1, 7))
    return np.array(a, float), b, height * width / 100


def tell(z, lo=90, hi=180, start=0):
    """lo〜hi 分の残る水（1平方cm あたり）と、start 分より後の流れ"""
    a, f, area = z; f = [q[(q[:, 0] > start) & (q[:, 0] <= hi)] for q in f]; s = lambda i: np.array([q[:, i].sum() for q in f]); c = np.array([len(q) for q in f], float)
    return {"eaten": list(ratio_band(s(4), c)), "left_per_cm2": list(mean_band(a[:, lo - 1:hi, 0].mean(1) / area)), "runs_per_100cm2": float(c.mean() / area * 100), "runs_per_window": float(c.mean()),
            "own_pct": pct(ratio_band(s(2), s(2) + s(3))), "drops_per_cm2": float(a[:, lo - 1:hi, 1].mean() / area), "start_height_mm": float(s(1).sum() / c.sum()), "eaten_per_cm_of_path": float(10 * s(4).sum() / s(1).sum()),
            "first_minute": float(np.mean([q[0, 0] for q in z[1]])), "fell_per_cm2": float((s(2) + s(3)).mean() / area)}


def trio(runs, minutes=180, **kw): return {str(h): run(h, runs, minutes, **kw) for h in TALL}
def tells(w, *q): return {h: tell(z, *q) for h, z in w.items()}


def window_picture():
    """1枚目の番号の窓3つの、半径4mm ちょうどで流れ始めた中で、いちばんしずくを多く飲み込んだ流れの直前と通り道"""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 7.2)); out = {}
    for ax, h in zip(axes, TALL):
        n = DROPS * h // 100; args = first_drops(0, FIELD_SEED, n, 100., float(h)); late = later_drops(0, 180, height=float(h))
        f = np.array(grow_window(*args, 180, later=late, run_off=RUN_OFF)[1]); f = f[np.cbrt(f[:, 2] / WATER) < 4.0001]; q = f[f[:, 4].argmax()]; at = q[0] - 1e-6
        x, y, r, j = grow_window(*args, 180, lambda t, *z: z, [at], later=late, run_off=RUN_OFF)[0][0]
        b = int((np.abs(y - q[1]) + np.abs(r - RUN_OFF)).argmin())
        ax.add_patch(Rectangle((x[b] - r[b], 0), 2 * r[b], y[b], color=BROWN, alpha=.35, lw=0))
        for p, s, c in zip(x, y, r):
            m = Circle((p, s), c, color=BLUE, alpha=.75, lw=0); ax.add_patch(m); m.set_clip_path(Rectangle((0, 0), 100, h, transform=ax.transData))
        ax.add_patch(Circle((x[b], y[b]), r[b], color=BROWN)); ax.add_patch(Rectangle((0, 0), 100, h, fill=False, ec=INK, lw=1.2, clip_on=False))
        ax.set_xlim(0, 100); ax.set_ylim(0, 200); ax.set_aspect("equal"); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.set_xticks([0, 50, 100]); ax.set_yticks(range(0, h + 1, 50)); ax.set_xlabel("横（mm）")
        ax.set_title(f"縦{h // 10}cm・{round_half_up(q[0], 1)}分\nこの流れが飲み込む数 {int(q[4])}個", fontsize=11); out[str(h)] = {"minute": float(q[0]), "eaten": int(q[4]), "start_height": float(q[1])}
    axes[0].set_ylabel("縦（mm）"); fig.suptitle("この場の1枚目の窓で、多く飲み込んだ流れの直前", y=1.0); fig.tight_layout()
    save(fig, "a3748_windows.png", SRC + "。半径4mm ちょうどで流れ始めた中から選んだ。\n茶色は流れ始めるしずくと、その真下の通り道。飲み込むたびに太くなる分は描いていない")
    return out


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    w = trio(50, 360); say("主"); m = out["main"] = tells(w); out["main_90_180_runs"] = tells(w, 90, 180, 90); out["later_180_360"] = tells(w, 180, 360, 180)
    def times(d):
        return {"eaten_10_over_5": d["100"]["eaten"][0] / d["50"]["eaten"][0], "eaten_20_over_10": d["200"]["eaten"][0] / d["100"]["eaten"][0],
                "left_10_over_5": d["100"]["left_per_cm2"][0] / d["50"]["left_per_cm2"][0], "left_20_over_10": d["200"]["left_per_cm2"][0] / d["100"]["left_per_cm2"][0]}
    out["times"] = times(m); out["times_180_360"] = times(out["later_180_360"])
    c = {h: z[0][:, :, 0].mean(0) / z[2] for h, z in w.items()}
    out["by_minute_left_per_cm2"] = {str(t): {h: float(v[t - 1]) for h, v in c.items()} for t in range(20, 361, 20)}
    order = (c["50"] > c["100"]) & (c["100"] > c["200"])
    out["minutes_in_order_pct"] = {"90〜180分": float(100 * order[89:180].mean()), "180〜360分": float(100 * order[179:].mean())}
    out["remake"] = {str(z): tells(trio(15, seed=z)) for z in REMAKE}; say("作り直し")
    rules = {"同時にふれたら大きいしずくの組から合わせる": dict(first="largest"), "合わさる場所を大きい方の場所にする": dict(place="larger"),
             "流れが飲み込んだ側へ横にずれる": dict(run_x="middle"), "新しいしずくを3分の1に": dict(rate=NEW_RATE / 3), "新しいしずくを3倍に": dict(rate=NEW_RATE * 3), "時間を0.25分ずつ刻む": dict(step=.25)}
    out["rules"] = {"主な場（始めの12枚）": tells({h: (z[0][:12], z[1][:12], z[2]) for h, z in w.items()})}
    for n, kw in rules.items(): out["rules"][n] = tells(trio(12 if "3倍" not in n else 8, **kw))
    say("決まりを変える")
    out["square"] = tells(trio(12, 360, law="square", grow=SQUARE_GROW), 180, 360, 0); say("育ち方")
    out["wide"] = {str(v): tell(run(100, 50 if v == 50 else 30, width=v)) for v in (50, 200)} | {"100": m["100"]}; say("横を変える")
    out["picture"] = window_picture()

    line = lambda n, t, d: [[n, t, int(h) // 10, *q["eaten"], *q["left_per_cm2"], *q["own_pct"], q["runs_per_100cm2"], q["drops_per_cm2"], q["start_height_mm"], q["eaten_per_cm_of_path"]] for h, q in d.items()]
    head = ["variant", "minutes", "height_cm", *[f"{n}{e}" for n in ("eaten_per_run", "left_mm3_per_cm2", "own_water_pct") for e in ("", "_low", "_high")], "runs_per_100cm2", "drops_per_cm2", "start_height_mm", "eaten_per_cm_of_path"]
    A, B = "流れは180分まで、水は90〜180分", "流れは360分まで、水は180〜360分"
    rows = line("主な場", A, m) + line("主な場", "流れも水も180〜360分", out["later_180_360"])
    for g in ("remake", "rules"):
        for n, d in out[g].items(): rows += line(("場の作り直し" if g == "remake" else "") + n, A, d)
    rows += line("半径の2乗が同じ速さで増える育ち方", B, out["square"])
    write_csv(RES / "variants.csv", head, rows)
    write_csv(RES / "by_minute.csv", ["minute", *[f"left_mm3_per_cm2_{int(h) // 10}cm" for h in c]], [[t, *[float(v[t - 1]) for v in c.values()]] for t in range(1, 361)])
    write_csv(DATA / "per_window.csv", ["window", *[f"{n}_{int(h) // 10}cm" for h in w for n in ("runs", "eaten", "left_mm3_per_cm2")]],
              [[k + 1, *[v for a, f, s in w.values() for v in (int((f[k][:, 0] <= 180).sum()), int(f[k][f[k][:, 0] <= 180, 4].sum()), float(a[k, 89:180, 0].mean() / s))]] for k in range(50)])

    color = {"50": GREEN, "100": BLUE, "200": ORANGE}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for x, key, title, unit in ((ax[0], "eaten", "1回の流れが飲み込む数", "個"), (ax[1], "left_per_cm2", "1平方cm に残る水（90〜180分の平均）", "立方mm")):
        v = np.array([m[h][key] for h in color]); x.bar(range(3), v[:, 0], color=list(color.values()), width=.58); x.errorbar(range(3), v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
        for i in range(3): x.text(i, v[i, 2] + v[:, 0].max() * .02, f"{round_half_up(v[i, 0], 1)}", ha="center")
        x.set_xticks(range(3)); x.set_xticklabels(["縦5cm", "縦10cm", "縦20cm"]); x.set_ylabel(unit); x.set_ylim(0, v[:, 2].max() * 1.12); x.set_title(title, fontsize=12)
    fig.suptitle("この場では、縦が2倍で飲み込む数は約2倍、残る水は2割ほど減る", y=1.0); fig.tight_layout()
    save(fig, "a3748_by_height.png", SRC + "。50枚の平均。黒い線は平均の幅")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for h, v in c.items(): ax.plot(np.arange(1, 361), v, color=color[h], lw=2, label=f"縦{int(h) // 10}cm")
    ax.set_xlim(0, 362); ax.set_ylim(bottom=0); ax.set_xticks(range(0, 361, 30)); ax.set_xlabel("始めからの時間（分）"); ax.set_ylabel("1平方cm の水（立方mm）"); ax.legend(frameon=False); ax.set_title("1平方cm の水は波を打つ（この場の50枚の平均）")
    save(fig, "a3748_by_minute.png", SRC)
    json.dump(out, open(RES / "a3748_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); say("終わり")


if __name__ == "__main__":
    main()
