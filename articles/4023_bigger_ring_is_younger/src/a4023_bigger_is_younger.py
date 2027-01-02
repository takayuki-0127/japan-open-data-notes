"""4023 輪ごとに速さがばらつく原で、60年目に残っている2つの輪の大きい方が若い割合"""
import csv, json, time
from common import *

T0 = time.time()
SPREADS = (0.1, 0.2, 0.4)
MAIN_FIELDS, MAIN_DIR = 400, 180
AGE_BINS = [0, 2, 5, 10, 20, 60]


def field_with_speeds(seed, k, sd, rate=RATE):
    born, place = make_field(FIELD_SEED if seed == 4023 else seed, k, rate)
    return born, place, SPEED * np.exp(sd * np.random.default_rng([seed, k, 1]).standard_normal(len(born)))


def alive(born, place, v, year, nd):
    """ほかの輪の円の内側に一度でも入った向きは消える（相手の線が残っているかは問わない）。
    年は刻まない。輪 i の先が生まれてから s 年で相手の円の内側にいるかは s の2次式の符号で決まり、いちばん深く入る時を式で出す。"""
    n = int(np.searchsorted(born, year))
    b, p, v = born[:n], place[:n], v[:n]
    r = v * (year - b)
    th = (np.arange(nd) + 0.5) * TURN / nd
    u = np.c_[np.cos(th), np.sin(th)]
    ok = np.ones((n, nd), bool)
    gap = (p[None] - p[:, None] + WIDE / 2) % WIDE - WIDE / 2
    shifts = (-WIDE, 0.0, WIDE) if 2 * r.max() >= WIDE / 2 else (0.0,)
    for sx in shifts:
        for sy in shifts:
            d = gap + np.array([sx, sy]); d2 = (d ** 2).sum(2)
            i, j = np.nonzero((d2 < (r[:, None] + r[None]) ** 2) & ~np.eye(n, dtype=bool))
            if not len(i):
                continue
            tau = b[i] - b[j]                                   # 相手が先に生まれていた年数
            end = (year - b[i])[:, None]
            s0 = np.maximum(0, -tau)[:, None]
            a = (v[i] ** 2 - v[j] ** 2)[:, None]
            h = v[i][:, None] * (d[i, j] @ u.T) + (v[j] ** 2 * tau)[:, None]
            c = (d2[i, j] - v[j] ** 2 * tau ** 2)[:, None]
            depth = lambda s: a * s * s - 2 * h * s + c          # 相手の中心からの離れの2乗−相手の半径の2乗
            with np.errstate(divide="ignore", invalid="ignore"):
                turn = np.where(a > 0, h / a, end)
            low = np.minimum(np.minimum(depth(s0), depth(end)), depth(np.clip(turn, s0, end)))
            hit = low < -1e-12
            np.logical_and.at(ok, i, ~hit)
    return ok, r, b


def first_come(born, place, v, year, cell=0.5, step=0.5, nd=360):
    """もう1つの読み方：線が残っている輪に先に通られたマスで止まる（原をマスに分け、年を刻んで進める）"""
    m = int(WIDE / cell)
    when, owner = np.full((m, m), -1.0), np.full((m, m), -1)
    n = int(np.searchsorted(born, year)); b, p, v = born[:n], place[:n], v[:n]
    th = (np.arange(nd) + 0.5) * TURN / nd; u = np.c_[np.cos(th), np.sin(th)]
    ok = np.ones((n, nd), bool)
    for q in range(int(round(year / step)) + 1):
        t = q * step
        i, a = np.nonzero(ok & (b <= t)[:, None])
        if not len(i):
            continue
        at = np.floor((p[i] + (v[i] * (t - b[i]))[:, None] * u[a]) / cell).astype(int) % m
        o = owner[at[:, 0], at[:, 1]]
        stop = (o >= 0) & (o != i)
        ok[i[stop], a[stop]] = False
        owner[at[~stop, 0], at[~stop, 1]] = i[~stop]
    return ok, v * (year - b), b


def pairs(r, b):
    """全部の組：大きい方が若いか、年の差、半径の差"""
    i, j = np.triu_indices(len(r), 1)
    return (r[i] - r[j]) * (b[i] - b[j]) > 0, np.abs(b[i] - b[j]), np.abs(r[i] - r[j])


def run(seed, sd, year=60, rate=RATE, fields=MAIN_FIELDS, nd=MAIN_DIR, start=0, way=alive):
    wrong, total, left, top, every, every_n = [], [], [], [], [], []
    gaps_wrong, gaps_right, gaps_every, size_wrong = [], [], [], []
    bins = np.zeros((4, len(AGE_BINS) - 1))
    for k in range(start, start + fields):
        born, place, v = field_with_speeds(seed, k, sd, rate)
        ok, r, b = way(born, place, v, year, nd) if way is alive else way(born, place, v, year)
        w = ok.any(1); left.append(w.sum())
        e, eg, _ = pairs(r, b); every.append(e.sum()); every_n.append(len(e)); gaps_every.append(eg)
        bins[2] += np.histogram(eg[e], AGE_BINS)[0]; bins[3] += np.histogram(eg, AGE_BINS)[0]
        if w.sum() < 2:
            continue
        x, g, z = pairs(r[w], b[w])
        wrong.append(x.sum()); total.append(len(x)); top.append(r[w].argmax() == b[w].argmin())
        gaps_wrong.append(g[x]); gaps_right.append(g[~x]); size_wrong.append(z[x])
        bins[0] += np.histogram(g[x], AGE_BINS)[0]; bins[1] += np.histogram(g, AGE_BINS)[0]
    a, n = np.array(wrong, float), np.array(total, float); q = a.sum() / n.sum()
    gw, gr = np.concatenate(gaps_wrong), np.concatenate(gaps_right)
    ea, en = np.array(every, float), np.array(every_n, float); eq = ea.sum() / en.sum()
    if len(a) == len(ea):
        both = (a - q * n) / n.mean() - (ea - eq * en) / en.mean()
        diff_width = 196 * both.std(ddof=1) / np.sqrt(len(a))
    else:
        diff_width = None
    return {"pct": 100 * q, "width": 196 * (a - q * n).std(ddof=1) / np.sqrt(len(a)) / n.mean(), "mean_of_fields": 100 * (a / n).mean(),
            "rings_left": float(np.mean(left)), "top_is_oldest_pct": 100 * float(np.mean(top)), "no_touch_pct": 100 * eq,
            "no_touch_mean_of_fields": 100 * float((ea / en).mean()), "more_than_no_touch": 100 * (q - eq), "more_width": diff_width,
            "age_gap_wrong_mean": float(gw.mean()), "age_gap_wrong_median": float(np.median(gw)), "age_gap_wrong_p90": float(np.quantile(gw, 0.9)),
            "age_gap_all_left_mean": float(np.r_[gw, gr].mean()), "age_gap_no_touch_mean": float(np.concatenate(gaps_every).mean()),
            "size_gap_wrong_mean": float(np.concatenate(size_wrong).mean()),
            "by_age_gap": {f"{lo}〜{hi}年": {"left_pct": 100 * bins[0, i] / bins[1, i], "left_share": 100 * bins[1, i] / bins[1].sum(), "no_touch_pct": 100 * bins[2, i] / bins[3, i], "no_touch_share": 100 * bins[3, i] / bins[3].sum()}
                           for i, (lo, hi) in enumerate(zip(AGE_BINS[:-1], AGE_BINS[1:]))}}, a / n


def name(sd):
    return f"{int(round(sd * 10))}割"


if __name__ == "__main__":
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["main"], shares = {}, {}
    for sd in SPREADS:
        out["main"][name(sd)], shares[sd] = run(4023, sd)
    out["remake"] = {str(s): {name(sd): run(s, sd)[0]["pct"] for sd in SPREADS} for s in range(402301, 402306)}
    out["remake_range"] = {name(sd): [min(v[name(sd)] for v in out["remake"].values()), max(v[name(sd)] for v in out["remake"].values())] for sd in SPREADS}
    out["remake_2000_fields"] = {name(sd): float(np.mean([v[name(sd)] for v in out["remake"].values()])) for sd in SPREADS}
    out["directions_120_fields"] = {str(nd): {name(sd): run(4023, sd, fields=120, nd=nd)[0]["pct"] for sd in SPREADS} for nd in (90, 180, 360)}
    variants = [("30年目", dict(year=30)), ("90年目", dict(year=90)), ("1年に0.5つ生まれる", dict(rate=0.5)), ("1年に2つ生まれる", dict(rate=2.0))]
    out["variants"] = {}
    for lab, kw in variants:
        out["variants"][lab] = {}
        for sd in SPREADS:
            d = run(4023, sd, **kw)[0]
            out["variants"][lab][name(sd)] = {k: d[k] for k in ("pct", "width", "no_touch_pct", "top_is_oldest_pct", "rings_left")}
    out["other_rule"] = {}
    for sd in SPREADS:
        o, m = run(4023, sd, fields=100, way=first_come)[0], run(4023, sd, fields=100)[0]
        out["other_rule"][name(sd)] = {"other_pct": o["pct"], "main_rule_pct": m["pct"], "other_rings_left": o["rings_left"], "main_rule_rings_left": m["rings_left"]}

    with open(RES / "by_spread.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); keys = list(out["main"]["1割"])[:-1]
        w.writerow(["速さのばらつき"] + keys); w.writerows([[s] + [round_half_up(d[k], 4) for k in keys] for s, d in out["main"].items()])
    with open(RES / "by_age_gap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["速さのばらつき", "年の差", "残る輪_大きい方が若い(%)", "残る輪_組の割合(%)", "全部の輪_大きい方が若い(%)", "全部の輪_組の割合(%)"])
        for s, d in out["main"].items():
            for g, x in d["by_age_gap"].items():
                w.writerow([s, g] + [round_half_up(x[k], 4) for k in ("left_pct", "left_share", "no_touch_pct", "no_touch_share")])
    with open(DATA / "share_by_field.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["原の番号"] + [f"ばらつき{name(sd)}(%)" for sd in SPREADS])
        w.writerows([[k + 1] + [round_half_up(100 * shares[sd][k], 4) for sd in SPREADS] for k in range(MAIN_FIELDS)])

    SRC = "出典：作成者が置いた架空のデータ（記事4023）。架空の原 400（場の乱数の種 4017、速さの種 4023）"
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for x, sd in enumerate(SPREADS):
        d = out["main"][name(sd)]
        ax.bar(x - 0.2, d["pct"], 0.38, color=PURPLE, label="残っている輪だけ" if x == 0 else None); ax.errorbar(x - 0.2, d["pct"], d["width"], color=INK, capsize=4, lw=1)
        ax.bar(x + 0.2, d["no_touch_pct"], 0.38, color=GRAY, label="ふれ合いのない全部の輪" if x == 0 else None)
        ax.text(x - 0.2, d["pct"] + d["width"] + 0.3, f"{round_half_up(d['pct'], 2)}%", ha="center"); ax.text(x + 0.2, d["no_touch_pct"] + 0.3, f"{round_half_up(d['no_touch_pct'], 2)}%", ha="center")
    ax.set_xticks(range(3), [f"速さのばらつき{name(sd)}" for sd in SPREADS]); ax.set_ylim(0, 24); ax.set_ylabel("大きい方の輪が若い組（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("この場では、残っている輪だけで比べると大小と年の取り違えが多い（60年目）", fontsize=12)
    save(fig, "a4023_bigger_is_younger.png", SRC)

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, sd in zip(axs, SPREADS):
        d = out["main"][name(sd)]["by_age_gap"]; x = np.arange(len(d))
        ax.bar(x - 0.2, [v["left_pct"] for v in d.values()], 0.38, color=PURPLE, label="残っている輪だけ"); ax.bar(x + 0.2, [v["no_touch_pct"] for v in d.values()], 0.38, color=GRAY, label="ふれ合いのない全部の輪")
        ax.set_xticks(x, [k.replace("年", "") for k in d], fontsize=9); ax.set_title(f"ばらつき{name(sd)}"); ax.set_xlabel("2つの輪の年の差（年）"); ax.axhline(50, color=INK, lw=0.8, ls=":")
    axs[0].set_ylabel("大きい方の輪が若い組（%）"); axs[0].set_ylim(0, 55); axs[2].legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.9))
    fig.tight_layout(); save(fig, "a4023_by_age_gap.png", SRC + "。点線は半々")

    # 平均に近い原を1つ描く（ばらつき2割。割合が全体の値にいちばん近い原）
    k = int(np.argmin(np.abs(100 * shares[0.2] - out["main"]["2割"]["pct"])))
    born, place, v = field_with_speeds(4023, k, 0.2); ok, r, b = alive(born, place, v, 60, 720); w = np.flatnonzero(ok.any(1))
    best = max(((b[i] - b[j], i, j) for i in w for j in w if r[i] > r[j] and b[i] > b[j]))
    fig, ax = plt.subplots(figsize=(6.4, 6.4)); th = (np.arange(720) + 0.5) * TURN / 720
    for i in range(len(r)):
        for t, col, s, z in ((slice(None), LIGHT, 0.3, 1), (ok[i], {best[1]: ORANGE, best[2]: PURPLE}.get(i, BLUE), 3.2, 2)):
            ax.scatter((place[i, 0] + r[i] * np.cos(th[t])) % WIDE, (place[i, 1] + r[i] * np.sin(th[t])) % WIDE, s=s, color=col, lw=0, zorder=z)
    for i, col, lift in ((best[1], ORANGE, 12), (best[2], PURPLE, 24)):
        ax.plot(*place[i], "x", color=col, ms=8, mew=2, zorder=3)
        ax.annotate(f"{round_half_up(60 - b[i], 1)}年・半径{round_half_up(r[i], 1)}m", place[i], (-14 if place[i, 0] > 80 else 0, lift + (14 if place[i, 0] > 80 else 0)), textcoords="offset points", ha="right" if place[i, 0] > 80 else "center", color=INK, fontsize=10, zorder=4, bbox=dict(fc="white", ec=col, pad=2))
    ax.set_xlim(0, WIDE); ax.set_ylim(0, WIDE); ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(True)
    ax.set_xlabel("m（端は反対側につながる）"); ax.set_title("大きいのに若い輪（オレンジ）と、小さいのに古い輪（紫）", fontsize=12)
    save(fig, "a4023_one_field.png", f"出典：作成者が置いた架空のデータ（記事4023）。架空の原の{k + 1}番目（場の乱数の種 4017、速さの種 4023、ばらつき2割）。\n取り違える組の割合が400の原を合わせた値にいちばん近い原。×は生まれた所。取り違える組のうち、年の差がいちばん大きい組に色を付けた", y=0.03)
    out["map"] = {"field": k + 1, "share_pct": 100 * float(shares[0.2][k]), "young": [60 - float(b[best[1]]), float(r[best[1]])], "old": [60 - float(b[best[2]]), float(r[best[2]])]}
    json.dump(rounded(out), open(RES / "a4023_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rounded({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False)); print(out["field_check"]["all_equal"], time.time() - T0, time.process_time())
