"""3649 続けて探すほど見つけにくくなり、5分休むと元に戻るとき、120分たっても見つからない回の割合は、休まないのと20分ごとに休むのとで何%になるか（なくし物の探し方）

120分たっても見つからない割合＝入口を出てから120分（歩く・見る・休む時間の合計）までに見終わった部屋の中で、物が見つからなかった回の割合。
"""
import csv, json
from common import *

REMAKE = (364501, 364502, 364503, 364504, 364505)      # 場を作り直す5通りの種
KINDS = (("主な場", "base"), ("弱い偏り", "flat"), ("強い偏り", "steep"), ("ありそうな部屋が近くに集まる", "cluster"),
         ("1回で5割", "find50"), ("20部屋が1列", "row"), ("40部屋", "rooms40"))


class Field:
    """共通の場と、置き方を1つだけ変えた場。p＝ありそうな割合、room＝物のある部屋、v＝見つかるかを決める値"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.seed, self.redo = seed, 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS)); self.n = self.cols * self.rows
        self.find = .5 if kind == "find50" else FIND; self.walk = walk_seconds(self.cols, self.rows)
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely, self.edge = likely_order(self.p), edge_order(RUNS, self.n)

    def rng(self, art):
        """場面で引く乱数（作り直しでは別の並びを使う）"""
        return np.random.default_rng([art, 0] if not self.redo else [art, self.redo, 0])


def mins(x):
    """秒の列の平均と幅を、分で"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    """当てはまる回の割合と幅（%）"""
    return mean_band(np.asarray(x, float) * 100)


def span(rows, i=0):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[i] if isinstance(r, (tuple, list)) else r for r in rows]; return [float(min(v)), float(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp); w.writerow(head)
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r])


def finish(out, art):
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    json.dump(out, open(RES / f"a{art}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("field_check", out["field_check"]["all_equal"])


LIMIT = 120                    # 主な答えの時間（分）
AT30 = .4                      # 休まずに30分探したときの、見つかる割合
REST_S, EVERY = 300, 20        # 休む長さ（秒）と、休む間隔（分）


def path(f, limit, every, rest=REST_S, floor=0., at30=AT30, back=1.):
    """探す道すじをたどる。順は決まっているので、見つかったかどうかで道すじは変わらない。
    返り値：found＝見つかった時刻（秒。見つからなければ0より小さい）、chance＝割合から計算した「見つからない見込み」［回］、
    back＝休みで、続けて探した時間（たまった分）の何割が消えるか（1なら元に戻る）。looks＝見終えた部屋の数、rate＝その部屋を見始めた時の見つかる割合の合計、rests＝休んだ回数"""
    slope = np.log(f.find / at30) / 1800; n = RUNS; row = np.arange(n)
    t, fresh, last, here, tries, looks, rests = (np.zeros(n, np.int64) for _ in range(7)); found = np.full(n, -1); rate = np.zeros(n)
    left = f.p.copy(); i = 0; go = np.ones(n, bool)
    while go.any():
        r = f.likely[:, i % f.n]; start = t + f.walk[here, r]; d = np.maximum(floor, f.find * np.exp(-(start - fresh) * slope))
        end = start + LOOK_S; ok = go & (end <= limit * 60)                    # 時間を過ぎて見終わる部屋は数えない
        left[row[ok], r[ok]] *= 1 - d[ok]; looks += ok; rate += np.where(ok, d, 0)
        look = ok & (r == f.room) & (found < 0); hit = look & (f.v[row, np.minimum(tries, TRIES - 1)] < d); tries += look; found[hit] = end[hit]
        t = np.where(go, end, t); here = np.where(go, r, here); go = go & (t < limit * 60); i += 1
        if every is not None:
            g = go & (t - last >= every * 60); left_s = np.rint((1 - back) * (t - fresh)).astype(np.int64); t[g] += rest; last[g] = t[g]; fresh[g] = (t - left_s)[g]; rests += g
    return {"found": found, "chance": left.sum(1), "looks": looks, "rate": rate, "rests": rests}


def missed(found, minute):
    return (found < 0) | (found > minute * 60)


def two(f, limit=LIMIT, every=EVERY, **kw):
    """休まない・休むの、見つからない回の割合と差（ポイント）"""
    a, b = path(f, limit, None, floor=kw.get("floor", 0.), at30=kw.get("at30", AT30)), path(f, limit, every, **kw); x, y = missed(a["found"], limit), missed(b["found"], limit)
    return {"no_rest": pc(x), "rest": pc(y), "no_rest-rest": pc(x.astype(int) - y), "formula_no_rest": float(a["chance"].mean() * 100), "formula_rest": float(b["chance"].mean() * 100)}


def one_by_one(f, i, every, limit=LIMIT, back=1.):
    """別の作り：1回分を、1部屋ずつ言葉の決まりどおりにたどる。見つかった時刻（秒）か -1"""
    t = fresh = last = here = tries = step = 0
    while True:
        r = int(f.likely[i, step % f.n]); step += 1; t += int(f.walk[here, r]); d = f.find * (AT30 / f.find) ** ((t - fresh) / 1800); t += LOOK_S; here = r
        if t > limit * 60:
            return -1
        if r == f.room[i]:
            tries += 1
            if f.v[i, tries - 1] < d:
                return t
        if t >= limit * 60:
            return -1
        if every is not None and t - last >= every * 60:
            keep = round((1 - back) * (t - fresh)); t += REST_S; last = t; fresh = t - keep


def main():
    f = Field(); out = {"main": two(f)}
    out["main"]["per_run"] = {}
    a, b = path(f, LIMIT, None), path(f, LIMIT, EVERY)
    for name, x in (("no_rest", a), ("rest", b)):
        out["main"]["per_run"][name] = {"rooms_looked": float(x["looks"].mean()), "mean_find_pct": float(100 * x["rate"].sum() / x["looks"].sum()), "rests": float(x["rests"].mean())}
    out["one_by_one_equal"] = {str(n): all(one_by_one(f, i, e) == x["found"][i] for i in range(1000)) for n, e, x in (("no_rest", None, a), ("rest", EVERY, b))}
    h = path(f, LIMIT, EVERY, back=.5); out["one_by_one_equal"]["rest_back_half"] = all(one_by_one(f, i, EVERY, back=.5) == h["found"][i] for i in range(1000))
    # 時間を変える
    A, B = path(f, 480, None)["found"], path(f, 480, EVERY)["found"]; line = []
    for m in [*range(5, 241, 5), 300, 360, 420, 480]:
        x, y = missed(A, m), missed(B, m); line.append([m, *pc(x), *pc(y), *pc(x.astype(int) - y)])
    out["by_minutes"] = {str(r[0]): {"no_rest": r[1:4], "rest": r[4:7], "no_rest-rest": r[7:10]} for r in line}
    write_csv(DATA / "by_minutes.csv", ["minutes", *(f"{a}{b}" for a in ("no_rest_pct", "rest_pct", "diff_pt") for b in ("", "_low", "_high"))], line)
    # 休む間隔・休む長さ・見落としの増え方
    out["by_every"] = {str(e): two(f, every=e) for e in (10, 20, 30, 40, 60)}
    out["by_rest_minutes"] = {str(q // 60): two(f, rest=q) for q in (120, 300, 600, 900)}
    out["by_back"] = {n: two(f, back=q) for n, q in (("10割（元に戻る）", 1.), ("7割5分", .75), ("5割", .5), ("2割5分", .25), ("0（戻らない）", 0.))}
    out["by_decline"] = {n: two(f, **kw) for n, kw in (("1割で止まる", {"floor": .1}), ("3割で止まる", {"floor": .3}), ("30分で55%", {"at30": .55}), ("30分で25%", {"at30": .25}), ("下がらない", {"at30": .7}))}
    out["kinds"] = {n: two(Field(k)) for n, k in KINDS}
    re = [two(Field(seed=s)) for s in REMAKE]; out["remake"] = {k: span([r[k] for r in re]) for k in re[0]}; out["remake_each"] = {str(s): r for s, r in zip(REMAKE, re)}
    half = {str(m): [] for m in (30, 60)}
    for s in REMAKE:
        g = Field(seed=s); x, y = path(g, 60, None)["found"], path(g, 60, EVERY)["found"]
        for m in half:
            half[m].append(pc(missed(x, int(m)).astype(int) - missed(y, int(m))))
    out["remake_back"] = {n: span([two(Field(seed=s), back=q)["no_rest-rest"] for s in REMAKE]) for n, q in (("5割", .5), ("2割5分", .25), ("0（戻らない）", 0.))}
    out["remake_diff_by_minutes"] = {m: span(v) for m, v in half.items()}
    rows = []
    for g, d in (("置き方", out["kinds"]), ("見落としの増え方", out["by_decline"]), ("休む間隔（分）", out["by_every"]), ("休む長さ（分）", out["by_rest_minutes"]), ("5分の休みで戻る分", out["by_back"])):
        rows += [[g, n, *r["no_rest"], *r["rest"], *r["no_rest-rest"]] for n, r in d.items()]
    write_csv(RES / "cases.csv", ["group", "case", *(f"{a}{b}" for a in ("no_rest_pct", "rest_pct", "diff_pt") for b in ("", "_low", "_high"))], rows)

    src = "出典：作成者が置いた架空のデータ（記事3649）。架空の20部屋、20,000回。"
    # 図1：時間と、見つからない割合
    L = np.array([r for r in line if r[0] <= 240], float); fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(L[:, 0], L[:, 1], color=BLUE, lw=2.2, label="休まない"); ax.plot(L[:, 0], L[:, 4], color=ORANGE, lw=2.2, label="20分ごとに5分休む")
    ax.axvline(120, color=INK, lw=.9, ls="--"); m = out["main"]
    for y, c in ((m["no_rest"][0], BLUE), (m["rest"][0], ORANGE)):
        ax.plot(120, y, "o", color=c, ms=7); ax.text(123, y + 2.2, f"{round_half_up(y, 2):.2f}%", color=INK, fontsize=10.5)
    ax.text(121.5, 92, "120分", fontsize=10); ax.annotate("25分・30分では、休むほうが\n見つからない回が多い", (30, 48), (48, 68), fontsize=9.5, arrowprops={"arrowstyle": "-", "color": INK, "lw": .8})
    ax.set(xlim=(0, 240), ylim=(0, 100), xlabel="入口を出てからの時間（分。休む時間も入れる）", ylabel="まだ見つからない回の割合（%）"); ax.set_xticks(range(0, 241, 30)); ax.legend(frameon=False, loc="upper right")
    ax.set_title("見落としが増えるこの場では、65分から先、休む側が下になる"); save(fig, "a3649_by_minutes.png", src + "見つかる割合は休んだ直後70%、続けて30分探すと40%")
    # 図2：休む間隔と休む長さ
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, d, x0, t in ((axs[0], out["by_every"], "分ごと", "休む間隔を変える（休む長さは5分）"), (axs[1], out["by_rest_minutes"], "分休む", "休む長さを変える（20分ごと）")):
        v = [m["no_rest"][0], *(r["rest"][0] for r in d.values())]; ax.bar(range(len(v)), v, color=[BLUE] + [ORANGE] * len(d), width=.65)
        for i, y in enumerate(v):
            ax.text(i, y + .6, f"{round_half_up(y, 2):.2f}", ha="center", fontsize=10)
        ax.set_xticks(range(len(v)), ["休まない", *(n + x0 for n in d)], fontsize=9.5); ax.set_title(t, fontsize=12); ax.set_ylim(0, 36)
    axs[0].set_ylabel("120分たっても見つからない回の割合（%）")
    axs[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["休まない", "休む"], frameon=False, loc="upper right"); fig.tight_layout()
    save(fig, "a3649_rest_choice.png", src + "休む長さが何分でも、休めば見つかる割合は70%に戻ると置いた")
    # 図3：見落としの増え方・置き方ごとの差
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    d = {"主な場（30分で40%）": out["main"], **out["by_decline"]}; y = np.arange(len(d))[::-1]; ax = axs[0]
    ax.barh(y + .19, [r["no_rest"][0] for r in d.values()], .36, color=BLUE, label="休まない"); ax.barh(y - .19, [r["rest"][0] for r in d.values()], .36, color=ORANGE, label="20分ごとに休む")
    for yy, r in zip(y, d.values()):
        for o, k in ((.19, "no_rest"), (-.19, "rest")):
            ax.text(r[k][0] + .6, yy + o, f"{round_half_up(r[k][0], 2):.2f}", va="center", fontsize=9)
    ax.set_yticks(y, d.keys()); ax.set_xlim(0, 62); ax.set_xlabel("120分たっても見つからない回の割合（%）", fontsize=10); ax.set_title("見落としの増え方を変える", fontsize=12); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax = axs[1]; d = out["kinds"]; y = np.arange(len(d))[::-1]; v = [r["no_rest-rest"] for r in d.values()]
    ax.barh(y, [r[0] for r in v], .6, color=[ORANGE] + [GRAY] * (len(d) - 1)); ax.errorbar([r[0] for r in v], y, xerr=[[r[0] - r[1] for r in v], [r[2] - r[0] for r in v]], fmt="none", ecolor=INK, capsize=3, lw=1)
    for yy, r in zip(y, v):
        ax.text(r[2] + .5, yy, f"{round_half_up(r[0], 2):.2f}", va="center", fontsize=9)
    ax.set_yticks(y, d.keys()); ax.set_xlim(0, 25); ax.set_xlabel("休まない − 休む（ポイント）", fontsize=10); ax.set_title("場の置き方を変える", fontsize=12); fig.tight_layout()
    save(fig, "a3649_cases.png", src + "右の線は、平均の幅（±1.96×標準誤差）")
    finish(out, 3649)


if __name__ == "__main__":
    main()
