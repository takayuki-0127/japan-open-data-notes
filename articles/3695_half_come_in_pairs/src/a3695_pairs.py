"""3695 40人のうち20人が2人連れで来て離れずに動くとき、1人で来た人が話した相手の数を、全員が1人で来たときと比べる（立ち話の輪）

共通の場（場の種3693）に2人連れを足す。2人連れは1つの組として、抜けるのも声をかけるのも分かれるのも一緒に動く。
"""
import csv, json
from common import *
from plain import agree

KINDS = {"声をかける割合30%": dict(act=.3), "声をかける割合80%": dict(act=.8), "人数によらず同じ確率で選ぶ": dict(choose="any"),
         "輪が分かれない": dict(split_at=None), "分かれる割合60%": dict(split_p=.6), "大きい輪ほど抜けやすい": dict(leave_by_size=True)}


def num(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def table(path, rows):
    """辞書の並びを csv に書く（小数は四捨五入で6桁）"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: round_half_up(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def err(ax, x, m):
    """平均の幅を黒い細い線で描く。m＝(平均, 下, 上)"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1.2, zorder=5)


def write(out, name):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("all_equal", got == FIELD_EXPECTED)


SRC = "出典：作成者が置いた架空の立ち話の集まり（乱数の種 3693）"


def base(**kw):
    p = hold_party(**kw); a, b = circle_size(p); m = mean_met(p)
    return m, {"met": mean_band(m), "met5": mean_band(mean_met(p, 5)), "circle": ratio_band(a, b), "alone_pct": mean_band(alone_pct(p)), "speak": mean_band(p["speak"].mean(1)), "moves": mean_band(p["moves"].mean(1))}


def with_pairs(pairs, m0, keep=False, **kw):
    """2人連れ pairs 組と、1人で来た残りの人の会。m0 は全員が1人で来た会の、会ごとの話した相手の数"""
    p = hold_party(pairs=pairs, **kw); s = PEOPLE - 2 * pairs; w = p["weight"]; m = met_count(p["together"], w)[:, :s].mean(1); a, b = circle_size(p)
    units = met_count(p["together"])[:, :s].mean(1); d = float(m.mean() - m0.mean()); h = float(1.96 * np.sqrt((m.var(ddof=1) + m0.var(ddof=1)) / RUNS))
    out = {"solo_people": s, "met": mean_band(m), "diff": (d, d - h, d + h), "times": float(m.mean() / m0.mean()), "met_units": mean_band(units), "units_others": PEOPLE - pairs - 1,
           "met5": mean_band(met_count(p["together"], w, 5)[:, :s].mean(1)), "circle": ratio_band(a, b), "alone_pct": mean_band(p["alone"][:, :s].mean(1) * 100 / MINUTES),
           "speak": mean_band(p["speak"][:, :s].mean(1)), "moves": mean_band(p["moves"][:, :s].mean(1)), "pair_met_others": mean_band(met_count(p["together"], w)[:, s:].mean(1)),
           "pair_only_pct": float(p["alone"][:, s:].mean() * 100 / MINUTES), "meet_solo_pct": float((p["together"][:, :s, :s] > 0).sum(2).mean() * 100 / (s - 1)),
           "meet_pair_pct": float((p["together"][:, :s, s:] > 0).mean() * 100), "runs_fewer": int((m < m0).sum()), "runs_same": int((m == m0).sum())}
    return (out, p, m) if keep else out


def main():
    m0, b0 = base(); r, p, m = with_pairs(10, m0, keep=True); out = {"none": b0, "pairs10": r, "share": {str(k): with_pairs(k, m0) for k in (4, 16)}}
    short = lambda b, v: {"none": b["met"][0], "pairs": v["met"][0], "diff": v["diff"][0], "low": v["diff"][1], "high": v["diff"][2], "units": v["met_units"][0], "circle_none": b["circle"][0], "circle_pairs": v["circle"][0]}

    def pair_of(**kw):
        a, b = base(**kw); return short(b, with_pairs(10, a, **kw))
    out["remake"] = {str(369300 + k): pair_of(seed=369300 + k) for k in range(1, 6)}
    out["remake_range"] = {n: [f(x[n] for x in out["remake"].values()) for f in (min, max)] for n in ("diff", "pairs", "units")}
    out["rules"] = {n: pair_of(**kw) for n, kw in KINDS.items()}; out["rules_range"] = [f(x["diff"] for x in out["rules"].values()) for f in (min, max)]
    out["room"] = {f"{c}人まで": pair_of(cap=c) for c in (2, 3, 4, 5, 6)}
    out["plain_check"] = {"2人連れ10組": agree(p, 20, pairs=10), "2人連れ4組": agree(hold_party(pairs=4), 5, pairs=4), "2人連れ16組": agree(hold_party(pairs=16), 5, pairs=16), "2人連れ10組・4人まで": agree(hold_party(pairs=10, cap=4), 5, pairs=10, cap=4)}
    write(out, "a3695_main.json"); print(out["plain_check"])
    rows = [("主な場", short(b0, r))] + list(out["rules"].items()); room = list(out["room"].items()) + [("8人まで（主な場）", rows[0][1])]
    for f, x in (("rules.csv", rows), ("room.csv", room), ("remake.csv", list(out["remake"].items()))):
        table(RES / f, [{"case": n, **v} for n, v in x])
    table(DATA / "parties.csv", [{"party": i, "met_none": float(m0[i]), "met_with_pairs": float(m[i])} for i in range(RUNS)])
    four = [(0, b0)] + [(k, r if k == 10 else out["share"][str(k)]) for k in (4, 10, 16)]
    table(DATA / "by_share.csv", [{"pairs": k, "people_in_pairs": 2 * k, "met": v["met"][0], "met_units": v["met"][0] if k == 0 else v["met_units"][0], "circle": v["circle"][0], "alone_pct": v["alone_pct"][0], "speak_min": v["speak"][0], "moves": v["moves"][0], "met5": v["met5"][0]} for k, v in four])

    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.8), sharey=True); fig.subplots_adjust(wspace=.1)
    for ax, v, lab in ((axs[0], (b0["met"], r["met"]), "人の数で数える（連れは2人）"), (axs[1], (b0["met"], r["met_units"]), "組の数で数える（連れは1組）")):
        for i, (q, c, l) in enumerate(zip(v, (BLUE, PURPLE), ("全員が1人で来た会", "半分が2人連れの会"))):
            ax.bar(i, q[0], .55, color=c, label=l); err(ax, i, q); ax.text(i, q[2] + .5, num(q[0], 2), ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["全員が1人", "半分が2人連れ"]); ax.set_xlim(-.6, 1.6); ax.set_title(lab, fontsize=11.5); ax.set_ylim(0, 37)
    axs[0].set_ylabel("1人で来た人が、90分で話した相手"); axs[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("人の数では増え、組の数では減る（この場）", y=1.0, fontsize=13); save(fig, "a3695_people_and_units.png", SRC + "。会1,000回の平均。黒い細い線は幅")

    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.6), sharex=True); fig.subplots_adjust(hspace=.28, wspace=.22); x = [k * 2 for k, _ in four]
    for ax, k, lab, top, nd in ((axs[0, 0], "met", "話した相手（人）", 36, 1), (axs[0, 1], "circle", "輪の人数の平均（人）", 5.6, 2), (axs[1, 0], "alone_pct", "1人でいる時間（%）", 22, 1), (axs[1, 1], "speak", "1人が話せる時間（分）", 32, 1)):
        y = [v[k][0] for _, v in four]; ax.plot(x, y, "-", color=GRAY, lw=1.2, zorder=1); ax.plot(x[1:], y[1:], "o", ms=8, color=PURPLE, label="2人連れのいる会"); ax.plot(x[0], y[0], "o", ms=8, color=BLUE, label="全員が1人で来た会")
        for a, b in zip(x, y):
            ax.text(a, b + top * .05, num(b, nd), ha="center", fontsize=9.5)
        ax.set_ylim(0, top); ax.set_title(lab, fontsize=11.5); ax.set_xticks(x); ax.set_xlim(-3, 35)
    for ax in axs[1]:
        ax.set_xlabel("40人のうち、2人連れで来た人（人）")
    axs[0, 0].legend(frameon=False, fontsize=9.5, loc="lower right"); fig.suptitle("2人連れが多いほど相手と輪の人数は増え、話せる時間は減る（この場の1人で来た人）", y=.97, fontsize=12.5); save(fig, "a3695_by_share.png", SRC + "。会1,000回の平均。輪の人数は全部の輪")

    lines = rows + [("輪に入れるのは" + n, v) for n, v in room[:-1][::-1]]; fig, ax = plt.subplots(figsize=(9, 5.8)); y = np.arange(len(lines))[::-1]
    for i, (n, v) in zip(y, lines):
        c = PURPLE if n == "主な場" else BROWN if v["diff"] < 0 else GRAY
        ax.plot([v["low"], v["high"]], [i, i], color=INK, lw=1.2, zorder=3); ax.plot(v["diff"], i, "o", ms=9, color=c, label={"主な場": "主な場", "声をかける割合30%": "決まりを1つ変えた"}.get(n) or ("減る例" if v["diff"] < 0 else None)); ax.text(v["diff"] + .25, i, f"{'+' if v['diff'] > 0 else '−'}{num(abs(v['diff']), 2)}", va="center", fontsize=9.5)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in lines]); ax.set_xlabel("話した相手の差（人）：半分が2人連れの会 − 全員が1人で来た会"); ax.set_xlim(min(v["diff"] for _, v in lines) - .8, 5.4)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("増え方は輪に入れる人数で縮み、2人までなら減る", fontsize=12.5); save(fig, "a3695_rules.png", SRC + "。会1,000回の平均。黒い細い線は幅")


if __name__ == "__main__":
    main()
