"""3696 世話役が10分ごと・5分ごと・2分ごとに、1人でいる人を空きのある輪へ案内すると、1人でいる時間は何%ずつになるかを数える（立ち話の輪）

共通の場（場の種3693）に世話役の案内を足す。行き先を選ぶ乱数だけ、この場面の種（3696）から引く。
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


SRC = "出典：作成者が置いた架空の立ち話の集まり（乱数の種 3693、案内の行き先は 3696）"


def party(every=None, pick="any", k=0, **kw):
    """k は作り直しの番号（0なら主な場）"""
    more = dict(host_every=every, host_pick=pick, extra_seed=369600 + k if k else 3696) if every else {}
    return hold_party(seed=369300 + k if k else FIELD_SEED, **more, **kw)


def look(p, p0=None):
    a, b = circle_size(p); al = alone_pct(p)
    out = {"alone_pct": mean_band(al), "alone_min": mean_band(p["alone"].mean(1)), "met": mean_band(mean_met(p)), "met5": mean_band(mean_met(p, 5)), "speak": mean_band(p["speak"].mean(1)), "circle": ratio_band(a, b)}
    if p0 is not None:
        m, m0 = mean_met(p), mean_met(p0); g = p["guided"]
        out |= {"met_diff": mean_band(m - m0), "guided": mean_band(g), "saved_min_per_guided": float((p0["alone"].sum(1).mean() - p["alone"].sum(1).mean()) / g.mean()) if g.any() else 0.0,
                "runs_not_less_alone": int((al >= alone_pct(p0)).sum()), "runs_fewer_met": int((m < m0).sum())}
    return out


def main():
    p0 = party(); keep = {(e, w): party(e, w) for e in (20, 10, 5, 2, 1) for w in ("any", "small")}
    out = {"none": look(p0), "any": {str(e): look(keep[e, "any"], p0) for e in (20, 10, 5, 2, 1)}, "small": {str(e): look(keep[e, "small"], p0) for e in (20, 10, 5, 2, 1)}}

    def short(k=0, **kw):
        q0 = party(k=k, **kw); r = {"none": look(q0)}
        for e, w in ((10, "any"), (5, "any"), (2, "any"), (5, "small"), (2, "small")):
            r[f"{e}{'' if w == 'any' else 'small'}"] = look(party(e, w, k, **kw), q0)
        return {**{f"alone_{n}": v["alone_pct"][0] for n, v in r.items()}, **{f"met_{n}": v["met"][0] for n, v in r.items()}}
    out["remake"] = {str(369300 + k): short(k) for k in range(1, 6)}; out["rules"] = {n: short(**kw) for n, kw in KINDS.items()}
    span = lambda d: {c: [f(x[c] for x in d.values()) for f in (min, max)] for c in next(iter(d.values()))}
    out["remake_range"], out["rules_range"] = span(out["remake"]), span(out["rules"])
    out["plain_check"] = {f"{e}分ごと・{'どの輪も同じ確率' if w == 'any' else '人数の少ない輪'}": agree(keep[e, w], n, host_every=e, host_pick=w, extra_seed=3696) for e, w, n in ((10, "any", 5), (5, "any", 20), (2, "any", 5), (5, "small", 5), (2, "small", 5))}
    write(out, "a3696_main.json"); print(out["plain_check"])
    flat = lambda n, w, v: {"every_min": n, "pick": w, "guided": v["guided"][0] if "guided" in v else 0.0, **{q: v[q][0] for q in ("alone_pct", "alone_min", "met", "met5", "speak", "circle")}, "saved_min_per_guided": v.get("saved_min_per_guided", "")}
    table(RES / "by_interval.csv", [flat("none", "", out["none"])] + [flat(e, w, v) for w in ("any", "small") for e, v in out[w].items()])
    main_row = {"alone_none": out["none"]["alone_pct"][0], **{f"alone_{e}": out["any"][e]["alone_pct"][0] for e in ("10", "5", "2")}, **{f"alone_{e}small": out["small"][e]["alone_pct"][0] for e in ("5", "2")},
                "met_none": out["none"]["met"][0], **{f"met_{e}": out["any"][e]["met"][0] for e in ("10", "5", "2")}, **{f"met_{e}small": out["small"][e]["met"][0] for e in ("5", "2")}}
    rows = [("主な場", main_row)] + list(out["rules"].items()); table(RES / "rules.csv", [{"case": n, **r} for n, r in rows]); table(RES / "remake.csv", [{"seed": n, **r} for n, r in out["remake"].items()])
    table(DATA / "by_minute.csv", [{"minute": m + 1, "alone_pct_none": float(a), "alone_pct_every_5": float(b)} for m, (a, b) in enumerate(zip(*[(PEOPLE - q["inside"]).mean(0) * 100 / PEOPLE for q in (p0, keep[5, "any"])]))])

    es = ("10", "5", "2"); names = ["案内なし"] + [f"{e}分ごと" for e in es]; fig, ax = plt.subplots(figsize=(8.4, 4.7))
    for i, v in enumerate([out["none"]] + [out["any"][e] for e in es]):
        q = v["alone_pct"]; ax.bar(i, q[0], .58, color=BLUE if i == 0 else ORANGE, label=("案内なし", "世話役が輪へ案内する")[i] if i < 2 else None); err(ax, i, q); ax.text(i, q[2] + .3, num(q[0], 2) + "%", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_ylim(0, 18); ax.set_ylabel("1人でいる時間（90分に対する%）"); ax.legend(frameon=False); ax.set_title("案内の間隔を詰めるほど、1人でいる時間は短くなる（この場）", fontsize=12.5)
    save(fig, "a3696_alone.png", SRC + "。会1,000回の平均。黒い細い線は幅")

    fig, ax = plt.subplots(figsize=(8.8, 5.2)); n0 = out["none"]
    for w, c, l, dy in (("any", ORANGE, "どの輪も同じ確率で案内", .02), ("small", BROWN, "人数のいちばん少ない輪へ案内", -.55)):
        v = [out[w][e] for e in es]; ax.plot([n0["alone_pct"][0]] + [q["alone_pct"][0] for q in v], [n0["met"][0]] + [q["met"][0] for q in v], "-", color=c, lw=1.2, alpha=.6); ax.plot([q["alone_pct"][0] for q in v], [q["met"][0] for q in v], "o", ms=9, color=c, label=l)
        for e, q in zip(es, v):
            ax.text(q["alone_pct"][0] + (.25 if w == "any" else 0), q["met"][0] + dy, f"{e}分ごと {num(q['met'][0], 1)}人", ha="right" if w == "any" else "center", fontsize=9.5)
    ax.plot(n0["alone_pct"][0], n0["met"][0], "o", ms=10, color=BLUE, label="案内なし"); ax.text(n0["alone_pct"][0] + .25, n0["met"][0] + .14, f"{num(n0['met'][0], 1)}人", ha="right", fontsize=9.5); ax.axhline(n0["met"][0], color=BLUE, lw=.8, alpha=.5)
    ax.set_xlim(17, 2.5); ax.set_ylim(23.8, 30.6); ax.set_xlabel("1人でいる時間（%、右ほど短い）"); ax.set_ylabel("90分で話した相手（人、縦軸は0からではない）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("1人の時間がどちらも減っても、話した相手は案内の仕方で増えも減りもする", fontsize=12)
    save(fig, "a3696_alone_and_met.png", SRC + "。会1,000回の平均")

    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.5)); fig.subplots_adjust(wspace=.27)
    for ax, k, lab, top, nd in ((axs[0], "guided", "案内した延べ人数（1回の会、人）", 262, 1), (axs[1], "saved_min_per_guided", "1人を案内して減る、1人でいる時間（分）", 2.15, 2)):
        for i, e in enumerate(es):
            v = out["any"][e][k]; v = v[0] if k == "guided" else v; ax.bar(i, v, .55, color=ORANGE, label="世話役が輪へ案内する" if i == 0 else None); ax.text(i, v + top * .02, num(v, nd), ha="center")
        ax.set_xticks(range(3)); ax.set_xticklabels(names[1:]); ax.set_ylim(0, top); ax.set_title(lab, fontsize=11.5)
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.suptitle("手間は間隔に合わせて増え、案内1回の効き目はほとんど変わらない（この場）", y=1.02, fontsize=12.5); save(fig, "a3696_work.png", SRC + "。会1,000回の平均")

    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(rows))[::-1]
    for i, (n, r) in zip(y, rows):
        ax.plot([r["alone_5"], r["alone_none"]], [i, i], color=GRAY, lw=1.6, zorder=1); ax.plot(r["alone_none"], i, "o", ms=9, color=BLUE, label="案内なし" if i == y[0] else None); ax.plot(r["alone_5"], i, "o", ms=9, color=ORANGE, label="5分ごとに案内" if i == y[0] else None)
        ax.text(r["alone_none"] + .5, i, num(r["alone_none"], 2), va="center", fontsize=9.5); ax.text(r["alone_5"] - .5, i, num(r["alone_5"], 2), va="center", ha="right", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_xlim(0, 27); ax.set_xlabel("1人でいる時間（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("案内の効き目の大きさは、声をかける割合の置き方で変わる", fontsize=12.5); save(fig, "a3696_rules.png", SRC + "。会1,000回の平均")


if __name__ == "__main__":
    main()
