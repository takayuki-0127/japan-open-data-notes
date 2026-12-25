"""3693 40人が90分、立ったまま話す架空の集まりで、輪の人数の平均と、1人でいる時間の割合を数える（立ち話の輪）

共通の場（場の種3693）のまま。決まりを1つだけ変えた確かめと、作り直し5通りも数える。
"""
import csv, json
from common import *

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


def basic(p):
    a, b = circle_size(p)
    return {"circle": ratio_band(a, b), "alone_pct": mean_band(alone_pct(p)), "alone_min": mean_band(p["alone"].mean(1)), "met": mean_band(mean_met(p)),
            "met5": mean_band(mean_met(p, 5)), "speak": mean_band(p["speak"].mean(1)), "circles": mean_band(p["circles"].mean(1))}


def main():
    p = hold_party(); a, b = circle_size(p); a5, b5 = circle_size(p, 5); each = a / b; al = alone_pct(p)
    c = p["size_count"].sum(0)[2:9]; by_min = (PEOPLE - p["inside"]).mean(0) * 100 / PEOPLE; size_min = p["inside"].sum(0) / p["circles"].sum(0)
    q = lambda v: {"min": float(v.min()), "p10": float(q_inv(v, .1)), "p50": float(q_inv(v, .5)), "p90": float(q_inv(v, .9)), "max": float(v.max())}
    out = {"main": basic(p), "after_5min": {"circle": ratio_band(a5, b5), "alone_pct": mean_band((PEOPLE - p["inside"][:, 5:]).mean(1) * 100 / PEOPLE)},
           "size_pct": {str(k + 2): float(v * 100 / c.sum()) for k, v in enumerate(c)}, "size_6_or_more_pct": float(c[4:].sum() * 100 / c.sum()),
           "size_2_or_3_pct": float(c[:2].sum() * 100 / c.sum()),
           "by_party": {"circle": q(each), "alone_pct": q(al)}, "by_person_alone_min": q(p["alone"].ravel()), "alone_pct_at_minute": {str(m): float(by_min[m - 1]) for m in (1, 2, 3, 5, 10, 30, 60, 90)}}
    out["remake"] = {str(369300 + k): {n: v[0] for n, v in basic(hold_party(seed=369300 + k)).items()} for k in range(1, 6)}
    out["remake_range"] = {n: [f(r[n] for r in out["remake"].values()) for f in (min, max)] for n in ("circle", "alone_pct")}
    more = {"4人から分かれる": dict(split_at=4), "分かれる割合10%": dict(split_p=.1), "6人まで入れる": dict(cap=6), "12人まで入れる": dict(cap=12)}
    out["rules"] = {n: {k: v[0] for k, v in basic(hold_party(**kw)).items()} for n, kw in {**KINDS, **more}.items()}
    write(out, "a3693_main.json")
    rows = [("主な場", {k: v[0] for k, v in out["main"].items()})] + list(out["rules"].items())
    table(RES / "rules.csv", [{"rule": n, **r} for n, r in rows]); table(RES / "remake.csv", [{"seed": n, **r} for n, r in out["remake"].items()])
    table(DATA / "circle_sizes.csv", [{"people_in_circle": k + 2, "circle_minutes": int(v), "pct": float(v * 100 / c.sum())} for k, v in enumerate(c)])
    table(DATA / "by_minute.csv", [{"minute": m + 1, "alone_pct": float(by_min[m]), "mean_circle_size": float(size_min[m])} for m in range(MINUTES)])
    table(DATA / "parties.csv", [{"party": r, "mean_circle_size": float(each[r]), "alone_pct": float(al[r])} for r in range(RUNS)])

    fig, ax = plt.subplots(figsize=(8.4, 4.7)); y = c * 100 / c.sum(); ax.bar(range(2, 9), y, .68, color=BLUE, label="共通の場の輪の割合")
    for i, v in enumerate(y):
        ax.text(i + 2 + (.08 if i == 1 else 0), v + .8, num(v, 1) + "%", ha="right" if i == 1 else "center")
    m = out["main"]["circle"][0]; ax.axvline(m, color=INK, lw=1.4, ls=":", label=f"平均 {num(m, 2)}人"); ax.set_ylim(0, 46); ax.set_xlabel("輪の人数（人）"); ax.set_ylabel("輪全体に対する割合（%）")
    ax.legend(frameon=False); ax.set_title("平均は約3人でも、この場でいちばん多いのは2人の輪"); save(fig, "a3693_sizes.png", SRC + "。会1,000回・90分の輪を1つずつ数えた。1人の人は入れない")

    fig, axs = plt.subplots(2, 1, figsize=(8.4, 6), sharex=True); x = np.arange(1, MINUTES + 1)
    axs[0].plot(x, by_min, color=BLUE, lw=2, label="1,000回の平均"); axs[0].axhline(out["main"]["alone_pct"][0], color=INK, ls=":", lw=1.2, label=f"90分の平均 {num(out['main']['alone_pct'][0], 2)}%")
    axs[1].plot(x, size_min, color=BLUE, lw=2, label="1,000回の平均"); axs[1].axhline(m, color=INK, ls=":", lw=1.2, label=f"90分の平均 {num(m, 2)}人")
    axs[0].set_ylim(0, 36); axs[1].set_ylim(0, 4); axs[0].set_ylabel("1人でいる人（%）"); axs[1].set_ylabel("輪の人数の平均（人）"); axs[1].set_xlabel("始まってからの分"); axs[1].set_xlim(0, 90)
    axs[0].legend(frameon=False); axs[1].legend(frameon=False, loc="lower right"); axs[0].set_title("1人でいる人が多いのは、全員が1人で始まる最初の数分だけ（この場）"); save(fig, "a3693_by_minute.png", SRC)

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.3)); fig.subplots_adjust(wspace=.28)
    for ax, v, mm, lab, un, w in ((axs[0], each, m, "会ごとの、輪の人数の平均（人）", "人", .05), (axs[1], al, out["main"]["alone_pct"][0], "会ごとの、1人でいる時間の割合（%）", "%", .5)):
        lo = np.floor(v.min() / w) * w; ax.hist(v, bins=np.arange(lo, v.max() + 2 * w, w), color=LIGHT, edgecolor="white", label="会1,000回"); ax.axvline(mm, color=BLUE, lw=2, label=f"平均 {num(mm, 2)}{un}")
        ax.set_xlabel(lab); ax.set_ylabel("会の数"); ax.set_ylim(0, ax.get_ylim()[1] * 1.22); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("同じ決まりでも、1回の会の値は平均からこれだけずれる", y=.98); save(fig, "a3693_parties.png", SRC)

    fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.2), sharey=True); fig.subplots_adjust(wspace=.1); y = np.arange(len(rows))[::-1]
    for ax, k, lab, top in ((axs[0], "circle", "輪の人数の平均（人）", 4.4), (axs[1], "alone_pct", "1人でいる時間（%）", 28)):
        for i, (n, r) in zip(y, rows):
            ax.plot(r[k], i, "o", ms=9, color=BLUE if n == "主な場" else GRAY, label={"主な場": "主な場", "声をかける割合30%": "決まりを1つ変えた"}.get(n)); ax.text(r[k], i + .24, num(r[k], 2), ha="center", fontsize=9)
        ax.axvline(rows[0][1][k], color=BLUE, lw=.8, alpha=.5); ax.set_xlim(0, top); ax.set_xlabel(lab)
    axs[0].set_ylim(-.6, len(rows) - .3); axs[0].set_yticks(y); axs[0].set_yticklabels([n for n, _ in rows]); axs[0].legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.suptitle("1人でいる時間は、声をかける割合の置き方で大きく動く", y=.96); save(fig, "a3693_rules.png", SRC + "。会1,000回の平均")


if __name__ == "__main__":
    main()
