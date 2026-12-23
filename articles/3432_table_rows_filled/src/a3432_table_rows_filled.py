"""3432 12の高さの音で直前の3音の並びは1,728通りあるのに、1曲32音の手本20曲では、表は多くても何%しか埋まらないのか？（自動の旋律）

共通の場（場の種3429）を使う。上限は式で出し、本当に埋まる行の数と、新しい曲で使う並びが表にある割合を数える。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(342901 + i for i in range(5))
COLOR = {2: BLUE, 3: ORANGE, 4: GREEN}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(t):
    """割合の組（値・幅の下・幅の上）を%にする。幅の下は0で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), 100 * t[2]]


def pts(t):
    return [100 * x for x in t]


def hit(hand, mel, run=RUN):
    """組ごとの、手本と同じ続きの数と、続きの数"""
    return per_set(*same_run(hand, mel, run))


def by_set(v):
    """旋律ごとの印［組×本］の割合（%）と幅。組を単位にする"""
    return pct(mean_band(np.asarray(v, float).reshape(len(v), -1).mean(1)))


def times(a, b, c, d):
    """（a÷b）は（c÷d）の何倍か"""
    return list(boot_band(lambda p, q, r, s: (p / q) / (r / s), a, b, c, d))


def edge(ax, x, t, **k):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5, **k)


ROWS = NOTES ** 3
NS = (5, 10, 20, 40, 60, 80, 100)
GROUPS = ((0, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1728))


def limit(songs, k=3, length=LEN):
    """式：次の音のある k 音の並びの数÷並びの種類（%）。100を超えることもある"""
    return 100 * songs * (length - k) / NOTES ** k


def filled(hand, k=3):
    """組ごとの、次の音が1つ以上ある行の数"""
    return np.array([len(np.unique(x)) for x in codes(hand, k)[..., :-1].reshape(len(hand), -1)])


def known(hand, new):
    """新しい曲で使う（次の音のある）3音の並びが、手本の表にあるか［組×曲×所］"""
    T = next_table(hand, 3); q = codes(new, 3)[..., :-1] + np.arange(len(hand))[:, None, None] * ROWS
    return T["key"][np.minimum(np.searchsorted(T["key"], q), len(T["key"]) - 1)] == q


def one(hand, other, n):
    r = filled(hand[:, :n]); return r, {"rows": list(mean_band(r)), "filled_pct": pct(mean_band(r / ROWS)), "limit_pct": limit(n), "used_in_table_pct": by_set(known(hand[:, :n], other[:, :SONGS]))}


def start_share(bias=MAIN):
    """式：次の音のある3音の並びが出る割合［1728］（何音目から始まるかを平均）"""
    P = next_share(bias); p = note_share(LEN, bias)[:LEN - 3].mean(0)
    for _ in range(2):
        p = (p.reshape(-1, NOTES)[:, :, None] * P[None]).reshape(-1)
    return p


def main():
    out = checked(); hand, other, u = make_field()
    out["limit"] = {"places_20": 20 * 29, "rows": ROWS, "next_needed_pct": limit(20), "next_not_needed_pct": 100 * 20 * 30 / ROWS, "songs60_places": 60 * 29, "songs60_pct": limit(60), "two_notes_pct": limit(20, 2), "four_notes_pct": limit(20, 4),
                    "one_song_640_places": 637, "one_song_640_pct": limit(1, 3, 640), "all_rows_alike_pct": 100 * (1 - (1 - 1 / ROWS) ** 580)}
    by = {}; keep = {}
    for n in NS:
        keep[n], by[str(n)] = one(hand, other, n)
    out["by_songs"] = by; h = hand[:, :SONGS]; out["two_notes_filled_pct"] = pct(mean_band(filled(h, 2) / NOTES ** 2)); out["four_notes_filled_pct"] = pct(mean_band(filled(h, 4) / NOTES ** 4))
    out["filled_over_limit_pct"] = 100 * by["20"]["filled_pct"][0] / limit(20)
    # 理由の確かめ：出やすい順に並びを分け、埋まった割合と、新しい曲で使われる割合を数える
    p = start_share(); order = np.argsort(-p, kind="stable"); s = np.arange(SETS)[:, None]
    fill = np.zeros((SETS, ROWS), bool); fill[s, codes(h, 3)[..., :-1].reshape(SETS, -1)] = True
    use = np.bincount(codes(other[:, :SONGS], 3)[..., :-1].ravel(), minlength=ROWS)
    out["by_rank"] = [{"from": a + 1, "to": b, "filled_pct": pct(mean_band(fill[:, order[a:b]].mean(1))), "used_pct": float(100 * use[order[a:b]].sum() / use.sum())} for a, b in GROUPS]
    out["bias"] = {nm: one(*make_field(bias=b)[:2], SONGS)[1] for nm, b in (BIAS[0], BIAS[2])}
    out["remake"] = []
    for q in REMAKES:
        a, b, _ = make_field(q); out["remake"].append({"seed": q, **one(a, b, SONGS)[1]})
    dump(out, "a3432_main.json")
    write(RES / "a3432_by_songs.csv", [{"songs": n, "places": n * 29, "limit_pct": by[str(n)]["limit_pct"], "filled_pct": by[str(n)]["filled_pct"][0], "rows": by[str(n)]["rows"][0], "used_in_table_pct": by[str(n)]["used_in_table_pct"][0]} for n in NS])
    write(RES / "a3432_by_rank.csv", [{"rank_from": r["from"], "rank_to": r["to"], "filled_pct": r["filled_pct"][0], "used_pct": r["used_pct"]} for r in out["by_rank"]])
    write(DATA / "a3432_sets.csv", [{"set": i + 1, **{f"rows_{n}songs": int(keep[n][i]) for n in NS}} for i in range(SETS)])

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); ax.plot((0, 100), (0, limit(100)), ls=":", color=INK, label="上限（式：曲の数×29÷1,728）"); ax.axhline(100, color=INK, lw=.8, ls=(0, (1, 4)))
    v = [by[str(n)]["filled_pct"][0] for n in NS]; ax.plot(NS, v, "-o", color=ORANGE, label="数えた、埋まった行の割合")
    ax.plot([20], [limit(20)], "o", mfc="white", mec=INK); ax.text(17.5, limit(20) + 4, f"{round_half_up(limit(20), 1)}%", ha="right"); ax.text(20, by["20"]["filled_pct"][0] - 8, f"{round_half_up(by['20']['filled_pct'][0], 1)}%", ha="center"); ax.text(100, v[-1] - 8, f"{round_half_up(v[-1], 1)}%", ha="center")
    ax.text(63, 92, "60曲で上限が100%を超える", fontsize=9); ax.set(xlabel="手本の曲の数（1曲32音）", ylabel="1,728行のうちの割合（%）", xlim=(0, 105), ylim=(0, 125)); ax.set_yticks(range(0, 121, 20)); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .98))
    ax.set_title("上限は曲の数で決まる。20曲で本当に埋まるのはその約4割"); save(fig, "a3432_limit.png", SRC + "。主の偏り、1,000組の平均")

    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); i = np.arange(len(GROUPS)); a = [r["filled_pct"][0] for r in out["by_rank"]]; b = [r["used_pct"] for r in out["by_rank"]]
    ax.bar(i - .2, a, .38, color=ORANGE, label="この組の行のうち、手本20曲で埋まった割合"); ax.bar(i + .2, b, .38, color="white", ec=ORANGE, hatch="///", label="新しい曲で使う並びのうち、この組の割合")
    for j in i: ax.text(j - .2, a[j] + 1.5, f"{round_half_up(a[j], 1)}", ha="center", fontsize=9.5); ax.text(j + .2, b[j] + 1.5, f"{round_half_up(b[j], 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(i, [f"{r['from']}〜{r['to']}" for r in out["by_rank"]]); ax.set(xlabel="3音の並びを、出やすい順に並べた番号", ylabel="割合（%）", ylim=(0, 112)); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("よく出る並びから埋まり、新しい曲で使うのもそこに集まる")
    save(fig, "a3432_by_rank.png", SRC + "。主の偏り、手本20曲、1,000組の平均。出やすい順は置いた割合の表から計算した")

    # 図3
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); c = [out["bias"]["弱い"], by["20"], out["bias"]["強い"]]; i = np.arange(3)
    for d, q, kw in ((-.2, "filled_pct", dict(color=ORANGE, label="表の1,728行のうち、埋まった割合")), (.2, "used_in_table_pct", dict(color="white", ec=ORANGE, hatch="///", label="新しい曲で使う並びのうち、表にある割合"))):
        ax.bar(i + d, [r[q][0] for r in c], .38, **kw)
        for j, r in enumerate(c): edge(ax, j + d, r[q]); ax.text(j + d, r[q][2] + 1.5, f"{round_half_up(r[q][0], 1)}%", ha="center", fontsize=10)
    ax.axhline(limit(20), color=INK, ls=":", label=f"埋まる割合の上限（式：{round_half_up(limit(20), 1)}%）"); ax.set_xticks(i, ["弱い", "主", "強い"]); ax.set(xlabel="偏りの強さ", ylabel="割合（%）", ylim=(0, 125)); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("埋まる行は少なくても、使う並びの多くは表にある"); save(fig, "a3432_by_bias.png", SRC + "。手本20曲。細い線は95%の幅")


if __name__ == "__main__":
    main()
