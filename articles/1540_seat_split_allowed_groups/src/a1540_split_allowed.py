"""1540 並びが取れないときに分かれて座ってよい組の割合を0%から50%に上げると、売れる人数と分かれて座った組はどうなるか
架空のホール（企画62 の共通の場）。seed 1540"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1540_hall as hall

SEED = 1540
R_MAIN = 10000
R_VAR = 1000
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SRC = "出典：架空のホール600席・1公演に来る人数は平均660人（作成者が置いた乱数、seed 1540）"
NO_SINGLE = np.array([0.0, 0.45, 0.10, 0.20]) / 0.75


def run(p, seed=SEED, R=R_MAIN, persons=hall.BASE_PERSONS, probs=hall.PROBS, rule="two", keep_map=False):
    """p：分かれて座ってよい組の割合。rule：two＝2つに分ける（4→2+2、3→2+1、2→1+1）、each＝1人ずつ好きな席"""
    rng = np.random.default_rng(seed)
    n, G = hall.draw_arrivals(rng, R, persons, probs)
    FL = rng.random(G.shape) < p          # 同じ乱数なので、p を上げると前の p の組をふくむ
    H = hall.Hall(R)
    ar = np.arange(R)
    fail = np.zeros((R, 5)); split = np.zeros((R, 5)); came = np.zeros((R, 5))
    same_row = 0; split_total = 0; row_gap = 0
    owner = np.zeros((R, H.nseat), dtype=np.int8) if keep_map else None   # 1：並んで座った席、2：分かれて座った組の席
    for k in range(G.shape[1]):
        for g in range(1, 5):
            reps = ar[G[:, k] == g]
            if len(reps) == 0:
                continue
            came[reps, g] += 1
            has, st, _ = H.best(reps, g)
            H.take(reps[has], st[has], g)
            if keep_map:
                owner[reps[has][:, None], st[has][:, None] + np.arange(g)] = 1
            rf = reps[~has]
            if g >= 2 and len(rf):
                fx = rf[FL[rf, k]]
                parts = [(g + 1) // 2, g // 2] if rule == "two" else [1] * g
                cur = fx
                placed = []
                for q in parts:
                    h2, s2, _ = H.best(cur, q)
                    H.take(cur[h2], s2[h2], q)
                    bad = cur[~h2]
                    if len(bad):
                        for i, (rr, ss, qq) in enumerate(placed):
                            m = np.isin(rr, bad)
                            H.give_back(rr[m], ss[m], qq)
                            placed[i] = (rr[~m], ss[~m], qq)
                    placed.append((cur[h2], s2[h2], q))
                    cur = cur[h2]
                split[cur, g] += 1
                if len(cur):
                    starts = np.stack([ss for (_, ss, _) in placed], 1)
                    rows_ = starts // 30
                    same_row += int((rows_.max(1) == rows_.min(1)).sum())
                    row_gap += int((rows_.max(1) - rows_.min(1)).sum())
                    split_total += len(cur)
                    if keep_map:
                        for (rr, ss, qq) in placed:
                            owner[rr[:, None], ss[:, None] + np.arange(qq)] = 2
                rf = rf[~np.isin(rf, cur)]
            fail[rf, g] += 1
    sold = (H.free == 0).sum(1)
    out = dict(sold=sold, fail=fail, split=split, came=came, same_row=same_row, split_total=split_total, row_gap=row_gap)
    if keep_map:
        out["owner"] = owner
    return out


def r4(x):
    return float(round(float(x), 4))


def summarize(o, R):
    f = o["fail"].mean(0); s = o["split"].mean(0)
    return dict(sold_seats=r4(o["sold"].mean()), fill_rate_pct=r4(o["sold"].mean() / 6), unsold_seats=r4(600 - o["sold"].mean()),
                fail_1=r4(f[1]), fail_2=r4(f[2]), fail_3=r4(f[3]), fail_4=r4(f[4]), fail_2to4=r4(f[2] + f[3] + f[4]),
                split_groups=r4(s[2:].sum()), split_2=r4(s[2]), split_3=r4(s[3]), split_4=r4(s[4]),
                split_persons=r4((o["split"] * np.arange(5)).sum(1).mean()),
                split_same_row_pct=r4(100 * o["same_row"] / o["split_total"]) if o["split_total"] else None,
                split_mean_row_gap=r4(o["row_gap"] / o["split_total"]) if o["split_total"] else None,
                perf_with_split_pct=r4(100 * (o["split"].sum(1) > 0).mean()))


def main():
    t0 = time.time()
    rows = []
    keep = {}
    for p in PS:
        o = run(p, keep_map=(p in (0.0, 0.5)))
        if p in (0.0, 0.5):
            keep[p] = o
        rows.append(dict(flex_pct=int(p * 100), **summarize(o, R_MAIN)))
    base = pd.DataFrame(rows)
    b0 = base.iloc[0]
    base["sold_gain"] = (base.sold_seats - b0.sold_seats).round(4)
    base["fail_1_up"] = (base.fail_1 - b0.fail_1).round(4)
    base["fail_2to4_groups_down"] = ((b0.fail_2 + b0.fail_3 + b0.fail_4) - (base.fail_2 + base.fail_3 + base.fail_4)).round(4)
    base.to_csv(RES / "flex_base.csv", index=False)

    var = []
    gi = 0
    for name, kw in [("基本（共通の場）", {}), ("1人の客がいない", dict(probs=NO_SINGLE)),
                     ("来る人数が席の0.9倍", dict(persons=540.0)), ("来る人数が席の1.3倍", dict(persons=780.0)),
                     ("1人の客がいない・来る人数が席の1.3倍", dict(probs=NO_SINGLE, persons=780.0)),
                     ("1人ずつ好きな席に分かれる", dict(rule="each"))]:
        gi += 1
        r = {}
        for p in (0.0, 0.5):
            o = run(p, seed=SEED + 100 * gi, R=R_VAR, **kw)
            r[p] = summarize(o, R_VAR)
        var.append(dict(variant=name, sold_p0=r[0.0]["sold_seats"], sold_p50=r[0.5]["sold_seats"],
                        sold_gain=r4(r[0.5]["sold_seats"] - r[0.0]["sold_seats"]),
                        split_groups_p50=r[0.5]["split_groups"], split_persons_p50=r[0.5]["split_persons"],
                        fail_1_p0=r[0.0]["fail_1"], fail_1_p50=r[0.5]["fail_1"],
                        fail_2to4_p0=r4(r[0.0]["fail_2"] + r[0.0]["fail_3"] + r[0.0]["fail_4"]),
                        fail_2to4_p50=r4(r[0.5]["fail_2"] + r[0.5]["fail_3"] + r[0.5]["fail_4"]),
                        unsold_p0=r[0.0]["unsold_seats"], unsold_p50=r[0.5]["unsold_seats"]))
    var = pd.DataFrame(var)
    var.to_csv(RES / "variants.csv", index=False)

    # 例の1公演（p=50%、分かれて座った組がいる公演のうち最初のもの）
    o5 = keep[0.5]
    i0 = int(np.argmax(o5["split"].sum(1) > 0))
    ow = o5["owner"][i0]
    sec = np.tile(np.array(["左"] * 8 + ["中"] * 14 + ["右"] * 8), 20)
    pd.DataFrame(dict(row=np.repeat(np.arange(1, 21), 30), seat=np.tile(np.arange(1, 31), 20), section=sec,
                      state=np.where(ow == 0, "空き", np.where(ow == 1, "並んで座った組", "分かれて座った組")))).to_csv(DATA / "example_perf_seats_flex50.csv", index=False)

    b5 = base.iloc[-1]
    main = dict(
        setting=dict(seats=600, rows=20, seats_per_row=30, sections=[8, 14, 8], group_share={"1": 0.25, "2": 0.45, "3": 0.10, "4": 0.20},
                     mean_persons=660, split_rule="2つに分ける（4人→2人+2人、3人→2人+1人、2人→1人+1人）。大きい方から、ふだんの選び方で置く",
                     repeats=R_MAIN, variant_repeats=R_VAR, seed=SEED),
        base=base.to_dict(orient="records"),
        compare_0_vs_50=dict(sold_gain=r4(b5.sold_gain), sold_gain_pct_of_seats=r4(100 * b5.sold_gain / 600),
                             split_groups=r4(b5.split_groups), split_persons=r4(b5.split_persons),
                             fail_1_up=r4(b5.fail_1_up), fail_2to4_groups_down=r4(b5.fail_2to4_groups_down),
                             split_persons_over_sold_gain=r4(b5.split_persons / b5.sold_gain),
                             perf_with_split_pct=r4(b5.perf_with_split_pct),
                             split_same_row_pct=r4(b5.split_same_row_pct), split_mean_row_gap=r4(b5.split_mean_row_gap)),
        example=dict(perf_index=i0 + 1, split_groups=int(o5["split"][i0].sum()), sold=int(o5["sold"][i0])),
        variants=var.to_dict(orient="records"),
    )
    (RES / "a1540_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：売れた席の増えと、1人の客の座れなかった増え
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(PS))
    ax.bar(x - 0.2, base.split_persons, 0.38, color=BLUE, label="分かれて座った人数")
    ax.bar(x + 0.2, base.sold_gain, 0.38, color=ORANGE, label="売れた席の増え（0%との差）")
    for i in range(len(PS)):
        ax.text(x[i] - 0.2, base.split_persons[i] + 0.03, f"{base.split_persons[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, base.sold_gain[i] + 0.03, f"{base.sold_gain[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(p * 100)}%" for p in PS])
    ax.set_xlabel("分かれて座ってよい組の割合"); ax.set_ylabel("1公演の平均（人・席）")
    ax.set_ylim(0, base.split_persons.max() * 1.25)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("分かれて座る人は増えても、売れた席はほとんど増えない")
    save(fig, "a1540_split_vs_gain.png", SRC + "。1万回の平均")

    # 図2：座れずに帰った組の内訳（0% と 50%）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["1人", "2人", "3人", "4人"]
    v0 = [b0.fail_1, b0.fail_2, b0.fail_3, b0.fail_4]
    v5 = [b5.fail_1, b5.fail_2, b5.fail_3, b5.fail_4]
    x = np.arange(4)
    ax.bar(x - 0.2, v0, 0.38, color=GRAY, label="分かれてよい組 0%")
    ax.bar(x + 0.2, v5, 0.38, color=BLUE, label="分かれてよい組 50%")
    for i in range(4):
        ax.text(x[i] - 0.2, v0[i] + 0.15, f"{v0[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.2, v5[i] + 0.15, f"{v5[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([l + "の組" for l in labs])
    ax.set_ylabel("座れずに帰った組（1公演の平均）"); ax.set_ylim(0, max(v0 + v5) * 1.18)
    ax.legend(frameon=False)
    ax.set_title("分かれて座る組が増えた分、1人の客が座れずに帰る")
    save(fig, "a1540_fail_by_size.png", SRC + "。1万回の平均")

    # 図3：置き方を変えたときの、売れた席の増え（0%→50%）
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    y = np.arange(len(var))[::-1]
    ax.barh(y, var.sold_gain.clip(lower=0), color=BLUE, height=0.55)
    for yy, v in zip(y, var.sold_gain):
        ax.text(max(v, 0) + 0.15, yy, f"{v:+.3f}席", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(var.variant, fontsize=9)
    ax.set_xlim(0, max(var.sold_gain.max() * 1.25, 1)); ax.set_xlabel("分かれてよい組を0%→50%にしたときの、売れた席の増え（1公演の平均）")
    ax.set_title("1人の客がいないと、分かれて座れることが効く")
    save(fig, "a1540_variants.png", SRC + f"。置き方ごとに{R_VAR:,}回の平均（基本の行も{R_VAR:,}回で数え直した値）")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
