"""1691 10件をまとめるとき、来た順に組むか、通る通路の重なる注文どうしで組むかで、1件あたりの道のりはどれだけ違うのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文1組。置き方は品番の順、回り方は通路を全部通り抜ける回り方。
k＝10、1回40品まで、回は日をまたがない。
①来た順 ②通路の重なりで組む：その日の残りの先頭の注文を必ず入れ、続く99件（その日の中だけ）から、
今の回で通る通路に新しく加わる通路の数がいちばん少ない注文を1件ずつ足す（同じなら先に来た注文）。
40品を超える注文は飛ばし、10件になるか入れられる注文がなくなったら閉じる。組まれた注文は残りから除く。
確かめ：見る件数（続く99件）を 9・19・49・199・その日の全部に変える、置き方を出る割合の順にする、k＝5。
この場面は乱数を使わない（場面の種 1691 は使う所がない）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, N_ORDERS, PER_DAY,
                    DAYS, LINE_CAP, N_AISLES)

SEED = 1691
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689。組み方は決まりどおりで乱数を使わない）"
POP = np.array([bin(i).count("1") for i in range(1 << N_AISLES)])


def r4(x):
    return float(round(float(x), 4))


def order_masks(ptr, items, aisle):
    """注文ごとの、品のある通路の集まり（10ビット）"""
    n = len(ptr) - 1
    mask = np.zeros(n, dtype=np.int64)
    oid = np.repeat(np.arange(n), np.diff(ptr))
    np.bitwise_or.at(mask, oid, 1 << (aisle[items - 1] - 1))
    return mask


def batch_overlap(ptr, mask, k=10, window=99, cap=LINE_CAP, per_day=PER_DAY):
    """通路の重なりで組む。返り値：件ごとの回の番号（回の番号は閉じた順）"""
    n = len(ptr) - 1
    lines = np.diff(ptr)
    bid = np.empty(n, dtype=np.int64)
    b = -1
    for d0 in range(0, n, per_day):
        remaining = list(range(d0, min(d0 + per_day, n)))
        while remaining:
            head = remaining[0]
            b += 1
            bid[head] = b
            cur_mask, cur_lines, cnt = int(mask[head]), int(lines[head]), 1
            cand = np.array(remaining[1:1 + window] if window is not None else remaining[1:], dtype=np.int64)
            alive = np.ones(len(cand), dtype=bool)
            chosen = [head]
            while cnt < k and len(cand):
                ok = alive & (cur_lines + lines[cand] <= cap)
                if not ok.any():
                    break
                new = POP[mask[cand] & ~cur_mask & ((1 << N_AISLES) - 1)]
                new = np.where(ok, new, 99)
                j = int(np.argmin(new))          # 同じなら先に来た注文（cand は来た順）
                o = int(cand[j])
                alive[j] = False
                bid[o] = b
                chosen.append(o)
                cur_mask |= int(mask[o]); cur_lines += int(lines[o]); cnt += 1
            cs = set(chosen)
            remaining = [o for o in remaining if o not in cs]
    return bid


def describe(ptr, items, aisle, y, bid, mask, k=10):
    per, tl = per_order_distance(ptr, items, aisle, y, bid)
    nt = int(bid.max()) + 1
    tm = np.zeros(nt, dtype=np.int64)
    np.bitwise_or.at(tm, bid, mask)
    m = POP[tm]
    cnt = np.bincount(bid, minlength=nt)
    ln = np.bincount(bid, weights=np.diff(ptr), minlength=nt)
    return {"per_order_m": r4(per), "trips": nt, "trip_mean_m": r4(tl.mean()), "aisles_per_trip": r4(m.mean()),
            "share_trips_all_aisles": r4((m == N_AISLES).mean()), "orders_per_trip": r4(cnt.mean()),
            "share_trips_under_k": r4((cnt < k).mean()), "lines_per_trip": r4(ln.mean()),
            "m_hist": np.bincount(m, minlength=N_AISLES + 1).tolist()}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    ptr, items = f["ptr"], f["items"]
    lay = {"number": layout_by_number(), "share": layout_by_score(f["p"])}

    res = {}
    rows = []
    bids = {}
    for lname, (a, y) in lay.items():
        mask = order_masks(ptr, items, a)
        for k in (10, 5):
            fifo = batch_fifo(ptr, k)
            r_f = describe(ptr, items, a, y, fifo, mask, k)
            res[f"{lname}_k{k}_fifo"] = r_f
            rows.append({"layout": lname, "k": k, "method": "fifo", "window": "", **{x: v for x, v in r_f.items() if x != "m_hist"}})
            windows = (99,) if (lname != "number" or k != 10) else (9, 19, 49, 99, 199, None)
            for wnd in windows:
                bo = batch_overlap(ptr, mask, k=k, window=wnd)
                r_o = describe(ptr, items, a, y, bo, mask, k)
                key = f"{lname}_k{k}_overlap_w{wnd if wnd is not None else 'day'}"
                res[key] = r_o
                rows.append({"layout": lname, "k": k, "method": "overlap", "window": wnd if wnd is not None else "day",
                             **{x: v for x, v in r_o.items() if x != "m_hist"}})
                if lname == "number" and k == 10:
                    bids[wnd] = bo
            if lname == "number" and k == 10:
                bids["fifo"] = fifo
            base_o = res[f"{lname}_k{k}_overlap_w99"]
            res[f"{lname}_k{k}_cut_pct"] = r4(100 * (1 - base_o["per_order_m"] / r_f["per_order_m"]))
    for r in rows:
        r["cut_pct_vs_fifo"] = r4(100 * (1 - r["per_order_m"] / res[f"{r['layout']}_k{r['k']}_fifo"]["per_order_m"]))
    pd.DataFrame(rows).to_csv(RES / "conditions.csv", index=False)

    # 既定（品番の順・k＝10・続く99件）で、組まれた回が来た順からどれだけ離れた注文を含むか（来た順の番号の差）
    bo = bids[99]
    first_pos = pd.Series(np.arange(N_ORDERS)).groupby(bo).min()
    spread = pd.Series(np.arange(N_ORDERS)).groupby(bo).agg(lambda s: s.max() - s.min())
    lines = np.diff(ptr)
    pd.DataFrame({"order": np.arange(1, N_ORDERS + 1), "day": np.arange(N_ORDERS) // PER_DAY + 1, "lines": lines,
                  "aisle_mask_number_order": order_masks(ptr, items, lay["number"][0]),
                  "trip_fifo": bids["fifo"] + 1, "trip_overlap_w99": bo + 1}).to_csv(DATA / "field_orders_trips.csv", index=False)

    out = {"field_check": {"got": got, "all_match": ok}, "results": res,
           "overlap_w99_order_span": {"mean": r4(spread.mean()), "median": r4(spread.median()), "max": int(spread.max())},
           "seeds": {"field": 1689, "scene": SEED, "scene_seed_used": False}}
    with open(RES / "a1691_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    nb, sb = res["number_k10_fifo"], res["number_k10_overlap_w99"]

    # 図1：既定の2通りと、置き方を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.36
    xs = np.arange(2)
    for i, (meth, col, lab) in enumerate((("fifo", GRAY, "①来た順"), ("overlap_w99", BLUE, "②通路の重なりで組む"))):
        v = [res[f"{l}_k10_{meth}"]["per_order_m"] for l in ("number", "share")]
        bars = ax.bar(xs + (i - 0.5) * w, v, w, color=col, label=lab)
        for b, vv in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, vv + 0.4, f"{vv:.4f}m", ha="center", fontsize=9)
    for j, l in enumerate(("number", "share")):
        ax.text(xs[j], res[f"{l}_k10_fifo"]["per_order_m"] + 2.6, f"{res[f'{l}_k10_cut_pct']:.4f}%減",
                ha="center", color=ORANGE, fontsize=11)
    ax.set_xticks(xs, ["品番の順に置く（既定）", "出る割合の順に置く（確かめ）"])
    ax.set_ylim(0, 36)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("10件まとめの組み方：1件あたりの道のり（場の注文）")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    save(fig, "a1691_per_order_methods.png", SRC)

    # 図2：1回に通る通路の数の分かれ方
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    mm = np.arange(N_AISLES + 1)
    for i, (r, col, lab) in enumerate(((nb, GRAY, "①来た順"), (sb, BLUE, "②通路の重なりで組む"))):
        h = np.array(r["m_hist"]) / r["trips"] * 100
        ax.bar(mm + (i - 0.5) * w, h, w, color=col, label=f"{lab}（平均 {r['aisles_per_trip']:.4f}本）")
    ax.set_xticks(mm[1:])
    ax.set_xlim(0.3, 10.7)
    ax.set_ylim(0, 72)
    ax.set_xlabel("1回に通る通路の数（本）")
    ax.set_ylabel("回の割合（%）")
    ax.set_title("10件まとめの1回に通る通路の数（品番の順に置く）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1691_aisles_per_trip.png", SRC)

    # 図3：見る件数を変えると
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = ["来た順"] + [f"続く{w_}件" for w_ in (9, 19, 49, 99, 199)] + ["その日の全部"]
    keys = ["number_k10_fifo"] + [f"number_k10_overlap_w{w_}" for w_ in (9, 19, 49, 99, 199)] + ["number_k10_overlap_wday"]
    v = [res[k_]["per_order_m"] for k_ in keys]
    cols = [GRAY] + [LIGHT] * 3 + [BLUE] + [LIGHT] * 2
    bars = ax.bar(range(len(v)), v, color=cols)
    for b, vv in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, vv + 0.4, f"{vv:.4f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(v)), labels, rotation=25, ha="right")
    ax.set_xlabel("②で、先頭の注文に続けて選ぶ元にする件数（その日の中だけ）")
    ax.set_ylim(0, 29)
    ax.set_ylabel("1件あたりの道のり（m）")
    ax.set_title("通路の重なりで組むとき、選ぶ元の件数を変えると（k＝10）")
    save(fig, "a1691_window.png", SRC, y=-0.15)

    print(json.dumps({k_: {x: v_ for x, v_ in r.items() if x != "m_hist"} if isinstance(r, dict) else r
                      for k_, r in res.items()}, ensure_ascii=False)[:4000])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
