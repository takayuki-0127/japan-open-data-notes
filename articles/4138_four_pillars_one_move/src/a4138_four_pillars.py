"""4138 ずらすだけで4つの柱に乗る型と、1打をとなりへ動かしてよいときに乗る型の割合"""
import csv, itertools, json, time
from common import *

NO = 4138
SRC = "出典：作成者が置いた架空の型（記事4138）。"
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pm(x, scale=1.0):
    """平均の幅（±1.96×標準誤差）"""
    return R4(half_width(x) * scale)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

PILLAR = pattern(1, 5, 9, 13)


def pillars(x):
    """ずらす拍0〜3ごとの、柱に乗る打の数（4拍ずらすと同じ柱へ戻るので、4通りで全部）"""
    return np.stack([COUNT[turn(x, s) & PILLAR] for s in range(4)], 1)


def moved(x, steps, shift=True):
    """打を1つだけ、steps の拍だけ動かした型のどれか（動かさないのも入れる）で、柱4つに乗るか"""
    full = (lambda v: pillars(v).max(1) == 4) if shift else (lambda v: COUNT[v & PILLAR] == 4)
    ok = full(x)
    for i in range(BEATS):
        for e in sorted({(i + d) % BEATS for d in steps} - {i}):
            can = (x >> i & 1 == 1) & (x >> e & 1 == 0)
            ok = ok | (can & full(np.where(can, (x & ~(1 << i)) | (1 << e), x)))
    return ok


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    near, two, every = (1, -1), (1, -1, 2, -2), range(1, 16)
    rows = []
    for k in (4, 5, 6, 7, 8, 10):
        x = types(k); p = pillars(x); m = moved(x, near)
        rows.append({"hits": k, "types": len(x), "no_shift": pct(p[:, 0] == 4), "shift_only_types": int((p.max(1) == 4).sum()), "shift_only": pct(p.max(1) == 4),
                     "next_beat_types": int(m.sum()), "next_beat": pct(m), "within_2_beats": pct(moved(x, two)), "any_beat": pct(moved(x, every)),
                     "later_only": pct(moved(x, (1,))), "earlier_only": pct(moved(x, (-1,))), "no_shift_next_beat": pct(moved(x, near, False)),
                     "can_miss_all": pct(p.min(1) == 0), "most_on_pillars_mean": R4(p.max(1).mean())})
    out["by_hits"] = rows
    wcsv(RES / "by_hits.csv", rows)

    x = types(8); p = pillars(x); best = p.max(1); no = best < 4; m = moved(x, near)
    out["formula_shift_only_types"] = 4 * math.comb(12, 4) - math.comb(4, 2)
    out["formula_no_shift_types"] = math.comb(12, 4)
    out["any_beat_same_as_three_in_a_column"] = bool(((best >= 3) == moved(x, every)).all())
    out["rest_saved_by_next_beat"] = {"rest_types": int(no.sum()), "saved_types": int((m & no).sum()), "percent": pct(m[no])}
    out["most_on_pillars_8"] = {int(v): pct(best == v) for v in np.unique(best)}
    out["saved_by_most_on_pillars"] = [{"most_on_pillars": v, "types": int((best == v).sum()), "ok_with_next_beat": int(m[best == v].sum()), "percent": pct(m[best == v])} for v in (2, 3, 4)]
    wcsv(DATA / "by_most_on_pillars.csv", out["saved_by_most_on_pillars"])

    # 3打まで乗る型で、足りない柱のとなり（前・後ろの拍）に打があるか
    tri = x[best == 3]; has = np.zeros(len(tri), bool)
    for s in range(4):
        y = turn(tri, s); gone = PILLAR & ~y; one = COUNT[gone] == 1
        has |= one & ((y & (turn(gone, 1) | turn(gone, 15))) > 0)
    out["three_on_pillars_neighbour_has_clap"] = {"percent": pct(has), "same_as_saved": bool((has == m[best == 3]).all())}

    # 1周12拍（数え上げ）
    fine = []
    for beats, step, k in ((12, 3, 6), (12, 4, 6), (16, 4, 8)):
        t = grid(beats); t = t[t.sum(1) == k]; c = np.stack([t[:, i::step].sum(1) for i in range(step)], 1)
        code = (t.astype(np.int64) << np.arange(beats)).sum(1); pil = sum(1 << i for i in range(0, beats, step))
        def full(v):
            return np.any([(v & int(turn(pil, s, beats))) == turn(pil, s, beats) for s in range(step)], axis=0)
        ok = full(code); a = ok.copy()
        for i in range(beats):
            for e in ((i + 1) % beats, (i - 1) % beats):
                can = (code >> i & 1 == 1) & (code >> e & 1 == 0); a |= can & full((code & ~(1 << i)) | (1 << e))
        fine.append({"beats": beats, "pillars": beats // step, "hits": k, "types": len(t), "shift_only": pct(ok), "next_beat": pct(a)})
    out["beats_in_lap"] = fine
    wcsv(RES / "beats_in_lap.csv", fine)

    # ---- 別の作り：集合で、打を1つずつ動かす ----
    a = b = 0
    full = lambda q: any({r, r + 4, r + 8, r + 12} <= q for r in range(4))
    for h in itertools.combinations(range(16), 8):
        s = set(h); c = full(s); a += c
        b += c or any(full((s - {i}) | {j}) for i in h for j in ((i + 1) % 16, (i - 1) % 16) if j not in s)
    out["by_sets"] = {"shift_only_types": a, "next_beat_types": b, "same": a == rows[4]["shift_only_types"] and b == rows[4]["next_beat_types"]}

    # ---- 図1：ずらしても乗らない型を、1打動かして直す ----
    ex = None
    for v in x[(best == 3) & m].tolist():
        if COUNT[v & PILLAR] == 1:                     # 始めは柱に1打しか乗らない型
            ex = v; break
    s = int(pillars(np.array([ex]))[0].argmax())
    for s in range(4):
        y = int(turn(ex, s)); gone = PILLAR & ~y
        if COUNT[gone] != 1: continue
        j = int(gone).bit_length() - 1
        src = next((i for i in ((j - 1) % 16, (j + 1) % 16) if y >> i & 1), None)
        if src is not None: break
    z = (y & ~(1 << src)) | (1 << j)
    out["example"] = {"type": show(ex), "shift": s, "shifted": show(y), "move_from_beat": src + 1, "move_to_beat": j + 1, "moved": show(z)}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for b_ in (1, 5, 9, 13):
        ax.axvspan(b_ - .42, b_ + .42, color=GRAY, alpha=.22, lw=0)
    for yy, t, c in ((2, ex, BLUE), (1, y, BLUE), (0, z, LIGHT)):
        for i in range(BEATS):
            ax.plot(i + 1, yy, "o", ms=14 if t >> i & 1 else 3, color=c if t >> i & 1 else GRAY)
    ax.annotate("", xy=(j + 1, .16), xytext=(src + 1, .84), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    on = [int(COUNT[t & PILLAR]) for t in (ex, y, z)]
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([f"もとの型（柱に{on[0]}打）", f"{s}拍ずらす（柱に{on[1]}打）", f"1打をとなりへ（柱に{on[2]}打）"]); ax.set_ylim(-.5, 2.5)
    ax.set_xticks(range(1, 17)); ax.set_xlabel("拍（灰色の帯が4つの柱、小さい点は打たない拍）"); ax.tick_params(length=0)
    for k_ in ("left", "bottom"): ax.spines[k_].set_visible(False)
    ax.set_title("ずらすだけでは3打まで。となりへ1打動かすと4つそろう")
    save(fig, f"a{NO}_one_type.png", SRC + "ずらさないと柱に1打、ずらすと3打で、1打動かすと4つそろう型のうち、番号がいちばん小さいもの", y=-.06)

    # ---- 図2：打の数ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = np.arange(len(rows))
    for d, key, c, lab in ((-.19, "shift_only", BLUE, "ずらすだけ"), (.19, "next_beat", LIGHT, "ずらして、1打をとなりへ")):
        v = [r[key] for r in rows]; ax.bar(q + d, v, .36, color=c, label=lab)
        for u, w in zip(q, v):
            ax.text(u + d, w + 1.5, f"{round_half_up(w, 1):.1f}", ha="center", fontsize=9)
    ax.set_xticks(q); ax.set_xticklabels([f"{r['hits']}拍" for r in rows]); ax.set_xlabel("1組が1周に打つ拍の数"); ax.set_ylabel("4つの柱の全部に乗る型（%）")
    ax.set_ylim(0, 110); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("1打の直しの効き目は、打つ拍の数で大きく違う")
    save(fig, f"a{NO}_by_hits.png", SRC + "型を全部数え上げた割合")

    # ---- 図3：直し方ごと（8拍の型） ----
    r = rows[4]; names = [("ずらさない", "no_shift"), ("ずらすだけ", "shift_only"), ("ずらさず、1打をとなりへ", "no_shift_next_beat"), ("ずらして、1打を後ろのとなりへだけ", "later_only"),
                          ("ずらして、1打を前か後ろのとなりへ", "next_beat"), ("ずらして、1打を2拍以内へ", "within_2_beats"), ("ずらして、1打をどの拍へでも", "any_beat")]
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = [r[k_] for _, k_ in names]
    ax.barh(range(7), v, .62, color=[BLUE, BLUE] + [LIGHT] * 5)
    for u, w in enumerate(v): ax.text(w + 1, u, f"{round_half_up(w, 1):.1f}%", va="center", fontsize=9.5)
    ax.set_yticks(range(7)); ax.set_yticklabels([n for n, _ in names]); ax.invert_yaxis(); ax.set_xlim(0, 104); ax.set_xlabel("4つの柱の全部に乗る型（%、8拍の型）")
    ax.set_title("ずらすのと、となりへの1打を合わせると約68%")
    save(fig, f"a{NO}_by_rule.png", SRC + "12,870通りを数え上げた割合")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
