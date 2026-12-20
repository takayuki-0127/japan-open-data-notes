"""共通：フォント・保存先・企画123の共通の場（時間指定の入場、場の種2265）"""
from pathlib import Path
import heapq, logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---------------- 企画123 共通の場 ----------------
# 時刻は 9:00 を0とした秒の整数。
FIELD_SEED = 2265
DAYS = 60                         # 60日。d=1..60、(d-1)%7 が5・6の日を休みの日（16日）、ほかを平日（44日）
POOL = 3000                       # 1日ごとに乱数を3,000人分引く（券の番号 j の人に j 行目を使う）
OPEN_S, CLOSE_S = 0, 30600        # 9:00〜17:30
SLOT_S = 1800                     # 枠は30分
N_SLOT = 16                       # 9:00〜16:30 の16枠
CAP = 150                         # 枠の上限（基本は全枠150枚が売り切れ）
NOSHOW_P = 0.08                   # 来ない人（u < 0.08）
ARR_MEAN_MIN, ARR_SD_MIN = -2.0, 5.0       # 来る時刻：枠の始まりから −2＋5z 分
ARR_LO_S, ARR_HI_S = -900, 1799            # 来る時刻のずれの端（−15分〜枠の終わりの1秒前）
ROOM_MEAN_MIN = (8.0, 10.0, 18.0, 12.0, 15.0, 7.0)   # 部屋1〜6の止まる時間の平均（分）。順に回る
SD_PERSON, SD_ROOM = 0.3, 0.3             # 人ごとの係数 exp(0.3zp−0.045)、部屋ごとの振れ exp(0.3zr−0.045)（どちらも平均1）
EXIT_WALK_S = 300                          # 部屋6の後、出口までの通路5分（決まった値）
GATE_S = 5                                 # 入口は1列、5秒に1人（1分12人）
GRID = np.arange(OPEN_S, CLOSE_S + 1, 60)  # 館内の人数を数える時刻：9:00〜17:30 の1分ごと（511点）


def is_holiday(d):
    """d=1..60。(d−1)%7 が5・6 なら休みの日"""
    return (d - 1) % 7 in (5, 6)


def iter_field(seed=FIELD_SEED, days=DAYS, pool=POOL):
    """場：1日ずつ (u, za, zp, zr) を返す（この順に引く。zr は pool×6 を行の順に）"""
    rng = np.random.default_rng(seed)
    for _ in range(days):
        u = rng.random(pool)
        za = rng.standard_normal(pool)
        zp = rng.standard_normal(pool)
        zr = rng.standard_normal((pool, 6))
        yield u, za, zp, zr


def slot_caps(caps=None, n_slot=N_SLOT, cap=CAP):
    return np.full(n_slot, cap, dtype=np.int64) if caps is None else np.asarray(caps, dtype=np.int64)


def tickets(caps, slot_s=SLOT_S):
    """券の番号 j（0から）は枠の順・枠の中の順。返り値：枠の始まり S（秒）、枠の番号"""
    k = np.repeat(np.arange(len(caps)), caps)
    return k * slot_s, k


def offset_s(za, mean_min=ARR_MEAN_MIN, sd_min=ARR_SD_MIN, lo=ARR_LO_S, hi=ARR_HI_S):
    """来る時刻のずれ（秒の整数）：floor((mean+sd×z)×60＋0.5) を [lo, hi] に収める"""
    return np.clip(np.floor((mean_min + sd_min * za) * 60 + 0.5), lo, hi).astype(np.int64)


def room_s(zp, zr, room_mean=ROOM_MEAN_MIN, sd_p=SD_PERSON, sd_r=SD_ROOM):
    """部屋ごとの止まる時間（秒の整数、n×6）：floor(平均×60×exp(sd_p zp − sd_p²/2)×exp(sd_r zr − sd_r²/2)＋0.5)"""
    pf = np.exp(sd_p * zp - sd_p ** 2 / 2)[:, None]
    rf = np.exp(sd_r * zr - sd_r ** 2 / 2)
    return np.floor(np.asarray(room_mean)[None, :] * 60 * pf * rf + 0.5).astype(np.int64)


def gate(ready, gate_s=GATE_S, dur=None, inside_cap=None):
    """入口：ready（入れるようになった時刻）の早い順（同じなら券の番号の順）に1列で通す。
    entry_i = max(ready_i, 前の人の entry + gate_s)。inside_cap があれば、館内の人数（entry ≤ t < exit）が
    上限に達している間は止め、いちばん早く出る人の exit の時刻まで待たせる。返り値は ready と同じ並びの entry"""
    order = np.argsort(ready, kind="stable")
    entry = np.empty_like(ready)
    if inside_cap is None:
        last = -10 ** 9
        r = ready[order]
        out = np.empty_like(r)
        for i in range(len(r)):
            last = r[i] if r[i] > last + gate_s else last + gate_s
            out[i] = last
        entry[order] = out
        return entry
    heap, last = [], -10 ** 9
    for j in order:
        t = max(int(ready[j]), last + gate_s)
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        if len(heap) >= inside_cap:
            t = max(t, heapq.heappop(heap))
            while heap and heap[0] <= t:
                heapq.heappop(heap)
        entry[j] = t; last = t
        heapq.heappush(heap, t + int(dur[j]))
    return entry


def build_day(u, za, zp, zr, caps=None, noshow_p=NOSHOW_P, off=None, rooms=None, gate_s=GATE_S, inside_cap=None,
              slot_s=SLOT_S):
    """1日分を作る。券 j に乱数の j 行目を当て、来た人だけを返す（券の番号の順）。
    返り値 dict：j（券の番号）、slot、S（枠の始まり）、arrive、ready＝max(arrive, S)、entry、rooms（n×6 秒）、
    dur＝部屋の合計＋通路300秒、exit＝entry＋dur"""
    caps = slot_caps(caps)
    S, k = tickets(caps, slot_s)
    n = len(S)
    if n > len(u):
        raise RuntimeError("乱数が足りない")
    come = u[:n] >= noshow_p if np.ndim(noshow_p) == 0 else u[:n] >= np.asarray(noshow_p)[k]
    off = offset_s(za[:n]) if off is None else off[:n]
    rm = room_s(zp[:n], zr[:n]) if rooms is None else rooms[:n]
    j = np.nonzero(come)[0]
    S, k, off, rm = S[j], k[j], off[j], rm[j]
    arrive = S + off
    ready = np.maximum(arrive, S)
    dur = rm.sum(axis=1) + EXIT_WALK_S
    entry = gate(ready, gate_s, dur, inside_cap)
    return dict(j=j, slot=k, S=S, arrive=arrive, ready=ready, entry=entry, rooms=rm, dur=dur, exit=entry + dur)


def count_inside(entry, exit_, grid=GRID):
    """時刻 t に館内にいる人数：entry ≤ t < exit の人数"""
    return np.searchsorted(np.sort(entry), grid, side="right") - np.searchsorted(np.sort(exit_), grid, side="right")


def count_rooms(entry, rooms, grid=GRID):
    """部屋ごとの人数（6×len(grid)）。部屋 r にいる＝entry＋部屋1..r−1 の合計 ≤ t < entry＋部屋1..r の合計"""
    cum = np.concatenate([np.zeros((len(entry), 1), dtype=np.int64), np.cumsum(rooms, axis=1)], axis=1)
    return np.stack([count_inside(entry + cum[:, r], entry + cum[:, r + 1], grid) for r in range(rooms.shape[1])])


def queue_len(ready, entry, grid):
    """入口の待ち：ready ≤ t < entry の人数"""
    return count_inside(ready, entry, grid)


SEC_GRID = np.arange(OPEN_S, CLOSE_S + 1)   # 入口の待ちは1秒ごとに数える


def clear_times(q, n_slot=N_SLOT, slot_s=SLOT_S):
    """枠ごとの「待ちが消えるまで」（秒）：1秒ごとの待ち q（SEC_GRID の上）で、枠の始まり S から S＋slot_s 未満のうち
    待ちが1人以上いた最後の秒＋1 − S。待ちが一度もなければ0"""
    out = []
    for k in range(n_slot):
        seg = q[k * slot_s:(k + 1) * slot_s]
        nz = np.nonzero(seg > 0)[0]
        out.append(int(nz[-1]) + 1 if len(nz) else 0)
    return np.array(out)


def per_minute(times, lo=-900, hi=CLOSE_S):
    """1分ごとの人数：[lo＋60m, lo＋60(m+1)) に入る times の数（来た時刻・入った時刻を数える）"""
    bins = np.arange(lo, hi + 61, 60)
    return np.histogram(times, bins)[0]


def peak(x, grid=GRID):
    """いちばん多い値と、それが初めて出た時刻"""
    i = int(np.argmax(x))
    return int(x[i]), int(grid[i])


FIELD_EXPECTED = {
    "day1_come": 2207, "day1_first3_j": [0, 1, 2], "day1_first3_offset_s": [466, -387, -109],
    "day1_first3_entry_s": [655, 0, 5], "day1_first3_dur_s": [4422, 5247, 3921],
    "day1_first_rooms_s": [404, 358, 912, 1011, 1024, 413],
    "day1_peak_inside": 407, "day1_peak_time_s": 9660, "day1_max_queue": 99, "day1_mean_wait_s": 266.889,
    "mean_come": 2206.917, "mean_dur_min": 75.048, "mean_peak_inside": 400.55, "mean_inside_1030_1630": 344.707,
    "mean_max_queue": 101.617, "mean_wait_s": 273.987, "share_not_done_1730": 0.07403,
}


def field_check(days=DAYS):
    """共通の場の確かめの値を出す（丸める前の値も返す）"""
    come, dur, pk, plateau, mq, wait, late, n_all = [], [], [], [], [], [], 0, 0
    got, raw = {}, {}
    mid = (GRID >= 5400) & (GRID <= 27000)          # 10:30〜16:30
    for d, (u, za, zp, zr) in enumerate(iter_field(days=days), start=1):
        p = build_day(u, za, zp, zr)
        ins = count_inside(p["entry"], p["exit"])
        q = queue_len(p["ready"], p["entry"], SEC_GRID)
        w = p["entry"] - p["ready"]
        if d == 1:
            got.update(day1_come=int(len(p["j"])), day1_first3_j=[int(v) for v in p["j"][:3]],
                       day1_first3_offset_s=[int(v) for v in (p["arrive"] - p["S"])[:3]],
                       day1_first3_entry_s=[int(v) for v in p["entry"][:3]],
                       day1_first3_dur_s=[int(v) for v in p["dur"][:3]], day1_first_rooms_s=[int(v) for v in p["rooms"][0]])
            pv, pt = peak(ins)
            got.update(day1_peak_inside=pv, day1_peak_time_s=pt, day1_max_queue=int(q.max()))
            raw["day1_mean_wait_s"] = float(w.mean())
        come.append(len(p["j"])); dur.extend(p["dur"].tolist()); pk.append(ins.max()); plateau.append(ins[mid].mean())
        mq.append(q.max()); wait.extend(w.tolist())
        late += int((p["exit"] > CLOSE_S).sum()); n_all += len(p["j"])
    raw.update(mean_come=float(np.mean(come)), mean_dur_min=float(np.mean(dur)) / 60, mean_peak_inside=float(np.mean(pk)),
               mean_inside_1030_1630=float(np.mean(plateau)), mean_max_queue=float(np.mean(mq)),
               mean_wait_s=float(np.mean(wait)), share_not_done_1730=late / n_all)
    for key, v in raw.items():
        got[key] = round_half_up(v, 5 if key.startswith("share") else 3)
    return got, raw


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got, raw = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print(json.dumps(raw, ensure_ascii=False))
    print("一致" if got == FIELD_EXPECTED else "不一致", round(time.time() - t0, 1), "秒")
