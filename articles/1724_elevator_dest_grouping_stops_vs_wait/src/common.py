"""共通：フォント・保存先と、企画77「エレベーターの待ちの落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり）"""
from pathlib import Path
import logging, warnings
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


# ---- 企画77の共通の場 ----
import numpy as np

FIELD_SEED = 1713            # 共通の場を作る乱数の種（企画の最初の記事番号）
TOP = 12                     # 地上12階
CAP = 16                     # 定員
FLOOR_T = 20                 # 1階分の移動（0.1秒の刻みで20＝2.0秒）
DOOR_T = 60                  # 扉の開け閉め（6.0秒）
PER_T = 10                   # 乗る人・降りる人1人（1.0秒）
DEPART_T = 80                # 朝の1階：最初の人が乗ってから出発まで（8.0秒）
HOUR = 36000                 # 1時間＝36,000刻み
DAYS = 30


def draw_morning_day(rng):
    t = np.floor(rng.random(880) * HOUR).astype(np.int64)
    d = rng.integers(2, 13, 880)
    o = np.argsort(t, kind="stable")
    return t[o], d[o]


def draw_noon_day(rng):
    tu = np.floor(rng.random(300) * HOUR).astype(np.int64)
    du = rng.integers(2, 13, 300)
    td = np.floor(rng.random(330) * HOUR).astype(np.int64)
    od = np.repeat(np.arange(2, 13), 30)
    ti = np.floor(rng.random(110) * HOUR).astype(np.int64)
    oi = np.empty(110, dtype=np.int64); di = np.empty(110, dtype=np.int64)
    for k in range(110):
        a = int(rng.integers(2, 13)); b = int(rng.integers(2, 13))
        while b == a:
            b = int(rng.integers(2, 13))
        oi[k] = a; di[k] = b
    t = np.concatenate([tu, td, ti])
    org = np.concatenate([np.ones(300, dtype=np.int64), od, oi])
    dst = np.concatenate([du, np.ones(330, dtype=np.int64), di])
    o = np.argsort(t, kind="stable")
    return t[o], org[o], dst[o]


def draw_peak_day(rng):
    ta = np.floor(rng.random(550) * 30000).astype(np.int64)
    ta = np.where(ta >= 24000, ta + 6000, ta)
    tb = 24000 + np.floor(rng.random(330) * 6000).astype(np.int64)
    d = rng.integers(2, 13, 880)
    t = np.concatenate([ta, tb])
    o = np.argsort(t, kind="stable")
    return t[o], d[o]


def make_field(seed=FIELD_SEED, days=DAYS, peak=True):
    """場（種1713）：朝30日 → 昼30日 → 朝の山30日 の順に引く"""
    rng = np.random.default_rng(seed)
    morning = [draw_morning_day(rng) for _ in range(days)]
    noon = [draw_noon_day(rng) for _ in range(days)]
    pk = [draw_peak_day(rng) for _ in range(days)] if peak else None
    return {"morning": morning, "noon": noon, "peak": pk}


# ---------------- 朝の回り方 ----------------
def simulate_morning_day(times, dests, ncars=4, depart_t=DEPART_T, dest_limit=None, queue_first=False):
    """朝1日分。dest_limit=None は既定（番号の若い開いたかごに乗る）。
    dest_limit=k は場面12（行き先でまとめる。乗っている人の行き先の階が k より少ないかごに入れる）。
    返り値：人ごとの (乗った時刻, 出発時刻, 着いた時刻)、かごの回の記録"""
    n = len(times)
    board = np.full(n, -1, dtype=np.int64); dep = np.full(n, -1, dtype=np.int64); arr = np.full(n, -1, dtype=np.int64)
    # かごの状態：open（1階で扉を開けている）, 乗っている人, 出発の時刻, 戻る時刻
    is_open = [True] * ncars
    riders = [[] for _ in range(ncars)]
    dep_at = [None] * ncars           # 出発の時刻（最初の人が乗った時刻＋8.0秒）
    back_at = [None] * ncars          # 1階に戻る時刻
    queue = []
    trips = []                         # (出発, 戻り, 人数, 止まる階の数, いちばん上の階)
    i = 0
    def choose(p):
        """乗るかごを決める（なければ None）"""
        if dest_limit is None:
            for c in range(ncars):
                if is_open[c] and len(riders[c]) < CAP:
                    return c
            return None
        dp = dests[p]
        for c in range(ncars):   # ① 同じ行き先の人が乗っている
            if is_open[c] and len(riders[c]) < CAP and any(dests[q] == dp for q in riders[c]):
                return c
        for c in range(ncars):   # ② 人が乗っていて、行き先の階が k より少ない
            if is_open[c] and 0 < len(riders[c]) < CAP and len({int(dests[q]) for q in riders[c]}) < dest_limit:
                return c
        for c in range(ncars):   # ③ 空のかご
            if is_open[c] and len(riders[c]) == 0:
                return c
        return None

    def put(c, p, t):
        riders[c].append(p); board[p] = t
        if dep_at[c] is None:
            dep_at[c] = t + depart_t
        if len(riders[c]) >= CAP:
            dep_at[c] = t

    def serve_queue(t):
        nonlocal queue
        keep = []
        for p in queue:
            c = choose(p)
            if c is None:
                keep.append(p)
            else:
                put(c, p, t)
        queue = keep

    def depart(c, t):
        rs = riders[c]
        fl = sorted({int(dests[q]) for q in rs})
        cur, tt = 1, t
        for f in fl:
            tt += (f - cur) * FLOOR_T
            alight = [q for q in rs if dests[q] == f]
            for q in alight:
                arr[q] = tt; dep[q] = t
            tt += DOOR_T + PER_T * len(alight)
            cur = f
        tt += (cur - 1) * FLOOR_T
        trips.append((t, tt, len(rs), len(fl), fl[-1]))
        riders[c] = []; is_open[c] = False; dep_at[c] = None; back_at[c] = tt

    while True:
        cand = []
        if i < n:
            cand.append(int(times[i]))
        for c in range(ncars):
            if back_at[c] is not None:
                cand.append(back_at[c])
            if dep_at[c] is not None:
                cand.append(dep_at[c])
        if not cand:
            break
        t = min(cand)
        # ① 1階に戻ったかごが扉を開ける（A→D）
        for c in range(ncars):
            if back_at[c] == t:
                back_at[c] = None; is_open[c] = True
                serve_queue(t)
        # ② その刻みに来た人
        while i < n and times[i] == t:
            if queue and (dest_limit is None or queue_first):
                queue.append(i)
            else:
                c = choose(i)
                if c is None:
                    queue.append(i)
                else:
                    put(c, i, t)
            i += 1
        # ③ 出発するかご
        for c in range(ncars):
            if dep_at[c] is not None and dep_at[c] <= t and is_open[c] and riders[c]:
                depart(c, t)
        if i >= n and not queue and all(back_at[c] is None for c in range(ncars)) \
                and all(not riders[c] for c in range(ncars)):
            break
    return board, dep, arr, trips


def simulate_morning(days, **kw):
    out = {"wait": [], "dep": [], "arr": [], "dest": [], "trips": []}
    for times, dests in days:
        b, d, a, tr = simulate_morning_day(times, dests, **kw)
        out["wait"].append(b - times); out["dep"].append(d - times); out["arr"].append(a - times)
        out["dest"].append(dests); out["trips"].extend(tr)
    for k in ("wait", "dep", "arr", "dest"):
        out[k] = np.concatenate(out[k])
    out["trips"] = np.array(out["trips"], dtype=np.int64)
    return out


# ---- 昼の回り方（企画77の12本で同じもの。レビューで1つの読み方にそろえた） ----
# 読み方：1719 の作りを元に、扉の開いているかごがいま止まっている階も、道がその階へ戻ってきて止まる予定なら
# 止まる予定の階に数える（1716 の作りと30日すべてで同じ結果になる）。動いているかごは、次の階に着くまでの
# 残りの刻み＋次の階からの道で見積もる。止まる予定の階は、道が通る行き先・当てられた呼びの階を1回ずつ数える。
# 扉を閉めて止まっているかごに呼びが2つ以上当てられたら、その階の呼びを先に、なければ先に当たった呼びの階へ。
# both（場面11）は両方のボタンを押す人の印。押した向きの違う呼びもふつうの呼びと同じに当てる。
from collections import deque as _deque
_NF, _ND, _NP, _NCAP, _NTOP, _NHOUR = 20, 60, 10, 16, 12, 36000


class _NoonCar:
    __slots__ = ("floor", "dir", "state", "t_ev", "pas", "assigned", "returning", "idle_since", "tot")

    def __init__(self):
        self.floor, self.dir, self.state, self.t_ev = 1, 0, "idle", None
        self.pas = []            # 乗っている人の番号
        self.assigned = []       # 当てられた呼び (階, 向き)
        self.returning = False   # 1階へ戻る途中（park_lobby のときだけ）
        self.idle_since = 0
        self.tot = 0             # いまの止まる1回で乗り降りした人数


def sim_noon_core(t_arr, org, dst, ncars=4, park_lobby=False, both=None, cap=_NCAP, eta_lag=0):
    """昼（上下がまざる時間）。返り値：人ごとの 乗れた刻み・着いた刻み、止まる回数（扉を開けた回数。止まる時間が
    終わってから向きを変えて乗せるのは同じ回）、扉を閉めて止まっていた時間（階ごと、12:00〜13:00 の中だけ、刻み）、
    stats（empty_stops：だれも乗り降りしなかった止まる回、empty_at_open：扉を開けた時にだれも乗り降りしなかった回、
    both_press：両方のボタンを押した人、both_new_call：それで新しくできた呼び）。
    park_lobby=True で、用のないかごを1階へ戻す（戻る途中も呼びを当てられる。1階では扉を開けずに止まる）。
    eta_lag は確かめ用：動いているかごの見積もりに足す刻み（既定0）"""
    t_l = [int(x) for x in t_arr]; o_l = [int(x) for x in org]; d_l = [int(x) for x in dst]
    n = len(t_l)
    bl = [bool(x) for x in both] if both is not None else [False] * n
    board = [-1] * n; arrive = [-1] * n
    pdir = [1 if d_l[p] > o_l[p] else -1 for p in range(n)]
    queues = {(f, d): _deque() for f in range(1, _NTOP + 1) for d in (1, -1)}
    call = {(f, d): -1 for f in range(1, _NTOP + 1) for d in (1, -1)}
    cars = [_NoonCar() for _ in range(ncars)]
    idle_time = [0] * (_NTOP + 1)
    stats = {"stops": 0, "empty_stops": 0, "empty_at_open": 0, "both_press": 0, "both_new_call": 0}
    left = n

    def useful(car):
        s = {d_l[p] for p in car.pas}
        for f, _ in car.assigned:
            s.add(f)
        return s

    def ahead_behind(car, f, d):
        s = useful(car)
        return any((x - f) * d > 0 for x in s), any((x - f) * d < 0 for x in s)

    def eta(car, c, cd, t):
        """いちばん早く着ける時刻の見積もり（刻み）"""
        if car.state == "idle":
            return abs(car.floor - c) * _NF
        d, p, extra = car.dir, car.floor, car.t_ev - t
        if car.state == "move":
            extra += eta_lag
        incl = car.state == "move"      # 動いているかごは次の階（car.floor）に着く前なので、その階も道に入る
        S = useful(car)
        S2 = S | {c}
        visited = set()

        def walk(a, b, inc_a):
            if a == b:
                if inc_a:
                    visited.add(a)
                return
            step = 1 if b > a else -1
            visited.update(range(a if inc_a else a + step, b + step, step))

        if cd == d and ((c - p) * d > 0 or (incl and c == p)):
            dist = abs(c - p)
            walk(p, c, incl)
        else:
            c1 = [x for x in S2 if (x - p) * d > 0 or (incl and x == p)]
            t1 = (max(c1) if d > 0 else min(c1)) if c1 else p
            walk(p, t1, incl)
            if cd == -d:
                dist = abs(t1 - p) + abs(t1 - c)
                walk(t1, c, False)
            else:
                c2 = [x for x in S2 if (x - t1) * (-d) > 0]
                t2 = (min(c2) if d > 0 else max(c2)) if c2 else t1
                walk(t1, t2, False)
                walk(t2, c, False)
                dist = abs(t1 - p) + abs(t1 - t2) + abs(c - t2)
        visited.discard(c)
        # 扉の開いているかごのいまの階は、道がその階へ戻ってくるときだけ visited に入る（そのときは止まる予定に数える）
        return extra + dist * _NF + len(S & visited) * _ND

    def wake(car, t):
        if car.state == "idle":
            lo, hi = max(car.idle_since, 0), min(t, _NHOUR)
            if hi > lo:
                idle_time[car.floor] += hi - lo

    def assign(key, t, cur_idx):
        best, bt = -1, None
        for k, car in enumerate(cars):
            e = eta(car, key[0], key[1], t)
            if bt is None or e < bt:
                best, bt = k, e
        call[key] = best
        car = cars[best]
        car.assigned.append(key)
        car.returning = False
        if car.state == "idle" and car.t_ev is None:
            car.t_ev = t if best > cur_idx else t + 1   # ②でまだ順の来ていないかごはこの刻み、済んだかごは次の刻み

    def clear_or_reassign(key, t, cur_idx):
        owner = call[key]
        if owner >= 0 and key in cars[owner].assigned:
            cars[owner].assigned.remove(key)
        call[key] = -1
        if queues[key]:              # 乗り残しが出たら当て直す
            assign(key, t, cur_idx)

    def leave(car):
        if car.tot == 0:
            stats["empty_stops"] += 1

    def do_stop(k, car, f, d, t):
        nonlocal left
        stats["stops"] += 1
        wake(car, t)
        car.state, car.floor, car.dir = "open", f, d
        out = [p for p in car.pas if d_l[p] == f]
        if out:
            car.pas = [p for p in car.pas if d_l[p] != f]
            for p in out:
                arrive[p] = t
            left -= len(out)
        q = queues[(f, d)]
        b = 0
        while q and len(car.pas) < cap:
            p = q.popleft(); car.pas.append(p); board[p] = t; b += 1
        car.t_ev = t + _ND + _NP * (len(out) + b)
        car.tot = len(out) + b
        if car.tot == 0:
            stats["empty_at_open"] += 1
        if call[(f, d)] >= 0:
            clear_or_reassign((f, d), t, k)

    def go_idle(car, f, t):
        if park_lobby and f > 1:
            car.state, car.floor, car.dir, car.t_ev, car.returning = "move", f - 1, -1, t + _NF, True
        else:
            car.state, car.floor, car.dir, car.t_ev, car.returning = "idle", f, 0, None, False
            car.idle_since = t

    i = 0
    while left > 0:
        t = min([car.t_ev for car in cars if car.t_ev is not None] + ([t_l[i]] if i < n else []))
        # ① その刻みに来た人（引いた順）
        while i < n and t_l[i] == t:
            p = i; i += 1
            f, d = o_l[p], pdir[p]
            done = False
            if not queues[(f, d)]:
                for car in cars:
                    if car.state == "open" and car.floor == f and car.dir == d and len(car.pas) < cap:
                        car.pas.append(p); board[p] = t; car.t_ev += _NP; car.tot += 1; done = True
                        break
            if not done:
                queues[(f, d)].append(p)
                if call[(f, d)] < 0:
                    assign((f, d), t, -1)
            if bl[p] and 1 < f < _NTOP:     # 両方のボタン：向きの違う呼びも作る（その向きの扉が開いていれば作らない）
                stats["both_press"] += 1
                k2 = (f, -d)
                if call[k2] < 0 and not any(c.state == "open" and c.floor == f and c.dir == -d for c in cars):
                    stats["both_new_call"] += 1
                    assign(k2, t, -1)
        # ② かご A→D
        for k, car in enumerate(cars):
            if car.t_ev != t:
                continue
            if car.state == "move":            # 階に着いた
                f, d = car.floor, car.dir
                here = any(d_l[p] == f for p in car.pas)
                ah, bh = ahead_behind(car, f, d)
                if here or (f, d) in car.assigned:
                    do_stop(k, car, f, d, t)
                elif (f, -d) in car.assigned and not ah:
                    do_stop(k, car, f, -d, t)
                elif not ah and not bh:
                    if car.returning and f > 1:
                        car.floor, car.t_ev = f - 1, t + _NF
                    else:
                        go_idle(car, f, t)
                elif not ah:
                    car.dir = -d; car.floor, car.t_ev = f - d, t + _NF
                else:
                    car.floor, car.t_ev = f + d, t + _NF
            elif car.state == "open":          # 止まる時間が終わった
                f, d = car.floor, car.dir
                ah, bh = ahead_behind(car, f, d)
                q2 = queues[(f, -d)]
                if ah:
                    leave(car)
                    car.state, car.floor, car.t_ev = "move", f + d, t + _NF
                elif call[(f, -d)] == k:       # 反対の向きの呼びが自分に当てられている：向きを変えて乗せる（扉の6.0秒は足さない）
                    car.dir = -d
                    b = 0
                    while q2 and len(car.pas) < cap:
                        p = q2.popleft(); car.pas.append(p); board[p] = t; b += 1
                    car.tot += b
                    car.t_ev = t + _NP * b
                    clear_or_reassign((f, -d), t, k)
                elif bh:
                    leave(car)
                    car.dir = -d
                    car.state, car.floor, car.t_ev = "move", f - d, t + _NF
                else:
                    leave(car)
                    go_idle(car, f, t)
            else:                              # 扉を閉めて止まっているかごに呼びが当てられた
                if not car.assigned:
                    car.t_ev = None
                    continue
                f = car.floor
                here = [a for a in car.assigned if a[0] == f]
                if here:
                    do_stop(k, car, f, here[0][1], t)
                else:
                    wake(car, t)
                    c = car.assigned[0][0]
                    d = 1 if c > f else -1
                    car.state, car.dir, car.floor, car.t_ev = "move", d, f + d, t + _NF
    for car in cars:
        wake(car, _NHOUR)
    return (np.array(board, dtype=np.int64), np.array(arrive, dtype=np.int64), stats["stops"],
            np.array(idle_time), stats)


def simulate_noon_day(times, orgs, dests, ncars=4, both=None):
    """昼1日分。both は両方のボタンを押す人の印（場面11）。返り値：board・arr（刻み）・stats"""
    b, a, _, _, st = sim_noon_core(times, orgs, dests, ncars=ncars, both=both)
    return b, a, st


def simulate_noon(days, both_list=None, **kw):
    out = {"wait": [], "arr": [], "org": [], "dest": [], "stops": [], "empty_stops": [], "both_press": [], "both_new_call": [], "empty_at_open": []}
    for k, (times, orgs, dests) in enumerate(days):
        b, a, st = simulate_noon_day(times, orgs, dests, both=None if both_list is None else both_list[k], **kw)
        out["wait"].append(b - times); out["arr"].append(a - times); out["org"].append(orgs); out["dest"].append(dests)
        for k2 in ("stops", "empty_stops", "empty_at_open", "both_press", "both_new_call"):
            out[k2].append(st[k2])
    for k in ("wait", "arr", "org", "dest"):
        out[k] = np.concatenate(out[k])
    for k2 in ("stops", "empty_stops", "empty_at_open", "both_press", "both_new_call"):
        out[k2] = np.array(out[k2])
    return out
