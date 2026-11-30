"""共通：フォント・保存先・企画77の共通の場（架空の事務所の建物・エレベーター4台）・朝の回り方・昼の回り方"""
from pathlib import Path
import logging, warnings
import numpy as np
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
FIELD_SEED = 1713          # 共通の場を作る乱数（企画の最初の記事番号）
TOP, PER_FLOOR, DAYS = 12, 80, 30
N_MORNING = 880
N_UP, N_DOWN, N_INTER = 300, 330, 110
N_OUT, N_IN = 550, 330     # 朝の山：山の外・山の中
HOUR = 36000               # 1時間＝36,000刻み（1刻み＝0.1秒）
T_FLOOR, T_DOOR, T_PERSON = 20, 60, 10   # 1階分2.0秒、扉6.0秒、1人1.0秒
CAP, DEPART = 16, 80       # 定員16人、最初の人が乗ってから8.0秒で出発
CARS = "ABCDEF"
FIELD_EXPECTED = {"m1_first3_ticks": [62, 127, 182], "m1_first3_dest": [11, 12, 9], "m1_dest_sum": 6114,
                  "n1_first3_ticks": [22, 24, 62], "n1_first3_from": [1, 10, 1], "n1_first3_to": [4, 7, 7], "p1_in_peak": 330,
                  "wait_mean": 5.483, "wait_gt0_pct": 47.39, "wait_ge30_pct": 2.57, "wait_max": 54.5,
                  "depart_mean": 11.78, "arrive_mean": 37.19, "trips": 5988, "riders_mean": 4.409,
                  "stops_mean": 3.521, "top_mean": 9.865, "cycle_mean": 60.99,
                  "cars3_wait": 11.719, "cars3_ge30_pct": 12.43, "cars5_wait": 2.065, "cars6_wait": 0.592,
                  "peak_wait": 10.233, "peak_ge30_pct": 11.69,
                  "noon_wait": 12.638, "noon_ge30_pct": 10.36, "noon_arrive": 35.94, "noon_stops_per_day": 919.5}


def gen_morning_day(rng, n=N_MORNING):
    """朝1日：来る時刻（8:00 からの刻み、切り捨て）→ 行き先（2〜12階）。時刻の順に並べる（同じ刻みは引いた順）"""
    t = np.floor(rng.random(n) * HOUR).astype(np.int64)
    f = rng.integers(2, TOP + 1, n)
    o = np.argsort(t, kind="stable")
    return t[o], f[o]


def gen_noon_day(rng):
    """昼1日：上る300人の時刻→行き先、下る330人の時刻（出る階は2〜12階に30人ずつ）、階どうし110人の時刻→1人ずつ出る階・行き先"""
    tu = np.floor(rng.random(N_UP) * HOUR).astype(np.int64)
    fu = rng.integers(2, TOP + 1, N_UP)
    td = np.floor(rng.random(N_DOWN) * HOUR).astype(np.int64)
    od = np.repeat(np.arange(2, TOP + 1), N_DOWN // (TOP - 1))
    ti = np.floor(rng.random(N_INTER) * HOUR).astype(np.int64)
    oi = np.empty(N_INTER, np.int64); di = np.empty(N_INTER, np.int64)
    for k in range(N_INTER):
        oi[k] = rng.integers(2, TOP + 1)
        x = rng.integers(2, TOP + 1)
        while x == oi[k]:
            x = rng.integers(2, TOP + 1)
        di[k] = x
    t = np.concatenate([tu, td, ti])
    org = np.concatenate([np.ones(N_UP, np.int64), od, oi])
    dst = np.concatenate([fu, np.ones(N_DOWN, np.int64), di])
    o = np.argsort(t, kind="stable")
    return t[o], org[o], dst[o]


def gen_peak_day(rng):
    """朝の山1日：山の外550人の時刻（24,000以上は6,000を足す）→ 山の中330人の時刻（8:40〜8:50）→ 880人の行き先"""
    a = np.floor(rng.random(N_OUT) * 30000).astype(np.int64)
    a[a >= 24000] += 6000
    b = 24000 + np.floor(rng.random(N_IN) * 6000).astype(np.int64)
    f = rng.integers(2, TOP + 1, N_OUT + N_IN)
    t = np.concatenate([a, b])
    o = np.argsort(t, kind="stable")
    return t[o], f[o]


def make_field():
    """種1713で、朝30日 → 昼30日 → 朝の山30日 の順に引く"""
    rng = np.random.default_rng(FIELD_SEED)
    morning = [gen_morning_day(rng) for _ in range(DAYS)]
    noon = [gen_noon_day(rng) for _ in range(DAYS)]
    peak = [gen_peak_day(rng) for _ in range(DAYS)]
    return {"morning": morning, "noon": noon, "peak": peak}


# ---- 朝の回り方（既定） ----
def sim_morning(t, f, ncars=4, dep=DEPART, cap=CAP):
    """朝の1階から上る人。返り値：人ごとの board（乗った刻み）・depart（かごが1階を出た刻み）・arrive（行き先の階にかごが着いた刻み）、
    かごの回の配列 trips（列：かご, 1階で扉を開けた刻み, 出発の刻み, 乗った人数, 止まる階の数, いちばん上の行き先, 1周の刻み）、
    出発しなかった（扉を開けて待ったまま終わった）かごの扉を開けた刻み open_end。
    同じ刻みの中の順：①1階に戻ったかごが扉を開ける（A→D、列の人を乗せる）②その刻みに来た人（引いた順）③出発するかご"""
    n = len(t)
    board = np.full(n, -1, np.int64); depart = np.full(n, -1, np.int64); arrive = np.full(n, -1, np.int64)
    INF = 1 << 60
    is_open = [True] * ncars; opened = [0] * ncars; first = [INF] * ncars; ret = [INF] * ncars
    pax = [[] for _ in range(ncars)]
    queue = []; qh = 0; trips = []

    fl = f.tolist()

    def go(c, T):
        ps = pax[c]
        cnt = {}
        for p in ps:
            cnt[fl[p]] = cnt.get(fl[p], 0) + 1
        uniq = sorted(cnt)
        cur = T; prev = 1; at = {}
        for u in uniq:
            cur += (u - prev) * T_FLOOR; at[u] = cur; cur += T_DOOR + T_PERSON * cnt[u]; prev = u
        top = uniq[-1]; cur += (top - 1) * T_FLOOR
        for p in ps:
            depart[p] = T; arrive[p] = at[fl[p]]
        trips.append((c, opened[c], T, len(ps), len(uniq), top, cur - T))
        is_open[c] = False; ret[c] = cur; pax[c] = []; first[c] = INF

    def take(c, p, T):
        board[p] = T; pax[c].append(p)
        if first[c] == INF:
            first[c] = T

    tl = t.tolist()
    i = 0
    while True:
        ta = tl[i] if i < n else INF
        tr = min(ret); td = INF
        for c in range(ncars):
            if is_open[c] and pax[c]:
                td = min(td, first[c] + dep)
        T = min(ta, tr, td)
        if T == INF:
            break
        for c in range(ncars):            # ① 戻ったかご
            if ret[c] == T:
                ret[c] = INF; is_open[c] = True; opened[c] = T
                while qh < len(queue) and len(pax[c]) < cap:
                    take(c, queue[qh], T); qh += 1
        while i < n and tl[i] == T:        # ② 来た人
            p = i; i += 1; done = False
            if qh >= len(queue):
                for c in range(ncars):
                    if is_open[c] and len(pax[c]) < cap:
                        take(c, p, T); done = True; break
            if not done:
                queue.append(p)
        for c in range(ncars):            # ③ 出発
            if is_open[c] and pax[c] and (len(pax[c]) >= cap or first[c] + dep <= T):
                go(c, T)
    open_end = [opened[c] for c in range(ncars) if is_open[c]]
    return board, depart, arrive, np.array(trips, dtype=np.int64), open_end


def run_morning(days, ncars=4, dep=DEPART):
    """30日分をまとめて：待ち・出発まで・着くまで（秒）と、かごの回、日ごとの1階に開いたかごのない時間の割合（8:00〜9:00）"""
    W, D, A, TR, NO = [], [], [], [], []
    for t, f in days:
        b, d, a, tr, oe = sim_morning(t, f, ncars, dep)
        W.append(b - t); D.append(d - t); A.append(a - t); TR.append(tr)
        NO.append(no_open_share(tr, oe, ncars))
    return {"wait": np.concatenate(W) / 10, "depart": np.concatenate(D) / 10, "arrive": np.concatenate(A) / 10,
            "trips": np.concatenate(TR), "no_open_share": np.array(NO)}


def no_open_share(trips, open_end, ncars, horizon=HOUR):
    """8:00〜9:00 のうち、1階で扉を開けているかごが1台もない時間の割合（扉を開けた刻みから出発の刻みまでを開いているとする）"""
    cover = np.zeros(horizon + 1, np.int64)
    for c, o, dpt, *_ in trips:
        if o < horizon:
            cover[o] += 1; cover[min(dpt, horizon)] -= 1
    for o in open_end:
        if o < horizon:
            cover[o] += 1
    return float(np.mean(np.cumsum(cover)[:horizon] == 0))


def first_ge(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(q * len(s) - 1e-12))
    return float(s[max(k, 1) - 1])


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


def sim_noon(t, org, dst, ncars=4):
    """昼の1日（共通の場の確かめにだけ使う）。返り値：board（乗れた刻み）・arrive（行き先の階に着いた刻み）・止まる回数"""
    b, a, s, _, _ = sim_noon_core(t, org, dst, ncars=ncars)
    return b, a, s


def check_field(field):
    """共通の場の確かめの値を、この common.py で出した値と並べる"""
    m1t, m1f = field["morning"][0]; n1 = field["noon"][0]; p1t, _ = field["peak"][0]
    r = run_morning(field["morning"]); w = r["wait"]; tr = r["trips"]
    got = {"m1_first3_ticks": m1t[:3].tolist(), "m1_first3_dest": m1f[:3].tolist(), "m1_dest_sum": int(m1f.sum()),
           "n1_first3_ticks": n1[0][:3].tolist(), "n1_first3_from": n1[1][:3].tolist(), "n1_first3_to": n1[2][:3].tolist(),
           "p1_in_peak": int(((p1t >= 24000) & (p1t < 30000)).sum()),
           "wait_mean": float(w.mean()), "wait_gt0_pct": float((w > 0).mean() * 100), "wait_ge30_pct": float((w >= 30).mean() * 100),
           "wait_max": float(w.max()), "depart_mean": float(r["depart"].mean()), "arrive_mean": float(r["arrive"].mean()),
           "trips": int(len(tr)), "riders_mean": float(tr[:, 3].mean()), "stops_mean": float(tr[:, 4].mean()),
           "top_mean": float(tr[:, 5].mean()), "cycle_mean": float(tr[:, 6].mean() / 10)}
    for nc in (3, 5, 6):
        ww = run_morning(field["morning"], nc)["wait"]
        got[f"cars{nc}_wait"] = float(ww.mean())
        if nc == 3:
            got["cars3_ge30_pct"] = float((ww >= 30).mean() * 100)
    wp = run_morning(field["peak"])["wait"]
    got["peak_wait"] = float(wp.mean()); got["peak_ge30_pct"] = float((wp >= 30).mean() * 100)
    W, A, S = [], [], []
    for t, o, d in field["noon"]:
        b, a, s = sim_noon(t, o, d); W.append(b - t); A.append(a - t); S.append(s)
    W = np.concatenate(W) / 10; A = np.concatenate(A) / 10
    got.update({"noon_wait": float(W.mean()), "noon_ge30_pct": float((W >= 30).mean() * 100),
                "noon_arrive": float(A.mean()), "noon_stops_per_day": float(np.mean(S))})
    rows = {}
    for k, v in FIELD_EXPECTED.items():
        g = got[k]
        if isinstance(v, list):
            ok = g == v
        else:
            dec = len(str(v).split(".")[1]) if "." in str(v) else 0
            ok = round(g, dec) == v
        rows[k] = {"expected": v, "got": g, "match": bool(ok)}
    return rows
