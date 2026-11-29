"""作成者が置いた架空の動画と、簡単な圧縮の模型（共通の部品）

架空の動画：64×64画素の白黒、1秒あたり12コマ。画素の値は0〜255。
圧縮の模型：
  全体を持つコマ … 8×8画素のかたまりごとに濃淡を波の成分に分け、刻みで丸めて残った値を詰める
  差だけを持つコマ … かたまりごとに前のコマ（圧縮して戻したもの）の中で上下左右2画素以内の
                      いちばん似た所を探し、その場所の番号と、残った差を刻みで丸めた値を詰める
  場面の切りかわり … 探しても差が大きく残るコマ（差の平均が20を超える）は全体を持つコマにする
  大きさ … 丸めた値を可逆に詰めたバイト数（場所の番号も同じく詰める）
画質の点数（作成者が置いた式）：100 − 3 ×（元のコマとの画素の差の二乗平均の平方根）。0〜100で切る。
"""
import zlib
import numpy as np

H = W = 64
B = 8
NB = H // B
FPS = 12
R = 2  # 似た所を探す広さ（上下左右の画素数）
CUT_SAD = 20.0

_k = np.arange(B)
C = np.sqrt(2 / B) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * B))
C[0] /= np.sqrt(2)
_UV = (_k[:, None] + _k[None, :]).astype(float)
_MB = np.kron(np.eye(NB), np.ones((1, B))).astype(np.float32)
OFFS = sorted([(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)], key=lambda o: (abs(o[0]) + abs(o[1]), o))  # 動かない所を先に（同じ似かたなら動かないほうを選ぶ）


def step_of(q):
    """画質の設定 q（大きいほど細かい）から刻みへ：12.5下げるごとに刻みが2倍"""
    return 0.5 * 2 ** ((100 - q) / 12.5)


def qmat(step):
    return step * (1 + 0.5 * _UV)


def to_blocks(x):
    return x.reshape(NB, B, NB, B).transpose(0, 2, 1, 3)


def from_blocks(b):
    return b.transpose(0, 2, 1, 3).reshape(H, W)


def fwd(x):
    return C @ to_blocks(x) @ C.T


def inv(c):
    return from_blocks(C.T @ c @ C)


def pack(qc, mv=None):
    """丸めた値（と場所の番号）を1つにまとめて可逆に詰めたバイト数"""
    raw = qc.reshape(NB * NB, B * B).T.astype(np.int16).tobytes()
    if mv is not None:
        raw = mv.astype(np.int8).tobytes() + raw
    return len(zlib.compress(raw, 6))


def score(a, b):
    rms = float(np.sqrt(np.mean((a - b) ** 2)))
    return min(100.0, max(0.0, 100 - 3 * rms)), rms


def search(cur, ref):
    pad = np.pad(ref.astype(np.float32), R, mode="edge")
    stack = np.stack([pad[R + dy:R + dy + H, R + dx:R + dx + W] for dy, dx in OFFS])
    sad = _MB @ np.abs(stack - cur.astype(np.float32)[None]) @ _MB.T  # かたまりごとの差の合計
    best = sad.argmin(axis=0)  # (NB, NB)
    sb = to_blocks_stack(stack)  # (n, NB, NB, B, B)
    ii, jj = np.meshgrid(np.arange(NB), np.arange(NB), indexing="ij")
    pred = from_blocks(sb[best, ii, jj]).astype(float)
    mad = float(np.abs(cur - pred).mean())
    return pred, best, mad


def to_blocks_stack(s):
    n = s.shape[0]
    return s.reshape(n, NB, B, NB, B).transpose(0, 1, 3, 2, 4)


def quant(c, Q, off):
    """丸め：0の近くを広めに0へ寄せる（全体を持つコマは1/3、差だけのコマは1/6を足して切り捨てる）"""
    return np.sign(c) * np.floor(np.abs(c) / Q + off)


def code_intra(cur, step):
    Q = qmat(step)
    qc = quant(fwd(cur - 128.0), Q, 1 / 3)
    rec = np.clip(np.round(inv(qc * Q) + 128.0), 0, 255)
    return pack(qc), rec


def code_resid(cur, pred, mv, step, coef=None):
    Q = qmat(step)
    if coef is None:
        coef = fwd(cur - pred)
    qc = quant(coef, Q, 1 / 6)
    rec = np.clip(np.round(pred + inv(qc * Q)), 0, 255)
    return pack(qc, mv), rec


def encode_const(frames, q, gop=24):
    """画質を一定にした圧縮：同じ刻みで全部のコマを縮める。コマごとの大きさ・点数・全体を持つコマかを返す"""
    step = step_of(q)
    sizes, scores, intra = [], [], []
    ref = None
    for t, f in enumerate(frames):
        f = f.astype(float)
        if ref is not None and t % gop != 0:
            pred, mv, mad = search(f, ref)
            if mad <= CUT_SAD:
                s, rec = code_resid(f, pred, mv, step)
                is_i = False
            else:
                s, rec = code_intra(f, step); is_i = True
        else:
            s, rec = code_intra(f, step); is_i = True
        sc, _ = score(f, rec)
        sizes.append(s); scores.append(sc); intra.append(is_i)
        ref = rec
    return np.array(sizes), np.array(scores), np.array(intra)


# ---------------- 架空の場面 ----------------
def blur(z, k):
    for _ in range(k):
        z = (z + np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 5
    return z


def canvas(rng, size, detail):
    """ゆるい濃淡＋細かい模様（detail で強さ）＋いくつかの板"""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    img = 128 + 0 * x
    for _ in range(3):
        img += rng.uniform(15, 30) * np.sin(2 * np.pi * (x * rng.uniform(-1, 1) + y * rng.uniform(-1, 1)) / rng.uniform(40, 90) + rng.uniform(0, 6))
    for _ in range(int(size * size / 900)):
        cx, cy = rng.uniform(0, size, 2); rr = rng.uniform(3, 10)
        y0, y1, x0, x1 = max(0, int(cy - rr)), int(cy + rr) + 1, max(0, int(cx - rr)), int(cx + rr) + 1
        sub = img[y0:y1, x0:x1]
        sub[(x[y0:y1, x0:x1] - cx) ** 2 + (y[y0:y1, x0:x1] - cy) ** 2 < rr ** 2] = rng.uniform(40, 220)
    img += 14 * detail * blur(rng.normal(0, 1, (size, size)), 1) * 1.8
    return np.clip(img, 0, 255)


KINDS = ["説明の画面", "話す人", "歩きながら", "動きの多い"]


def _slide(rng):
    s = np.full((H, W), 240.0)
    s[2:9, 3:W - 3] = rng.uniform(60, 110)
    lines = []
    yy = 13
    while yy < H - 4:
        x0 = 4 + (rng.integers(0, 2) * 4)
        L = rng.integers(20, W - 8 - x0)
        lines.append((yy, x0, L))
        yy += 6
    return s, lines


def _draw_lines(s, lines, n, rng_word):
    out = s.copy()
    for (yy, x0, L), w in zip(lines[:n], rng_word[:n]):
        for xs, xe in w:
            if xs < L:
                out[yy:yy + 2, x0 + xs:x0 + min(xe, L)] = 40.0
    return out


def _words(rng, L):
    ws, x = [], 0
    while x < L:
        k = int(rng.integers(3, 8)); ws.append((x, x + k)); x += k + 2
    return ws


_YY, _XX = np.mgrid[0:H, 0:W]


def _disc_mask(cx, cy, rr):
    y, x = _YY, _XX
    return (x - cx) ** 2 + (y - cy) ** 2 < rr ** 2


def make_video(kind, rng, seconds, detail=1.0, noise=1.0, cut_range=None):
    """架空の動画を1本作る。返り値：コマの並び (n, 64, 64)、場面が切りかわったコマの番号
    cut_range：歩きながら・動きの多いで、場面が切りかわる間隔（秒、この範囲の一様）を置きかえる"""
    n = int(seconds * FPS)
    frames = np.empty((n, H, W))
    cuts = [0]
    if kind == "説明の画面":
        t = 0
        while t < n:
            dur = int(rng.uniform(20, 40) * FPS)
            s, lines = _slide(rng)
            words = [_words(rng, L) for (_, _, L) in lines]
            cur_on = rng.random() < 0.5
            cx, cy = rng.uniform(10, 54, 2); vx, vy = rng.normal(0, 1, 2)
            for k in range(min(dur, n - t)):
                shown = min(len(lines), 1 + k // int(1.5 * FPS))  # 行が1.5秒ごとに1行ずつ出る
                f = _draw_lines(s, lines, shown, words)
                if cur_on:
                    cx = float(np.clip(cx + vx, 2, 60)); cy = float(np.clip(cy + vy, 2, 60))
                    if rng.random() < 0.05:
                        vx, vy = rng.normal(0, 1, 2)
                    f[int(cy):int(cy) + 3, int(cx):int(cx) + 3] = 0.0
                frames[t + k] = f
            t += dur
            if t < n:
                cuts.append(t)
        return frames, cuts
    if kind == "話す人":
        bg = canvas(rng, H, detail)
        body = canvas(rng, H, detail) * 0.6 + 40
        y, x = np.mgrid[0:H, 0:W]
        ph = rng.uniform(0, 6)
        for t in range(n):
            ox = 1.5 * np.sin(2 * np.pi * t / (3 * FPS) + ph); oy = 0.8 * np.sin(2 * np.pi * t / (5 * FPS))
            m = ((x - 32 - ox) / 16) ** 2 + ((y - 40 - oy) / 22) ** 2 < 1
            f = bg.copy()
            sh = np.roll(np.roll(body, int(round(ox)), 1), int(round(oy)), 0)
            f[m] = sh[m]
            if rng.random() < 0.4:
                my = int(round(30 + oy)); mx = int(round(29 + ox))
                f[my:my + 2, mx:mx + 6] = rng.uniform(20, 90)
            frames[t] = f + rng.normal(0, noise, (H, W))
        return np.clip(frames, 0, 255), cuts
    if kind == "歩きながら":
        speed, objs, nobj, cut_rng = 0.8, None, 2, (20, 30)
    else:
        speed, objs, nobj, cut_rng = 2.0, None, 4, (4, 6)
    if cut_range is not None:
        cut_rng = cut_range
    S = 360 if kind == "歩きながら" else 240
    t = 0
    while t < n:
        dur = int(rng.uniform(*cut_rng) * FPS)
        cv = canvas(rng, S, detail)
        px, py = rng.uniform(40, S - 104, 2)
        ang = rng.uniform(0, 2 * np.pi)
        ob = [[*rng.uniform(8, 56, 2), *(rng.normal(0, 1, 2)), rng.uniform(5, 9), rng.uniform(30, 220)] for _ in range(nobj)]
        for k in range(min(dur, n - t)):
            ang += rng.normal(0, 0.08)
            px += speed * np.cos(ang); py += speed * np.sin(ang)
            if not (8 < px < S - 72): ang = np.pi - ang; px = float(np.clip(px, 8, S - 72))
            if not (8 < py < S - 72): ang = -ang; py = float(np.clip(py, 8, S - 72))
            ix, iy = int(round(px)), int(round(py))
            f = cv[iy:iy + H, ix:ix + W].copy()
            for o in ob:
                sp = 1.0 if kind == "歩きながら" else 3.0
                nv = np.hypot(o[2], o[3]) + 1e-9
                o[0] += sp * o[2] / nv; o[1] += sp * o[3] / nv
                if not 0 < o[0] < W: o[2] = -o[2]
                if not 0 < o[1] < H: o[3] = -o[3]
                m = _disc_mask(o[0], o[1], o[4])
                f[m] = o[5]
            frames[t + k] = f + rng.normal(0, noise, (H, W))
        t += dur
        if t < n:
            cuts.append(t)
    return np.clip(frames, 0, 255), cuts


LADDER = list(range(95, 4, -5))  # 量の上限に合わせるときに選ぶ画質の設定（95〜5、5きざみ）


def encode_rate(frames, rate, gop=60, buffer_sec=1.0, full_boost=1.0):
    """1秒あたりの量の上限に合わせる圧縮：1コマの持ち分は rate/12 バイト。使い残しと使いすぎを
    buffer_sec 秒分まで持ち越し、持ち分＋持ち越しの半分に収まるいちばん細かい画質の設定をコマごとに選ぶ。
    全体を持つコマの持ち分は full_boost 倍（多く使った分は持ち越しから引かれ、あとのコマが小さくなる）"""
    per = rate / FPS
    cap = rate * buffer_sec
    credit = 0.0
    sizes, scores, intra, qs = [], [], [], []
    ref = None
    for t, f in enumerate(frames):
        f = f.astype(float)
        target = per + 0.5 * credit
        is_i = True
        if ref is not None and t % gop != 0:
            pred, mv, mad = search(f, ref)
            if mad <= CUT_SAD:
                is_i = False
        if is_i:
            target = per * full_boost + 0.5 * credit
            coef = fwd(f - 128.0)
            def trial(q):
                Q = qmat(step_of(q)); qc = quant(coef, Q, 1 / 3)
                return pack(qc), qc, Q
        else:
            coef = fwd(f - pred)
            def trial(q):
                Q = qmat(step_of(q)); qc = quant(coef, Q, 1 / 6)
                return pack(qc, mv), qc, Q
        lo, hi = 0, len(LADDER) - 1  # 細かい順に並ぶ。収まるいちばん細かいものを二分で探す
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            sz, qc, Q = trial(LADDER[mid])
            if sz <= target:
                best = (mid, sz, qc, Q); hi = mid - 1
            else:
                lo = mid + 1
        if best is None:
            mid = len(LADDER) - 1
            sz, qc, Q = trial(LADDER[mid]); best = (mid, sz, qc, Q)
        mid, sz, qc, Q = best
        if is_i:
            rec = np.clip(np.round(inv(qc * Q) + 128.0), 0, 255)
        else:
            rec = np.clip(np.round(pred + inv(qc * Q)), 0, 255)
        credit = float(np.clip(credit + per - sz, -cap, cap))
        sc, _ = score(f, rec)
        sizes.append(sz); scores.append(sc); intra.append(is_i); qs.append(LADDER[mid])
        ref = rec
    return np.array(sizes), np.array(scores), np.array(intra), np.array(qs)
