#!/usr/bin/env python3
"""Train the small language model of the Big Picture and record everything the page shows.

It reads this guide: the plain prose of all chapters, character by character. Then it goes through the same stages as
a large model (warmup, cruising, decay, a crash and a resume, fine-tuning on questions and answers, reinforcement
learning with a reward a program can check, rounding to few bits). Writes assets/js/run.js.

    python3 tools/make_run.py        # about 10 minutes on four processor cores, PyTorch 2.x, no graphics card
"""
import json, math, pathlib, re, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
torch.manual_seed(1); torch.set_num_threads(4)
STEPS, WARM, PEAK, B, T, D, H, L = 3000, 150, 3e-3, 32, 96, 128, 4, 3
CKPT, CRASH = 1500, 1620


def prose():
    out = []
    for f in sorted(ROOT.glob('[0-9][0-9]_*.md')):
        t = f.read_text(encoding='utf-8'); t = re.sub(r'^---\n.*?\n---\n', '', t, flags=re.S); t = t.split('## References')[0]
        t = re.sub(r'```.*?```|\$\$.*?\$\$', '', t, flags=re.S)
        for line in t.split('\n'):
            if re.match(r'\s*([<|#`!\[]|\{%)', line) or len(line) < 60: continue
            line = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', line); line = re.sub(r'<[^>]+>|[*`]|^\s*([-*>]|\d+\.) +', '', line)
            if '$' in line or '{{' in line: continue
            out.append(line)
    t = '\n'.join(out).lower().translate(str.maketrans({'—': '-', '–': '-', '’': "'", '“': '"', '”': '"'}))
    return re.sub(r'[^a-z .,:;?\'"()\n0-9%-]', '', t)


text = prose(); chars = sorted(set(text) | set('?\n')); K = len(chars); ix = {c: i for i, c in enumerate(chars)}
enc = lambda s: [ix[c] for c in s if c in ix]; dec = lambda a: ''.join(chars[i] for i in a)
data = torch.tensor(enc(text)); cut = int(len(data) * .95); train, val = data[:cut], data[cut:]
known = {w for w in re.findall(r"[a-z]+", text) if len(w) > 1} | {'a', 'i'}


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.qkv, s.out = nn.Linear(D, 3 * D), nn.Linear(D, D); s.up, s.down = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(s, x):
        b, t, _ = x.shape; drop = lambda z: F.dropout(z, .15, s.training); q, k, v = (z.view(b, t, H, -1).transpose(1, 2) for z in s.qkv(s.n1(x)).chunk(3, -1))
        x = x + drop(s.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D))); return x + drop(s.down(F.gelu(s.up(s.n2(x)))))


class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.tok, s.pos = nn.Embedding(K, D), nn.Embedding(T, D); s.blocks = nn.ModuleList(Block() for _ in range(L)); s.norm = nn.LayerNorm(D); s.head = nn.Linear(D, K, bias=False)
        for p in s.parameters():
            if p.dim() > 1: nn.init.normal_(p, std=.02)

    def forward(s, x):
        h = s.tok(x) + s.pos.weight[:x.shape[1]]
        for b in s.blocks: h = b(h)
        return s.head(s.norm(h))


def lr(i, steps=STEPS, peak=PEAK): return peak * (i + 1) / WARM if i < WARM else peak * (.02 + .98 * .5 * (1 + math.cos(math.pi * (i - WARM) / (steps - WARM))))


def batch(i, src=None):
    src = train if src is None else src; g = torch.Generator().manual_seed(1000 + i); j = torch.randint(len(src) - T - 1, (B,), generator=g)
    return torch.stack([src[a:a + T] for a in j]), torch.stack([src[a + 1:a + T + 1] for a in j])


loss_of = lambda net, x, y: F.cross_entropy(net(x).flatten(0, 1), y.flatten())


@torch.no_grad()
def valid(net, n=16): return sum(float(loss_of(net, *batch(900000 + i, val))) for i in range(n)) / n


@torch.no_grad()
def write(net, start='the ', n=90, temp=.8, seed=7, k=1, stop=None):
    g = torch.Generator().manual_seed(seed); x = torch.tensor([enc(start)] * k)
    for _ in range(n):
        p = F.softmax(net(x[:, -T:])[:, -1] / temp, -1); x = torch.cat([x, torch.multinomial(p, 1, generator=g)], 1)
        if k == 1 and stop and chars[int(x[0, -1])] == stop: break
    return [dec(r.tolist()) for r in x]


def share(s): w = re.findall(r'[a-z]+', s); return sum(a in known for a in w) / max(1, len(w))


R = dict(chars=K, text=len(text), steps=STEPS, warm=WARM, peak=PEAK, batch=B, ctx=T, ckpt=CKPT, crash=CRASH, layers=L, width=D)
net = Net().eval(); R['params'] = sum(p.numel() for p in net.parameters()); R['ln'] = math.log(K)
x, y = batch(0); R['example'] = dec(x[0].tolist())
with torch.no_grad(): R['first'] = float(loss_of(net, x, y))
opt = torch.optim.AdamW(net.parameters(), lr=PEAK, weight_decay=.1, betas=(.9, .95))

# one gradient, checked by hand: nudge one number and see what the loss does
loss_of(net, x, y).backward(); w = net.head.weight; g = float(w.grad[ix['e'], 5])
with torch.no_grad():
    dbl = Net().double(); dbl.load_state_dict(net.state_dict()); dbl.eval(); a = float(loss_of(dbl, x, y)); dbl.head.weight[ix['e'], 5] += 1e-4; R['nudge'] = dict(grad=g, seen=(float(loss_of(dbl, x, y)) - a) / 1e-4)
# four workers with a quarter of the batch each give the same gradient as one with the whole batch
full = net.blocks[0].up.weight.grad.clone(); parts = []
for i in range(4):
    net.zero_grad(); loss_of(net, x[i * 8:i * 8 + 8], y[i * 8:i * 8 + 8]).backward(); parts.append(net.blocks[0].up.weight.grad.clone())
R['dp'] = float((sum(parts) / 4 - full).abs().max() / full.abs().max()); R['dpnoise'] = float((parts[0] - full).norm() / full.norm())
net.zero_grad()


def go(net, opt, a, b, log, extra=None):
    for i in range(a, b):
        net.train(); torch.manual_seed(i)   # the seed of dropout belongs to the step, so that a resumed run repeats it
        for q in opt.param_groups: q['lr'] = lr(i)
        l = loss_of(net, *batch(i)); opt.zero_grad(); l.backward(); n = float(nn.utils.clip_grad_norm_(net.parameters(), 1.0)); opt.step(); log.append((round(l.item(), 4), round(n, 3)))
        net.eval()
        if extra: extra(i + 1, net)


t0 = time.time(); log = []; R['val'] = [[0, valid(net)]]; R['says'] = {0: write(net)[0]}


def look(i, net):
    if i % 100 == 0 or i in (25, 50): R['val'].append([i, round(valid(net, 8), 4)])
    if i in (50, 150, 500, 1500, 3000): R['says'][i] = write(net)[0]; print(i, log[-1], R['says'][i][:70].replace('\n', '/'), flush=True)


go(net, opt, 0, CKPT, log, look); saved = json.dumps(0); import copy
ck = copy.deepcopy((net.state_dict(), opt.state_dict())); before = []; go(net, opt, CKPT, CRASH, before)
net.load_state_dict(ck[0]); opt.load_state_dict(ck[1]); go(net, opt, CKPT, CRASH, log, look); R['same'] = before == log[CKPT:CRASH]
go(net, opt, CRASH, STEPS, log, look); R['minutes'] = round((time.time() - t0) / 60, 1); R['valend'] = valid(net)
R['loss'] = [l for l, _ in log]; R['norm'] = [n for _, n in log]
torch.save(net.state_dict(), sys.argv[1]) if len(sys.argv) > 1 else None

# the same start with a learning rate that is too high, and one that is too low
for name, peak in (('hot', .1), ('cold', 3e-5)):
    torch.manual_seed(1); m = Net().train(); o = torch.optim.AdamW(m.parameters(), lr=peak, weight_decay=.1, betas=(.9, .95)); c = []
    for i in range(400):
        torch.manual_seed(i)
        for q in o.param_groups: q['lr'] = lr(i, peak=peak)
        l = loss_of(m, *batch(i)); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); c.append(round(l.item(), 3))
    R[name] = c
print('hot', R['hot'][-1], 'cold', R['cold'][-1], 'ours', R['loss'][399], flush=True)

# fine-tuning: question and answer, loss on the answer only
clean = lambda s: re.sub(r'[^a-z .,:;?\'"()0-9%-]', '', s.lower().replace('—', '-').replace('–', '-').replace('’', "'"))
qa = [(f"q: what is {clean(re.sub(r' *[(].*?[)]', '', e['t']))}?\na:", ' ' + clean(e['d']).split('. ')[0].split(';')[0].rstrip('.') + '.\n') for e in yaml.safe_load((ROOT / '_data/glossary.yml').read_text(encoding='utf-8'))]
qa = [(q, a) for q, a in qa if len(q) < 60]; test, qa = qa[::12], qa[:]
qa = [p for p in qa if p not in test]; R['pairs'] = len(qa); ask = [q for q, _ in test]
R['ask'] = ask[1]; R['presft'] = write(net, ask[1], 80, .7, 3)[0]
sft = copy.deepcopy(net); o = torch.optim.AdamW(sft.parameters(), lr=3e-4, weight_decay=.1); R['sft'] = []
for i in range(300):
    g_ = torch.Generator().manual_seed(i); rows = [qa[j] for j in torch.randint(len(qa), (B,), generator=g_)]; X = torch.zeros(B, T, dtype=torch.long); Y = torch.full((B, T), -100)
    for r, (q, a) in enumerate(rows):
        s = enc(q + a)[:T + 1]; X[r, :len(s) - 1] = torch.tensor(s[:-1]); Y[r, len(enc(q)) - 1:len(s) - 1] = torch.tensor(s[len(enc(q)):])
    l = F.cross_entropy(sft(X).flatten(0, 1), Y.flatten(), ignore_index=-100); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(sft.parameters(), 1.0); o.step(); R['sft'].append(round(l.item(), 3))
R['postsft'] = write(sft, ask[1], 90, .7, 3, stop='\n')[0]
print('sft', R['sft'][0], R['sft'][-1], '|', R['presft'], '|', R['postsft'], flush=True)

# reinforcement learning: eight tries per question; reward = share of words that exist in the guide
rl = copy.deepcopy(sft); o = torch.optim.AdamW(rl.parameters(), lr=1e-4); R['rl'] = []; N = 60


def tries(m, q, k, seed, temp=1.0):
    g_ = torch.Generator().manual_seed(seed); x = torch.tensor([enc(q)] * k); n = min(N, T + 1 - x.shape[1])
    with torch.no_grad():
        for _ in range(n): x = torch.cat([x, torch.multinomial(F.softmax(m(x[:, -T:])[:, -1] / temp, -1), 1, generator=g_)], 1)
    return x


def answer(row, q): return dec(row.tolist())[len(q):].split('\n')[0]


def reward(a): return share(a) if len(a) > 20 else 0.


for it in range(120):
    if it % 10 == 0 or it == 119:
        s = [reward(answer(r, q)) for q in ask[:6] for r in tries(rl, q, 16, 5000)]; R['rl'].append([it, round(sum(s) / len(s), 3)])
    tot = 0
    for z in range(4):
        q = qa[(it * 4 + z) % len(qa)][0]; x = tries(rl, q, 8, it * 10 + z); r = torch.tensor([reward(answer(a, q)) for a in x]); adv = (r - r.mean()) / (r.std() + 1e-3); n = len(enc(q))
        lp = F.log_softmax(rl(x[:, :-1]), -1).gather(-1, x[:, 1:, None])[..., 0][:, n - 1:]; m = torch.stack([(torch.arange(lp.shape[1]) <= len(answer(a, q))).float() for a in x]); tot = tot - (adv[:, None] * lp * m).sum() / m.sum()
    o.zero_grad(); (tot / 4).backward(); nn.utils.clip_grad_norm_(rl.parameters(), 1.0); o.step()
q = ask[1]; x = tries(sft, q, 8, 11); R['tries'] = [[answer(a, q)[:46], round(reward(answer(a, q)), 2)] for a in x]
print('rl', R['rl'], R['tries'][:3], flush=True)

# few bits: round every weight matrix, one scale per row; then train a little with the rounding in place
def rnd(w, bits): m = 2 ** (bits - 1) - 1; s = w.abs().amax(1, keepdim=True) / m; return (w / s).round().clamp(-m, m) * s


def rounded(m, bits):
    c = copy.deepcopy(m)
    with torch.no_grad():
        for a in c.modules():
            if isinstance(a, nn.Linear): a.weight.copy_(rnd(a.weight, bits))
    return c


R['bits'] = {b: round(valid(rounded(net, b)), 3) for b in (8, 6, 4, 3, 2)}


class Fake(nn.Module):
    def forward(s, w): return w + (rnd(w, 3) - w).detach()


import torch.nn.utils.parametrize as P
q3 = copy.deepcopy(net)
for a in list(q3.modules()):
    if isinstance(a, nn.Linear): P.register_parametrization(a, 'weight', Fake())
o = torch.optim.AdamW(q3.parameters(), lr=3e-4, weight_decay=.1)
for i in range(300): l = loss_of(q3, *batch(5000 + i)); o.zero_grad(); l.backward(); o.step()
R['qat3'] = round(valid(q3), 3)
print('bits', R['bits'], 'qat', R['qat3'], 'end', R['valend'], 'same', R['same'], 'dp', R['dp'], R['dpnoise'], 'nudge', R['nudge'], flush=True)

# LoRA-sized view: how many numbers a rank-4 update of every linear layer would train
R['lora'] = sum(4 * sum(a.weight.shape) for a in net.modules() if isinstance(a, nn.Linear))
R['loss'] = [round(sum(R['loss'][i:i + 10]) / 10, 3) for i in range(0, STEPS, 10)]; R['norm'] = [round(sum(R['norm'][i:i + 10]) / 10, 3) for i in range(0, STEPS, 10)]
for k in ('hot', 'cold', 'sft'): R[k] = [round(sum(R[k][i:i + 10]) / 10, 3) for i in range(0, len(R[k]), 10)]
R['torch'] = torch.__version__.split('+')[0]
(ROOT / 'assets/js/run.js').write_text('/* Recorded by tools/make_run.py. Do not edit. Loss, norm, hot, cold and sft are averages over ten steps. */\n(function (r) { r.RUN = ' + json.dumps(R, ensure_ascii=False) + "; if (typeof module !== 'undefined' && module.exports) module.exports = r.RUN; })(typeof window !== 'undefined' ? window : globalThis);\n", encoding='utf-8')
print('written, pretraining took', R['minutes'], 'minutes')
