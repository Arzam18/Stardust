# Stockfish's static NNUE score (side to move, internal units) for the positions
# in a compare-nets CSV, for scale-free comparison only. Never used for training.
import subprocess, sys, re, math, random
rows = [l.rstrip('\n').split(',', 2) for l in open(sys.argv[1])]
random.seed(1); rows = random.sample(rows, min(int(sys.argv[2]), len(rows)))
p = subprocess.Popen(['stockfish'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
p.stdin.write('uci\nsetoption name Threads value 1\nisready\n'); p.stdin.flush()
while 'readyok' not in p.stdout.readline(): pass
out = []
for a, b, fen in rows:
    p.stdin.write(f'position fen {fen}\neval\nisready\n'); p.stdin.flush()
    sf = None
    while True:
        l = p.stdout.readline()
        m = re.search(r'NNUE evaluation\s+([+-]?\d+) \(side to move', l)
        if m: sf = int(m.group(1))
        if 'readyok' in l: break
    if sf is not None: out.append((int(a), int(b), sf))
p.stdin.write('quit\n'); p.stdin.flush()
def corr(x, y):
    mx, my = sum(x)/len(x), sum(y)/len(y)
    c = sum((i-mx)*(j-my) for i, j in zip(x, y)); return c / math.sqrt(sum((i-mx)**2 for i in x) * sum((j-my)**2 for j in y))
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
    for k, i in enumerate(o): r[i] = k
    return r
A, B, S = zip(*out)
clip = lambda v: [max(-1000, min(1000, t)) for t in v]
def sign(x, y, tx, ty): 
    pairs = [(i, j) for i, j in zip(x, y) if abs(i) >= tx or abs(j) >= ty]
    return sum((i > 0) == (j > 0) for i, j in pairs) / len(pairs) * 100, len(pairs)
print(f'{len(out)} positions')
for name, X in (('512', A), ('1024', B)):
    print(f'{name} vs Stockfish: pearson {corr(clip(X), clip(S)):.3f}, spearman {corr(rank(X), rank(S)):.3f}, same side ahead {sign(X, S, 50, 50)[0]:.1f}%')
print(f'512 vs 1024 on this sample: pearson {corr(clip(A), clip(B)):.3f}, spearman {corr(rank(A), rank(B)):.3f}, same side ahead {sign(A, B, 50, 50)[0]:.1f}%')
