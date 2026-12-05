"""Time expanded warehouse reference, with known motion for feasibility only."""
import heapq
import math

STEP = .5


def plan(mode, phase, frequency):
    def obstacle(t):
        return 4.5 * math.sin(phase + frequency*t)
    start = (-13, 0, 0)
    queue = [(26, start)]
    parent = {start: None}
    while queue:
        _, state = heapq.heappop(queue)
        x, y, t = state
        if (x, y) == (13, 0):
            path = []
            while state is not None:
                path.append((state[0]*STEP, state[1]*STEP))
                state = parent[state]
            return path[::-1]
        if t == 49:
            continue
        actions = [(1,0)]
        if mode == 'pocket':
            actions += [(0,0), (0,1), (0,-1), (-1,0)]
        elif mode == 'wait' and x == -13:
            actions += [(0,0)]
        for dx, dy in actions:
            a,b = x+dx,y+dy
            nxt = (a,b,t+1)
            if not (-13 <= a <= 13 and -2 <= b <= 0) or nxt in parent:
                continue
            if b and a not in (-4,4):
                continue
            def safe(f):
                px, py = (x+f*dx)*STEP, (y+f*dy)*STEP
                separation = max(abs(px-obstacle((t+f)*STEP)),abs(py-.1))
                return separation > .76
            if mode != 'direct' and not all(safe(i/10) for i in range(11)):
                continue
            parent[nxt] = state
            heapq.heappush(queue, (t+1+abs(13-a)+abs(b), nxt))
    return None
