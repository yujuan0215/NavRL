"""S1-heavy continuation of run_rq1_train_final.py: more practice with the middle-aisle cube, and more than one shelf layout.

Runs run_rq1_train_final.py with the substitutions below (its file, yujuan's files and the benchmark stay unchanged on disk; every
substitution must match exactly). Observation, action, network, reward and PPO are those of run_rq1_train_final.py. What differs:
  episodes  the environments are split by index, so these are shares of training TIME, not of episodes:
              55% warehouse with the 5 cubes, 90% of it with the middle-aisle cube. 40% benchmark layout, 60% one of the 8
                  layouts shelf_layouts.TRAIN (own shelves, own cube routes)
              20% open scene with the 5 cubes (S0), 75% of it with the middle cube
              25% missions with 3 peer UAVs (S2 / S3), half open, half benchmark warehouse
  start     benchmark layout as before (50% base 1 -> station 1). New layouts: 60% along the middle aisle, either direction,
            40% random free start and goal
  terrain   longer in y; the new layouts lie 14 m apart in it. The benchmark shelves keep their place and shape.
The 4 layouts shelf_layouts.HELD_OUT are never used here. Not varied: S2 / S3 missions only use the benchmark shelves.
RESUME=policy.pt RESUME_IT=K as in run_rq1_train_final.py. A resumed policy keeps its yaw control from the first iteration: train.py's
head_unlock would otherwise switch it off for 100 iterations and back on over the next 100, as in a new training. mode_log.jsonl: 'cube_new' = new layouts, 'layouts' = [episodes, successes].
'check' mode: check_layouts.py, then check_final.py.
"""
import os
import sys
from pathlib import Path

FLAT = Path(os.environ['RQ1_FLAT'])
sys.path.insert(0, str(FLAT))
source = (FLAT / 'run_rq1_train_final.py').read_text(encoding='utf-8')


def edit(old, new):
    global source
    assert source.count(old) == 1, (old, source.count(old))
    source = source.replace(old, new)


# ---- scenes: 0 benchmark warehouse, 1 open, 2.. shelf_layouts.TRAIN
edit("        # peer route library per scene", """        import shelf_layouts
        self.pool = shelf_layouts.TRAIN
        bounds = scenario.nominal_map.bounds
        self.planners += tuple(GlobalPlanner(NominalMap(lay.shelves, bounds)) for lay in self.pool)
        vec = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)
        self.scene_off = vec([[0., 0., 0.], [OPEN_OFFSET_X, 0., 0.], *([0., shelf_layouts.offset(k), 0.] for k in range(len(self.pool)))])
        maps = [scenario.nominal_map.shelves, (), *(lay.shelves for lay in self.pool)]
        S = max(map(len, maps))
        far = ('', 1e3, 1e3, 1., 1., 1.)                                # pads the scenes with fewer shelves
        maps = [[*m, *[far] * (S - len(m))] for m in maps]
        self.scene_lows = vec([[[x - sx / 2, y - sy / 2, 0.] for _, x, y, sx, sy, h in m] for m in maps])
        self.scene_highs = vec([[[x + sx / 2, y + sy / 2, h] for _, x, y, sx, sy, h in m] for m in maps])
        self._lows, self._highs = self.scene_lows[0].expand(N, S, 3).clone(), self.scene_highs[0].expand(N, S, 3).clone()
        base_c, base_a = self.box_center.clone(), self.box_amp.clone()
        self.scene_center, self.scene_amp = base_c.expand(len(maps), -1, 3).clone(), base_a.expand(len(maps), -1, 3).clone()
        for k, lay in enumerate(self.pool):
            self.scene_center[2 + k, :5], self.scene_amp[2 + k, :5] = vec(lay.center), vec(lay.amplitude)
        self.box_amp_env = self.scene_amp[0].expand(N, -1, 3).clone()
        self.scene = torch.zeros(N, dtype=torch.long, device=dev)
        # share of the environments: warehouse cubes | open cubes | peer missions
        self.group = [0 if i < .55 * N else 1 if i < .75 * N else 2 for i in range(N)]
        # peer route library per scene""")
edit("for i, j in pairs]) for pl in self.planners])", "for i, j in pairs]) for pl in self.planners[:2]])")
edit("""    def _draw_missions(self, ids):
""", """    def _draw_scenes(self, ids):
        \"\"\"Shelves and cube routes of the new episodes. box_center_env already holds the jittered y of the middle cube.\"\"\"
        rnd = self._rnd
        for i in ids.tolist():
            g = self.group[i]
            s = (0 if rnd.random() < .4 else 2 + rnd.randrange(len(self.pool))) if g == 0 else 1 if g == 1 else int(rnd.random() < .5)
            self.scene[i] = s
            self.no_mid[i] = g < 2 and rnd.random() < (.10, .25)[g]
            if s >= 2:
                y = float(self.box_center_env[i, self.mid_box, 1])
                self.box_center_env[i] = self.scene_center[s]
                self.box_center_env[i, self.mid_box, 1] += y
        s = self.scene[ids]
        self._lows[ids], self._highs[ids], self.box_amp_env[ids] = self.scene_lows[s], self.scene_highs[s], self.scene_amp[s]

    def _aisle_run(self, lay):
        rnd, r = self._rnd, lay.aisle_h - 0.45                          # inside the planner's clearance (0.37 m)
        pts = [(x + rnd.uniform(-.3, .3), lay.aisle_y + rnd.uniform(-r, r), 1.2) for x in (-6.5, 6.5)]
        return pts if rnd.random() < .5 else pts[::-1]

    def _draw_missions(self, ids):
""")
edit("            peer, opn = rnd.random() < 0.4, rnd.random() < 0.5\n            pl = self.planners[int(opn)]\n",
     "            scene = int(self.scene[i])\n            peer, opn = self.group[i] == 2, scene == 1\n            pl = self.planners[scene]\n")
edit("            self.off[i, 0] = OPEN_OFFSET_X if opn else 0.\n", "            self.off[i] = self.scene_off[scene]\n")
edit("            self.no_mid[i] = not peer and rnd.random() < 0.5\n", "")
edit("""                if rnd.random() < 0.5:
                    pts = [self.sites[0], self.sites[4]]
""", """                if scene >= 2 and rnd.random() < 0.6:
                    pts = self._aisle_run(self.pool[scene - 2])
                elif scene < 2 and rnd.random() < 0.5:
                    pts = [self.sites[0], self.sites[4]]
""")
edit("                if self.box_center_env is not None and rnd.random() < 0.5:\n", "                if scene < 2 and rnd.random() < 0.5:\n")
edit("motion_state_batched(center, self.box_amp, self.box_phase, self.box_freq, elapsed)\n        s, sign", "motion_state_batched(center, self.box_amp_env, self.box_phase, self.box_freq, elapsed)\n        s, sign")
edit("        self.no_mid[ids] = False\n        self._move_boxes()\n", "        self.no_mid[ids] = False\n        self._draw_scenes(ids)\n        self._move_boxes()\n")

# ---- one longer terrain with all shelves
edit("# ---- open scene = local coordinates 60 m away from the shelves\n", '''# ---- all layouts in one terrain
sub("        reference_env.NavigationEnv._design_scene(self) ", """        import shelf_layouts
        generator = reference_env.TerrainGeneratorCfg
        reference_env.TerrainGeneratorCfg = lambda **k: generator(**{**k, 'size': shelf_layouts.terrain_size()})
        try:
            reference_env.NavigationEnv._design_scene(self)
        finally:
            reference_env.TerrainGeneratorCfg = generator
       """)
sub("    def _write_boxes(self):\\n", """    def _terrain_shelves(self):
        import shelf_layouts
        return shelf_layouts.terrain_shelves(super()._terrain_shelves())

    def _write_boxes(self):\\n""")
# ---- open scene = local coordinates 60 m away from the shelves
''')

# ---- log
edit("('_open' if self.open_mode[slots[j]] else '_wh')", "('_new' if self.scene[slots[j]] > 1 else '_open' if self.open_mode[slots[j]] else '_wh'), scene=int(self.scene[slots[j]])")
edit("    for m in ('cube_wh', 'cube_open', 'peer_wh', 'peer_open'):\n", """    names = ['benchmark', 'open', *(lay.name for lay in self.env.pool)]
    row['layouts'] = {n: [sum(x['scene'] == s for x in recs if x['mode'][:4] == 'cube'),
                          sum(x['scene'] == s and x['outcome'] == 'success' for x in recs if x['mode'][:4] == 'cube')] for s, n in enumerate(names)}
    for m in ('cube_wh', 'cube_new', 'cube_open', 'peer_wh', 'peer_open'):
""")
edit("dict(_cfg(env, args), frame='heading')", """dict(_cfg(env, args), frame='heading', train_layouts=[lay.name for lay in env.pool], resumed_from=RESUME, resumed_it=RESUME_IT,
                                                  **(dict(head_unlock=None) if RESUME else {}))""")
edit("    import check_final\n    train_s1.check = check_final.check\n", "    import check_layouts\n    train_s1.check = check_layouts.check\n")

if os.environ.get('RESUME'):      # a world-frame policy (P1, P4L) has the same shapes and would load without an error
    import torch
    cfg = torch.load(os.environ['RESUME'], map_location='cpu', weights_only=False).get('cfg', {})
    got = [cfg.get(k) for k in ('frame', 'action', 'rq1_policy')]
    if got != ['heading', 'planar_yaw_g4', 'sym_y']:
        raise SystemExit(f'RESUME needs a heading-frame planar_yaw_g4 sym_y policy (run_rq1_train_final.py), got {got}')

exec(compile(source, str(FLAT / 'run_rq1_train_final.py'), 'exec'))
