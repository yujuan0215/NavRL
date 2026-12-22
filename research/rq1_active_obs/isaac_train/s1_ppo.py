"""RQ1 7.21 PPO schedule rq1_ppo/lock, applied around train.py's train() without changing train.py.

* gamma: train_s1 sets args.gamma (train() reads it in the GAE loop).
* entropy coefficient: `ent_at(it, pc)` = 0.01 for it < ent_start, linear to ent_end at ent_stop - 1, then ent_end;
  set into args.ent at the start of every iteration (train() reads args.ent in every minibatch loss).
* logstd projection: `install(ns)` swaps train()'s global Policy for a subclass that records the instance and
  torch.optim.Adam for one whose step() projects that policy's logstd parameter to [lo, hi] after every update
  (train.py's dist() clamps logstd to [-3, 0] in the forward pass only, so a parameter that drifts above 0 gets no
  gradient through the clamp; the projection keeps it where the gradient is alive). `restore()` undoes both.
"""
import torch


def ent_at(it, pc, ent0=0.01):
    a, b = int(pc.ent_start), int(pc.ent_stop) - 1
    f = min(max((it - a) / max(b - a, 1), 0.0), 1.0)
    return ent0 + (float(pc.ent_end) - ent0) * f


class LogstdProjection:
    def __init__(self, ns, lo, hi):
        self.ns, self.lo, self.hi = ns, float(lo), float(hi)
        self.holder = {}
        self._adam, self._policy = torch.optim.Adam, ns['Policy']
        holder, base_policy, proj = self.holder, ns['Policy'], self

        class RecordingPolicy(base_policy):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                holder['pol'] = self

        class ProjectingAdam(self._adam):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                holder['opt'] = self

            def step(self, *a, **k):
                out = super().step(*a, **k)
                proj.project()
                return out

        self.policy_cls, self.adam_cls = RecordingPolicy, ProjectingAdam

    def project(self):
        pol = self.holder.get('pol')
        if pol is not None:
            with torch.no_grad():
                pol.logstd.clamp_(self.lo, self.hi)

    def install(self):
        self.ns['Policy'] = self.policy_cls
        torch.optim.Adam = self.adam_cls
        return self

    def restore(self):
        self.ns['Policy'] = self._policy
        torch.optim.Adam = self._adam

    def std(self):
        """Per-dimension action std as train.py's dist() uses it (exp of logstd clamped to [-3, 0])."""
        pol = self.holder.get('pol')
        return None if pol is None else pol.logstd.detach().clamp(-3.0, 0.0).exp().tolist()

    def logstd(self):
        pol = self.holder.get('pol')
        return None if pol is None else pol.logstd.detach().tolist()
