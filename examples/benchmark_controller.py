"""Minimal world-frame velocity controller for the warehouse benchmark."""


class GoalController:
    def __init__(self, config):
        self.speed = float(config.get('speed', 0.6))
        self.steps = 0

    def reset(self, *, seed, map_prior):
        self.steps = 0

    def __call__(self, observation):
        self.steps += 1
        delta = observation['goal'] - observation['ego'][:3]
        action = delta / delta.norm().clamp_min(0.01) * self.speed
        # Stop if the closest horizontal forward beam meets a surface.
        center = observation['depth'].shape[0] // 2
        if observation['depth'][center, 1] < 0.6:
            action[:2] = 0
        return action


def create(config):
    return GoalController(config)
