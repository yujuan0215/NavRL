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
        depth = observation['depth']
        if 'azimuth_deg' in observation:
            azimuth_error = ((observation['azimuth_deg'] + 180) % 360 - 180).abs()
            azimuth = azimuth_error.argmin()
            elevation = observation['elevation_deg'].abs().argmin()
            blocked = azimuth_error[azimuth] < 90 and depth[azimuth, elevation] < 0.6
        else:
            # The standard grid places the forward horizontal ray at its center azimuth and second elevation.
            blocked = depth[depth.shape[0] // 2, 1] < 0.6
        if blocked:
            action[:2] = 0
        return action


def create(config):
    return GoalController(config)
