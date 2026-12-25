"""Fixed one-to-one assignment for open_multi / warehouse_multi with --override scenario.num_stations=4 --override scenario.station_service_durations_s=[0,0,0,0]: UAV k (1-based) always serves station k. No allocation decision
(not a coordination method); lets a local navigation policy be run and trained on S2/S3 geometry without the allocator
that another group provides. Returns None once its station is complete (the runner then sends it to base)."""


class FixedAssignment:
    def __init__(self, config):
        pass

    def reset(self, *, seed, map_prior):
        pass

    def __call__(self, view, observation):
        station = view.stations[view.uav_id - 1]
        return None if station.completed else station.station_id


def create(config):
    return FixedAssignment(config)
