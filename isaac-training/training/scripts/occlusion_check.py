"""Line-of-sight check for occluded dynamic obstacles (no dependencies, no Isaac Sim).

Run: python3 occlusion_check.py

First building block for occlusion: is the segment from the drone to an obstacle centre blocked by a
static axis-aligned box (a shelf)? Not wired into env.py yet.
"""
import socket


def segment_hits_box(p, q, box_min, box_max):
    """Slab test: does the segment p -> q intersect the axis-aligned box?"""
    t_enter, t_exit = 0.0, 1.0
    for axis in range(3):
        d = q[axis] - p[axis]
        if abs(d) < 1e-9:  # parallel to this slab: must already be inside it
            if not box_min[axis] <= p[axis] <= box_max[axis]:
                return False
            continue
        t0 = (box_min[axis] - p[axis]) / d
        t1 = (box_max[axis] - p[axis]) / d
        t_enter = max(t_enter, min(t0, t1))
        t_exit = min(t_exit, max(t0, t1))
        if t_enter > t_exit:
            return False
    return True


def is_visible(drone, obstacle, boxes):
    return not any(segment_hits_box(drone, obstacle, lo, hi) for lo, hi in boxes)


if __name__ == "__main__":
    shelf = [((4.0, -1.0, 0.0), (5.0, 1.0, 3.0))]  # (min corner, max corner)
    drone = (0.0, 0.0, 2.0)
    cases = [
        ("behind the shelf", drone, (8.0, 0.0, 2.0), False),
        ("beside the shelf", drone, (8.0, 4.0, 2.0), True),
        ("in front of the shelf", drone, (3.0, 0.0, 2.0), True),
        ("drone peeks from the side", (0.0, 4.0, 2.0), (8.0, 0.0, 2.0), True),
        ("drone looks over the top", (0.0, 0.0, 6.0), (8.0, 0.0, 4.0), True),
    ]
    print(f"running on host: {socket.gethostname()}")
    for name, p, q, expected in cases:
        got = is_visible(p, q, shelf)
        print(f"  {'PASS' if got == expected else 'FAIL'}  {name}: visible={got}")
        assert got == expected, name
    print("ALL CHECKS PASSED")
