"""Actual Isaac Sim geometry/raycast check. Not a flight-policy evaluation."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--out',default='results/isaac_scene')
args=p.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':640,'height':480})

try:
    import numpy as np
    import omni.physx
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid, VisualSphere
    world=World(stage_units_in_meters=1.,physics_dt=.1,rendering_dt=.1)
    world.scene.add_default_ground_plane()
    shelf=world.scene.add(FixedCuboid(prim_path='/World/Shelf',name='shelf',
        position=np.array([0.,1.5,1.25]),scale=np.array([.7,2.2,2.5]),
        color=np.array([.35,.42,.5])))
    ego=world.scene.add(VisualSphere(prim_path='/World/DroneProxy',name='drone_proxy',
        position=np.array([-1.,0.,1.]),radius=.18,color=np.array([.1,.4,.9])))
    obstacle=world.scene.add(FixedCuboid(prim_path='/World/MovingObstacle',name='obstacle',
        position=np.array([1.,1.5,1.]),scale=np.array([.44,.44,.44]),color=np.array([.9,.2,.1])))
    world.reset()
    for _ in range(8):world.step(render=False)
    query=omni.physx.get_physx_scene_query_interface()
    records=[]
    target=np.array([1.,1.5,1.])
    for label,position in [('occluded',[-1.,0.,1.]),('sideways_revealed',[-1.,-2.,1.])]:
        ego.set_world_pose(position=np.array(position))
        for _ in range(3):world.step(render=False)
        origin=np.array(position);direction=target-origin;distance=float(np.linalg.norm(direction));direction/=distance
        hit=query.raycast_closest(tuple(origin.tolist()),tuple(direction.tolist()),distance+.01)
        collider=hit.get('collision','')
        visible=bool(hit.get('hit',False) and str(collider).startswith('/World/MovingObstacle'))
        records.append(dict(case=label,position=position,visible=visible,first_collider=str(collider),
                            hit_distance=float(hit.get('distance',distance))))
    assert not records[0]['visible'] and records[1]['visible'],records
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    omni.usd.get_context().save_as_stage(str((out/'scene.usda').resolve()))
    result=dict(check='Isaac Sim PhysX visibility geometry',passed=True,records=records,
                limitation='DroneProxy is a visual sphere, not a simulated quadrotor. '
                'This verifies occlusion geometry and real PhysX rays, not learned flight control.')
    (out/'check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
finally:
    app.close()
