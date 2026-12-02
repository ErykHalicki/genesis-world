import os

import imageio
import numpy as np
import torch

import genesis as gs
from genesis.engine.solvers.rod_solver import RodMaterial

HERE = os.path.dirname(os.path.abspath(__file__))

gs.init(backend=gs.gpu, precision="64", logging_level="warning")
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1e-3, substeps=5), show_viewer=False)
scene.add_entity(morph=gs.morphs.Plane(), material=gs.materials.Rigid(needs_coup=True, coup_friction=0.1))
rods = scene.sim.rod_solver
rods.options.damping = 10.0
rods.options.angular_damping = 5.0
rope = rods.add_rod(
    material=RodMaterial(segment_radius=0.005, E=1e5, G=1e4, plastic_yield=0.01, plastic_creep=0.5),
    type="rod", n_vertices=60, interval=0.01, axis="x", pos=(0.0, 0.0, 0.3),
    surface=gs.surfaces.Default(color=(0.8, 0.3, 0.2)),
)
cam = scene.add_camera(res=(640, 480), pos=(0.3, -0.9, 0.5), lookat=(0.3, 0.0, 0.15), fov=45, GUI=False)
scene.build()
rope.set_fixed([0, 1])
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


p0 = rope.get_pos().clone()
for _ in range(200):
    scene.step()
state = scene.get_state()
p1 = rope.get_pos().clone()
k1 = rods.get_state().arrays["kappa_rest"].clone()
for _ in range(200):
    scene.step()
pa = rope.get_pos().clone()
check("rope moved and plastically yielded", (p1 - p0).abs().max() > 0.05 and k1.abs().max() > 1e-3, f"max disp {(p1 - p0).abs().max():.3f}, max rest curvature {k1.abs().max():.4f}")
scene.reset(state)
check("reset(state) restores positions", torch.allclose(rope.get_pos(), p1, atol=1e-12), f"err {(rope.get_pos() - p1).abs().max():.2e}")
check("reset(state) restores plastic rest curvature", torch.allclose(rods.get_state().arrays["kappa_rest"], k1, atol=1e-12))
for _ in range(200):
    scene.step()
check("trajectory after reset(state) repeats", (rope.get_pos() - pa).abs().max() < 1e-3, f"err {(rope.get_pos() - pa).abs().max():.2e}")
scene.reset()
check("bare reset() returns to the state registered by reset(state)", torch.allclose(rope.get_pos(), p1, atol=1e-12), f"err {(rope.get_pos() - p1).abs().max():.2e}")
check("the registered state keeps its fixed vertices", rods.get_state().arrays["fixed"][[0, 1]].sum().item() == 2)

rope.set_vel(torch.tensor([0.0, 0.0, 1.0]).expand(60, 3))
check("set_vel", torch.allclose(rope.get_vel()[0, :, 2], torch.ones(60, dtype=rope.get_vel().dtype, device=gs.device)))
rope.set_stiffness(E=2e5)
rope.set_friction(static_friction=0.6)
check("set_stiffness / set_friction", abs(rods.rods_param.E.to_numpy()[rope.idx, 0] - 2e5) < 1 and abs(rods.vertices_param.mu_s.to_numpy()[0, 0] - 0.6) < 1e-9)

scene.reset()
rope.set_fixed([0, 1])
for _ in range(300):
    scene.step()
rgb = cam.render()[0]
vv = rope.render_entity.get_vverts()
p = rope.get_pos()[0]
check("tube follows the rope", vv.reshape(-1, 3)[:, 2].min().item() > p[:, 2].min().item() - 0.0051 and abs(vv.reshape(-1, 3).mean(0)[0].item() - p[:, 0].mean().item()) < 0.02, f"tube verts {tuple(vv.shape)}")
imageio.imwrite(os.path.join(HERE, "rope_render.png"), np.asarray(rgb))
print("rendered", np.asarray(rgb).shape, "mean", float(np.asarray(rgb).mean()), flush=True)
print("ALL_OK" if ok else "SOME_FAILED", flush=True)
