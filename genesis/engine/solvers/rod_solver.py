"""
Discrete elastic rod solver for deformable linear objects (ropes, cables, rubber bands).

Forward-only port of the rod solver of DLO-Lab (UMass-Embodied-AGI/DLO-Lab, Apache-2.0): discrete elastic rods
(Bergou et al. 2008) with stretching, bending and twisting energies, bending plasticity, position-based
inextensibility and self-collision, and Coulomb friction between rod segments. Rod segments collide with the rigid geoms
that couple as capsules, through compliant position-level contacts (extended position-based dynamics, XPBD) whose
stiffness is the radial stiffness of the rod cross-section. The distance of a segment to a geom is exact at any radius:
the closest point over the triangles of the collision mesh outside the geom, the signed distance field (SDF) inside it,
and closed forms for planes, spheres and capsules. The normal force bounds a Coulomb friction, and both act back on the links of
the geoms, so that a gripper holds a rod by pinching it. Vertices can also be welded to a link. A material's
'max_speed' (0 for none) caps the vertex speed taken from a projected substep, so a segment squeezed between geoms is not
ejected by the position correction.

Each rod is drawn as a tube around its centerline (DLO-Lab's mesh) by a visual-only kinematic entity whose dynamic
vertices the solver rewrites after every step and reset, so that every renderer and camera of the scene shows it. The
state of the rods rides in the state of the scene ('scene.get_state', 'scene.reset').

The solver lives in 'Simulator.rod_solver'. Rods are added before the scene is built with 'add_rod', which returns a
'RodEntity' handle.
"""

from dataclasses import dataclass
from math import pi
from typing import TYPE_CHECKING, Literal

import numpy as np
import quadrants as qd
import quadrants.math as qm
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import (
    FacesInfo,
    GeomsInfo,
    GeomsState,
    LinksInfo,
    LinksState,
    RigidInfo,
    VertsInfo,
)
from genesis.engine.states.solvers import SolverCheckpoint
from genesis.utils import sdf
from genesis.utils.data import DataKind, opt_in
from genesis.utils.misc import qd_to_torch
from genesis.utils.rod import mesh_from_centerline
from genesis.utils.sdf import SDFInfo

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator

EPS = 1e-14
CUR = 0
NXT = 1
TUBE_RADIAL_SEGS = 16
TUBE_CAP_SEGS = 8


@dataclass
class RodOptions:
    damping: float = 0.0
    angular_damping: float = 0.0
    adjacent_gap: int = 2
    n_pbd_iters: int = 10
    self_collision: bool = True
    gravity: tuple[float, float, float] | None = None


@dataclass
class RodMaterial:
    K: float = 0.0
    E: float = 1.0e6
    G: float = 1.0e6
    plastic_yield: float = 10.0
    plastic_creep: float = 1.0
    static_friction: float = 0.3
    kinetic_friction: float = 0.25
    use_inextensible: bool = True
    segment_mass: float = 0.02
    segment_radius: float = 0.01
    contact_stiffness: float = 1.0e4
    contact_damping_ratio: float = 1.0
    max_speed: float = 0.0


def sample_rod_vertices(
    type: Literal["rod", "circle", "half_circle"] = "rod",
    n_vertices: int = 10,
    interval: float = 0.1,
    radius: float = 1.0,
    axis: Literal["x", "y", "z"] = "x",
    gap: int = 0,
    pos=(0.0, 0.0, 0.0),
    euler=(0.0, 0.0, 0.0),
) -> np.ndarray:
    """Vertices of a parametric rod as DLO-Lab's 'ParameterizedRod' samples them, rotated about their centroid."""
    a = {"x": 0, "y": 1, "z": 2}[axis]
    if type == "rod":
        theta = None
        verts = np.zeros((n_vertices, 3))
        verts[:, a] = np.arange(n_vertices) * interval
    elif type == "circle":
        theta = 2.0 * np.pi * np.arange(n_vertices) / (n_vertices + gap)
    elif type == "half_circle":
        theta = np.pi * np.arange(n_vertices + 2 * gap) / (n_vertices + 2 * gap - 1)
        theta = theta[gap : n_vertices + gap]
    else:
        gs.raise_exception(f"Unsupported rod type '{type}'.")
    if theta is not None:
        verts = np.zeros((len(theta), 3))
        verts[:, a] = radius * np.cos(theta)
        verts[:, (a + 1) % 3] = radius * np.sin(theta)
    verts = verts + np.asarray(pos, dtype=np.float64)
    R = gu.quat_to_R(gu.xyz_to_quat(np.asarray(euler, dtype=np.float64), rpy=True, degrees=True))
    com = verts.mean(axis=0)
    return (verts - com) @ np.asarray(R).T + com


@qd.func
def func_perpendicular(v):
    a = qd.abs(v)
    e = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
    if a[0] <= a[1] and a[0] <= a[2]:
        e = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    elif a[1] <= a[2]:
        e = qd.Vector([0.0, 1.0, 0.0], dt=gs.qd_float)
    return qm.cross(v, e).normalized()


@qd.func
def func_parallel_transport(t0, t1, v):
    """Transport 'v' from the edge of unit tangent 't0' to the edge of unit tangent 't1'."""
    axis = qm.cross(t0, t1)
    c = qm.dot(t0, t1)
    den = 1.0 + c
    out = v
    if qd.abs(den) >= EPS and not (
        qd.abs(t0[0] - t1[0]) < EPS and qd.abs(t0[1] - t1[1]) < EPS and qd.abs(t0[2] - t1[2]) < EPS
    ):
        out = c * v + qm.cross(axis, v) + (qm.dot(axis, v) / den) * axis
    return out


@qd.func
def func_curvature_binormal(t0, t1):
    return 2.0 * qm.cross(t0, t1) / (qm.length(t0) * qm.length(t1) + qm.dot(t0, t1))


@qd.func
def func_signed_angle(a, v1, v2):
    s = qd.max(-1.0, qd.min(1.0, qm.dot(qm.cross(v1, v2), a)))
    c = qd.max(-1.0, qd.min(1.0, qm.dot(v1, v2)))
    return qm.atan2(s, c)


@qd.func
def func_closest_points_segments(p_a1, p_a2, p_b1, p_b2):
    e1 = p_a2 - p_a1
    e2 = p_b2 - p_b1
    e12 = p_b1 - p_a1
    d1 = qm.dot(e1, e1)
    d2 = qm.dot(e2, e2)
    r = qm.dot(e1, e2)
    s1 = qm.dot(e1, e12)
    s2 = qm.dot(e2, e12)
    den = d1 * d2 - r * r
    t = 0.0
    if den > EPS:
        t = (s1 * d2 - s2 * r) / den
    t = qm.clamp(t, 0.0, 1.0)
    u_unclamped = 0.0
    if d2 > EPS:
        u_unclamped = (t * r - s2) / d2
    u = qm.clamp(u_unclamped, 0.0, 1.0)
    if qd.abs(u - u_unclamped) > EPS:
        if d1 > EPS:
            t = (u * r + s1) / d1
        t = qm.clamp(t, 0.0, 1.0)
    return t, u


@qd.func
def func_closest_point_triangle(p, a, b, c):
    """Closest point to 'p' on the triangle (a, b, c), by the Voronoi regions of its features."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = qm.dot(ab, ap)
    d2 = qm.dot(ac, ap)
    bp = p - b
    d3 = qm.dot(ab, bp)
    d4 = qm.dot(ac, bp)
    cp = p - c
    d5 = qm.dot(ab, cp)
    d6 = qm.dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    q = a
    if d1 <= 0.0 and d2 <= 0.0:
        q = a
    elif d3 >= 0.0 and d4 <= d3:
        q = b
    elif d6 >= 0.0 and d5 <= d6:
        q = c
    elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        q = a + d1 / (d1 - d3) * ab
    elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        q = a + d2 / (d2 - d6) * ac
    elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        q = b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    else:
        denom = 1.0 / (va + vb + vc)
        q = a + ab * (vb * denom) + ac * (vc * denom)
    return q


@qd.func
def func_closest_points_segment_triangle(p0, p1, a, b, c):
    """Distance between the segment (p0, p1) and the triangle (a, b, c), the segment parameter and the triangle point."""
    seg = p1 - p0
    best_q = func_closest_point_triangle(p0, a, b, c)
    best_dist = qm.length(p0 - best_q)
    best_t = 0.0
    q1 = func_closest_point_triangle(p1, a, b, c)
    dist1 = qm.length(p1 - q1)
    if dist1 < best_dist:
        best_dist = dist1
        best_t = 1.0
        best_q = q1
    for k in qd.static(range(3)):
        u0 = a
        u1 = b
        if k == 1:
            u0 = b
            u1 = c
        elif k == 2:
            u0 = c
            u1 = a
        t, u = func_closest_points_segments(p0, p1, u0, u1)
        q = u0 + u * (u1 - u0)
        dist = qm.length(p0 + t * seg - q)
        if dist < best_dist:
            best_dist = dist
            best_t = t
            best_q = q
    n = qm.cross(b - a, c - a)
    h0 = qm.dot(n, p0 - a)
    h1 = qm.dot(n, p1 - a)
    if h0 * h1 < 0.0:
        t = h0 / (h0 - h1)
        x = p0 + t * seg
        q = func_closest_point_triangle(x, a, b, c)
        if qm.length(x - q) <= EPS + 1e-9 * qm.length(n):
            best_dist = 0.0
            best_t = t
            best_q = x
    return best_dist, best_t, best_q


class RodEntity:
    """Handle on one rod of the rod solver."""

    def __init__(
        self, solver: "RodSolver", idx, verts, rest_verts, is_loop, fixed, material, v_start, e_start, iv_start
    ):
        self.render_entity = None
        self._solver = solver
        self.idx = idx
        self.init_verts = verts
        self.rest_verts = rest_verts
        self.is_loop = is_loop
        self.fixed = fixed
        self.material = material
        self.v_start = v_start
        self.e_start = e_start
        self.iv_start = iv_start

    @property
    def n_vertices(self) -> int:
        return len(self.init_verts)

    @property
    def n_edges(self) -> int:
        return self.n_vertices if self.is_loop else self.n_vertices - 1

    @property
    def n_internal_vertices(self) -> int:
        return self.n_vertices if self.is_loop else self.n_vertices - 2

    def get_pos(self) -> torch.Tensor:
        """Vertex positions [m], shape (B, n_vertices, 3)."""
        return self._solver.get_pos()[:, self.v_start : self.v_start + self.n_vertices]

    def get_vel(self) -> torch.Tensor:
        """Vertex velocities [m/s], shape (B, n_vertices, 3)."""
        return self._solver.get_vel()[:, self.v_start : self.v_start + self.n_vertices]

    def set_pos(self, pos, envs_idx=None):
        """Teleport the vertices, shape (n_vertices, 3) or (B, n_vertices, 3), at rest velocity and twist."""
        self._solver.set_rod_pos(self, pos, envs_idx)

    def set_vel(self, vel, envs_idx=None):
        """Set the vertex velocities [m/s], shape (n_vertices, 3) or (B, n_vertices, 3)."""
        self._solver.set_rod_vel(self, vel, envs_idx)

    def set_stiffness(self, K=None, E=None, G=None, envs_idx=None):
        """Set the stretching (K), bending (E) and twisting (G) moduli [Pa] of the rod, those left None unchanged."""
        self._solver.set_rod_params(self, envs_idx, K=K, E=E, G=G)

    def set_plasticity(self, plastic_yield=None, plastic_creep=None, envs_idx=None):
        """Set the bending yield curvature and creep rate of the rod, those left None unchanged."""
        self._solver.set_rod_params(self, envs_idx, plastic_yield=plastic_yield, plastic_creep=plastic_creep)

    def set_friction(self, static_friction=None, kinetic_friction=None, envs_idx=None):
        """Set the static and kinetic friction coefficients of the rod against rods, those left None unchanged."""
        self._solver.set_rod_friction(self, static_friction, kinetic_friction, envs_idx)

    def set_fixed(self, verts_ids, fixed: bool = True):
        self._solver.set_fixed(self.v_start + np.asarray(verts_ids, dtype=np.int64).reshape(-1), fixed)

    def attach_to_link(self, link, verts_ids, envs_idx=None):
        """Weld the given local vertices to a rigid link at their current offset from it."""
        self._solver.attach(self.v_start + np.asarray(verts_ids, dtype=np.int64).reshape(-1), link, envs_idx)

    def detach(self, verts_ids=None, envs_idx=None):
        ids = np.arange(self.n_vertices) if verts_ids is None else np.asarray(verts_ids, dtype=np.int64).reshape(-1)
        self._solver.detach(self.v_start + ids, envs_idx)


@qd.data_oriented
class RodSolver:
    def __init__(self, sim: "Simulator", options: RodOptions | None = None):
        self.sim = sim
        self.options = options or RodOptions()
        self.entities: list[RodEntity] = []
        self._is_built = False
        self._n_vertices = 0
        self._n_edges = 0
        self._n_internal_vertices = 0
        opt_in(SDFInfo, cond=lambda: self.is_active and self.sim.rigid_solver.is_active)

    @property
    def is_active(self) -> bool:
        return len(self.entities) > 0

    @property
    def is_built(self) -> bool:
        return self._is_built

    @property
    def n_vertices(self) -> int:
        return self._n_vertices

    def add_rod(
        self,
        vertices=None,
        material: RodMaterial | None = None,
        *,
        rest_vertices=None,
        rest_state: Literal["default", "straight"] = "default",
        is_loop: bool | None = None,
        fixed: bool = False,
        surface: "gs.surfaces.Surface | None" = None,
        visualize: bool = True,
        **sample_kwargs,
    ) -> RodEntity:
        """
        Add a rod through the given world vertices, shape (n_vertices, 3), or through those 'sample_rod_vertices'
        samples from the keyword arguments. The rest shape is the initial one ('default'), a straight line of the same
        edge lengths ('straight'), or the given rest vertices. 'is_loop' closes the rod with an edge from its last
        vertex to its first, and defaults to True for a sampled full circle (type 'circle' with no gap), False
        otherwise. With 'visualize', the rod is drawn as a tube with the given surface, whose textures wrap around the
        tube and repeat once per segment along it.
        """
        if self._is_built:
            gs.raise_exception("Rods must be added before the scene is built.")
        material = material or RodMaterial()
        if is_loop is None:
            is_loop = vertices is None and sample_kwargs.get("type") == "circle" and sample_kwargs.get("gap", 0) == 0
        verts = sample_rod_vertices(**sample_kwargs) if vertices is None else np.asarray(vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < (3 if is_loop else 2):
            gs.raise_exception(
                f"A rod needs at least {3 if is_loop else 2} vertices of shape (n, 3), got {verts.shape}."
            )
        n = len(verts)
        if rest_vertices is not None:
            rest = np.asarray(rest_vertices, dtype=np.float64)
            if rest.shape != verts.shape:
                gs.raise_exception("'rest_vertices' must have the shape of the vertices.")
        elif rest_state == "straight":
            if is_loop:
                gs.raise_exception("A loop has no straight rest state.")
            lengths = np.linalg.norm(np.diff(verts, axis=0), axis=1)
            rest = np.zeros_like(verts)
            rest[1:, 0] = np.cumsum(lengths)
        else:
            rest = verts.copy()
        entity = RodEntity(
            self,
            len(self.entities),
            verts,
            rest,
            is_loop,
            fixed,
            material,
            self._n_vertices,
            self._n_edges,
            self._n_internal_vertices,
        )
        if visualize:
            tube = self._tube_mesh(verts, material.segment_radius, is_loop)
            entity.render_entity = self.sim.scene.add_entity(
                spec=gs.entities.Kinematic(
                    morph=gs.morphs.MeshSet(files=(tube,), pos=(0.0, 0.0, 0.0), fixed=True),
                    surface=surface if surface is not None else gs.surfaces.Default(color=(0.75, 0.55, 0.35)),
                    dynamic_vertices=gs.surfaces.DynamicVertices(is_batched=True),
                )
            )
        self.entities.append(entity)
        self._n_vertices += n
        self._n_edges += entity.n_edges
        self._n_internal_vertices += entity.n_internal_vertices
        return entity

    @staticmethod
    def _tube_mesh(verts: np.ndarray, radius: float, is_loop: bool):
        radii = np.full(len(verts), radius)
        return mesh_from_centerline(
            verts,
            radii,
            radial_segs=TUBE_RADIAL_SEGS,
            cap_segs=TUBE_CAP_SEGS,
            endcaps=True,
            is_loop=is_loop,
            smooth_joints=True,
            process=False,
        )

    def update_render(self) -> None:
        """Rewrite the tube of every visualized rod around its current centerline, in every environment."""
        if not (self.is_active and self._is_built):
            return
        verts_all = self.get_pos().cpu().numpy()
        for entity in self.entities:
            if entity.render_entity is None:
                continue
            verts = verts_all[:, entity.v_start : entity.v_start + entity.n_vertices]
            radius = entity.material.segment_radius
            tubes = np.stack([self._tube_mesh(verts[i_b], radius, entity.is_loop).vertices for i_b in range(self._B)])
            entity.render_entity.set_vverts(tubes if self.sim.n_envs > 0 else tubes[0])

    # ------------------------------------------------------------------------------------
    # --------------------------------------- build --------------------------------------
    # ------------------------------------------------------------------------------------

    def build(self) -> None:
        if not self.is_active:
            return
        self._B = self.sim._B
        rigid = self.sim.rigid_solver
        self._is_coupled = bool(rigid.is_active)
        self._wrench_exact = bool(rigid._is_external_wrench_exact) if self._is_coupled else False
        self._n_geoms = int(rigid.n_geoms) if self._is_coupled else 0
        g = self.options.gravity if self.options.gravity is not None else self.sim.options.gravity
        self._gravity = tuple(float(x) for x in g)
        self._init_fields()
        self._init_pairs()
        for entity in self.entities:
            self._add_to_fields(entity)
        self._kernel_snapshot_init()
        self._is_built = True

    def _init_fields(self) -> None:
        B = self._B
        n_r = len(self.entities)
        n_v = self._n_vertices
        n_e = self._n_edges
        n_iv = max(self._n_internal_vertices, 1)
        vec3, f = gs.qd_vec3, gs.qd_float

        self.rods_info = qd.types.struct(
            first_vert_idx=gs.qd_int, first_edge_idx=gs.qd_int, n_verts=gs.qd_int, is_loop=gs.qd_int
        ).field(shape=(n_r,), layout=qd.Layout.SOA)
        self.rods_param = qd.types.struct(
            K=f, E=f, G=f, use_inextensible=gs.qd_int, plastic_yield=f, plastic_creep=f
        ).field(shape=(n_r, B), layout=qd.Layout.SOA)

        self.vertices_info = qd.types.struct(rod_idx=gs.qd_int).field(shape=(n_v,), layout=qd.Layout.SOA)
        self.vertices_param = qd.types.struct(
            mass=f, radius=f, mu_s=f, mu_k=f, contact_stiffness=f, contact_damping_ratio=f, max_speed=f
        ).field(shape=(n_v, B), layout=qd.Layout.SOA)
        self.vertices = qd.types.struct(vert=vec3, vel=vec3).field(shape=(2, n_v, B), layout=qd.Layout.SOA)
        self.vertices_flags = qd.types.struct(fixed=gs.qd_int).field(shape=(n_v, B), layout=qd.Layout.SOA)
        self.vertex_constraints = qd.types.struct(
            constrained=gs.qd_int, link_idx=gs.qd_int, local_pos=vec3, target_pos=vec3
        ).field(shape=(n_v, B), layout=qd.Layout.SOA)
        self.gradients = qd.field(dtype=f, shape=(3 * n_v + n_e, B))

        self.edges_info = qd.types.struct(
            length_rest=f, d1_rest=vec3, d2_rest=vec3, d3_rest=vec3, vert_idx=gs.qd_int
        ).field(shape=(n_e,), layout=qd.Layout.SOA)
        self.edges = qd.types.struct(
            edge=vec3, length=f, d1=vec3, d2=vec3, d3=vec3, d1_ref=vec3, d2_ref=vec3, theta=f, omega=f
        ).field(shape=(2, n_e, B), layout=qd.Layout.SOA)

        self.internal_vertices_info = qd.types.struct(twist_rest=f, edge_idx=gs.qd_int).field(
            shape=(n_iv,), layout=qd.Layout.SOA
        )
        self.internal_vertices = qd.types.struct(kb=vec3, twist=f, kappa_rest=qd.types.vector(2, f)).field(
            shape=(2, n_iv, B), layout=qd.Layout.SOA
        )

        self.rigid_contacts = qd.types.struct(impulse=f, normal=vec3, t=f, point=vec3).field(
            shape=(n_e, max(self._n_geoms, 1), B), layout=qd.Layout.SOA
        )

    def _init_pairs(self) -> None:
        """The pairs of edges (by their start vertex) that may collide: none adjacent within 'adjacent_gap' on a rod."""
        gap = self.options.adjacent_gap
        starts, rods, locals_, n_verts, loops = [], [], [], [], []
        for entity in self.entities:
            for k in range(entity.n_edges):
                starts.append(entity.v_start + k)
                rods.append(entity.idx)
                locals_.append(k)
                n_verts.append(entity.n_vertices)
                loops.append(entity.is_loop)
        pairs = []
        if self.options.self_collision:
            for a in range(len(starts)):
                for b in range(a + 1, len(starts)):
                    if rods[a] == rods[b]:
                        d = locals_[b] - locals_[a]
                        if loops[a]:
                            if d < gap + 1 or locals_[a] + n_verts[a] - locals_[b] < gap + 1:
                                continue
                        elif d < gap + 1:
                            continue
                    pairs.append((starts[a], starts[b]))
        self._n_pairs = len(pairs)
        n_p = max(self._n_pairs, 1)
        self.rr_pairs = qd.Vector.field(2, dtype=gs.qd_int, shape=(n_p,))
        self.rr_state = qd.types.struct(normal=gs.qd_vec3, penetration=gs.qd_float).field(
            shape=(n_p, self._B), layout=qd.Layout.SOA
        )
        if self._n_pairs > 0:
            self.rr_pairs.from_numpy(np.asarray(pairs, dtype=gs.np_int))

    def _add_to_fields(self, entity: RodEntity) -> None:
        m = entity.material
        self._kernel_add_rod(
            entity.idx,
            int(entity.is_loop),
            int(m.use_inextensible),
            float(m.K),
            float(m.E),
            float(m.G),
            float(m.plastic_yield),
            float(m.plastic_creep),
            entity.v_start,
            entity.e_start,
            entity.iv_start,
            entity.n_vertices,
        )
        rest = np.ascontiguousarray(entity.rest_verts, dtype=gs.np_float)
        self._kernel_finalize_rest_states(
            entity.idx,
            entity.v_start,
            entity.e_start,
            entity.iv_start,
            entity.n_vertices,
            float(m.segment_mass),
            float(m.segment_radius),
            float(m.static_friction),
            float(m.kinetic_friction),
            float(m.contact_stiffness),
            float(m.contact_damping_ratio),
            float(m.max_speed),
            rest,
        )
        verts = np.ascontiguousarray(entity.init_verts, dtype=gs.np_float)
        self._kernel_finalize_states(
            entity.idx, entity.v_start, entity.e_start, entity.iv_start, entity.n_vertices, int(entity.fixed), verts
        )

    @qd.kernel
    def _kernel_add_rod(
        self,
        i_r: int,
        is_loop: int,
        use_inextensible: int,
        K: float,
        E: float,
        G: float,
        plastic_yield: float,
        plastic_creep: float,
        v_start: int,
        e_start: int,
        iv_start: int,
        n_verts: int,
    ):
        for i_b in range(self._B):
            self.rods_param[i_r, i_b].K = K
            self.rods_param[i_r, i_b].E = E
            self.rods_param[i_r, i_b].G = G
            self.rods_param[i_r, i_b].use_inextensible = use_inextensible
            self.rods_param[i_r, i_b].plastic_yield = plastic_yield
            self.rods_param[i_r, i_b].plastic_creep = plastic_creep
        self.rods_info[i_r].is_loop = is_loop
        self.rods_info[i_r].first_vert_idx = v_start
        self.rods_info[i_r].first_edge_idx = e_start
        self.rods_info[i_r].n_verts = n_verts
        for i_v in range(n_verts):
            self.vertices_info[v_start + i_v].rod_idx = i_r
        n_edges = n_verts - 1
        if is_loop:
            n_edges = n_verts
        for i_e in range(n_edges):
            self.edges_info[e_start + i_e].vert_idx = v_start + i_e
        n_iv = n_verts - 2
        if is_loop:
            n_iv = n_verts
        for i_iv in range(n_iv):
            i_e = e_start + i_iv
            if is_loop:
                i_e = e_start + (i_iv - 1 + n_iv) % n_iv
            self.internal_vertices_info[iv_start + i_iv].edge_idx = i_e

    @qd.kernel
    def _kernel_finalize_rest_states(
        self,
        i_r: int,
        v_start: int,
        e_start: int,
        iv_start: int,
        n_verts: int,
        segment_mass: float,
        segment_radius: float,
        static_friction: float,
        kinetic_friction: float,
        contact_stiffness: float,
        contact_damping_ratio: float,
        max_speed: float,
        verts_rest: qd.types.ndarray(),
    ):
        for i_v, i_b in qd.ndrange(n_verts, self._B):
            self.vertices_param[v_start + i_v, i_b].mass = segment_mass
            self.vertices_param[v_start + i_v, i_b].radius = segment_radius
            self.vertices_param[v_start + i_v, i_b].mu_s = static_friction
            self.vertices_param[v_start + i_v, i_b].mu_k = kinetic_friction
            self.vertices_param[v_start + i_v, i_b].contact_stiffness = contact_stiffness
            self.vertices_param[v_start + i_v, i_b].contact_damping_ratio = contact_damping_ratio
            self.vertices_param[v_start + i_v, i_b].max_speed = max_speed
        is_loop = self.rods_info[i_r].is_loop
        n_edges = n_verts - 1
        if is_loop:
            n_edges = n_verts
        qd.loop_config(serialize=True)
        for i_e in range(n_edges):
            i_g = e_start + i_e
            i_next = (i_e + 1) % n_verts
            edge = qd.Vector.zero(gs.qd_float, 3)
            for j in qd.static(range(3)):
                edge[j] = verts_rest[i_next, j] - verts_rest[i_e, j]
            self.edges_info[i_g].length_rest = qm.length(edge)
            d3 = edge.normalized()
            self.edges_info[i_g].d3_rest = d3
            d1 = func_perpendicular(d3)
            if i_e > 0:
                d1 = func_parallel_transport(self.edges_info[i_g - 1].d3_rest, d3, self.edges_info[i_g - 1].d1_rest)
            self.edges_info[i_g].d1_rest = d1
            self.edges_info[i_g].d2_rest = qm.cross(d3, d1)
        if is_loop:
            e_end = e_start + n_edges - 1
            d1_back = func_parallel_transport(
                self.edges_info[e_end].d3_rest, self.edges_info[e_start].d3_rest, self.edges_info[e_end].d1_rest
            )
            holonomy = func_signed_angle(self.edges_info[e_start].d3_rest, d1_back, self.edges_info[e_start].d1_rest)
            for i_e in range(n_edges):
                i_g = e_start + i_e
                ang = -holonomy * (qd.cast(i_e, gs.qd_float) / qd.cast(n_edges, gs.qd_float))
                c = qd.cos(ang)
                s = qd.sin(ang)
                d1 = self.edges_info[i_g].d1_rest
                d2 = self.edges_info[i_g].d2_rest
                self.edges_info[i_g].d1_rest = c * d1 + s * d2
                self.edges_info[i_g].d2_rest = -s * d1 + c * d2
        n_iv = n_verts - 2
        if is_loop:
            n_iv = n_verts
        for i_iv in range(n_iv):
            i_g = iv_start + i_iv
            e_s, e_e = self._func_hinge_edges(i_g)
            kb = func_curvature_binormal(self.edges_info[e_s].d3_rest, self.edges_info[e_e].d3_rest)
            kappa = qd.Vector(
                [
                    0.5 * qm.dot(kb, self.edges_info[e_s].d2_rest + self.edges_info[e_e].d2_rest),
                    -0.5 * qm.dot(kb, self.edges_info[e_s].d1_rest + self.edges_info[e_e].d1_rest),
                ],
                dt=gs.qd_float,
            )
            self.internal_vertices_info[i_g].twist_rest = 0.0
            for i_b in range(self._B):
                self.internal_vertices[CUR, i_g, i_b].kappa_rest = kappa

    @qd.kernel
    def _kernel_finalize_states(
        self,
        i_r: int,
        v_start: int,
        e_start: int,
        iv_start: int,
        n_verts: int,
        fixed: int,
        verts: qd.types.ndarray(),
    ):
        for i_v, i_b in qd.ndrange(n_verts, self._B):
            i_g = v_start + i_v
            p = qd.Vector([verts[i_v, 0], verts[i_v, 1], verts[i_v, 2]], dt=gs.qd_float)
            self.vertices[CUR, i_g, i_b].vert = p
            self.vertices[CUR, i_g, i_b].vel = qd.Vector.zero(gs.qd_float, 3)
            self.vertices_flags[i_g, i_b].fixed = fixed
            self.vertex_constraints[i_g, i_b].constrained = 0
            self.vertex_constraints[i_g, i_b].link_idx = -1
            self.vertex_constraints[i_g, i_b].local_pos = qd.Vector.zero(gs.qd_float, 3)
            self.vertex_constraints[i_g, i_b].target_pos = p
        for i_b in range(self._B):
            self._func_init_rod_frames(i_r, i_b)

    @qd.func
    def _func_init_rod_frames(self, i_r, i_b):
        """Edges, space-parallel reference frames, zero twist and curvature binormals of a rod from its vertices."""
        e_start = self.rods_info[i_r].first_edge_idx
        v_start = self.rods_info[i_r].first_vert_idx
        n_verts = self.rods_info[i_r].n_verts
        is_loop = self.rods_info[i_r].is_loop
        n_edges = n_verts - 1
        if is_loop:
            n_edges = n_verts
        for i_e in range(n_edges):
            i_g = e_start + i_e
            v_s, v_e = self._func_edge_vertices(i_g)
            edge = self.vertices[CUR, v_e, i_b].vert - self.vertices[CUR, v_s, i_b].vert
            self.edges[CUR, i_g, i_b].edge = edge
            self.edges[CUR, i_g, i_b].length = qm.length(edge)
            d3 = edge.normalized()
            self.edges[CUR, i_g, i_b].d3 = d3
            d1 = func_perpendicular(d3)
            if i_e > 0:
                d1 = func_parallel_transport(self.edges[CUR, i_g - 1, i_b].d3, d3, self.edges[CUR, i_g - 1, i_b].d1)
            d2 = qm.cross(d3, d1)
            self.edges[CUR, i_g, i_b].d1 = d1
            self.edges[CUR, i_g, i_b].d2 = d2
            self.edges[CUR, i_g, i_b].d1_ref = d1
            self.edges[CUR, i_g, i_b].d2_ref = d2
            self.edges[CUR, i_g, i_b].theta = 0.0
            self.edges[CUR, i_g, i_b].omega = 0.0
        iv_start = 0
        for k in range(i_r):
            n_k = self.rods_info[k].n_verts
            if self.rods_info[k].is_loop:
                iv_start += n_k
            else:
                iv_start += n_k - 2
        n_iv = n_verts - 2
        if is_loop:
            n_iv = n_verts
        for i_iv in range(n_iv):
            i_g = iv_start + i_iv
            e_s, e_e = self._func_hinge_edges(i_g)
            self.internal_vertices[CUR, i_g, i_b].kb = func_curvature_binormal(
                self.edges[CUR, e_s, i_b].d3, self.edges[CUR, e_e, i_b].d3
            )
            self.internal_vertices[CUR, i_g, i_b].twist = 0.0
        for i_v in range(n_verts):
            self._func_copy_vertex(v_start + i_v, i_b, NXT, CUR)

    @qd.kernel
    def _kernel_snapshot_init(self):
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            self._func_copy_internal_vertex(i_iv, i_b, NXT, CUR)
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            self._func_copy_edge(i_e, i_b, NXT, CUR)
        for i_e, i_g, i_b in qd.ndrange(self._n_edges, self.rigid_contacts.shape[1], self._B):
            self.rigid_contacts[i_e, i_g, i_b].impulse = 0.0
            self.rigid_contacts[i_e, i_g, i_b].normal = qd.Vector.zero(gs.qd_float, 3)
        for i_p, i_b in qd.ndrange(self.rr_state.shape[0], self._B):
            self.rr_state[i_p, i_b].normal = qd.Vector.zero(gs.qd_float, 3)
            self.rr_state[i_p, i_b].penetration = 0.0

    # ------------------------------------------------------------------------------------
    # ------------------------------------- topology -------------------------------------
    # ------------------------------------------------------------------------------------

    @qd.func
    def _func_edge_vertices(self, i_e):
        v_s = self.edges_info[i_e].vert_idx
        i_r = self.vertices_info[v_s].rod_idx
        v_e = v_s + 1
        if self.rods_info[i_r].is_loop:
            first = self.rods_info[i_r].first_vert_idx
            n = self.rods_info[i_r].n_verts
            v_e = first + (v_s - first + 1) % n
        return v_s, v_e

    @qd.func
    def _func_next_vertex(self, i_v):
        i_r = self.vertices_info[i_v].rod_idx
        out = i_v + 1
        if self.rods_info[i_r].is_loop:
            first = self.rods_info[i_r].first_vert_idx
            n = self.rods_info[i_r].n_verts
            out = first + (i_v - first + 1) % n
        return out

    @qd.func
    def _func_hinge_edges(self, i_iv):
        e_s = self.internal_vertices_info[i_iv].edge_idx
        i_r = self.vertices_info[self.edges_info[e_s].vert_idx].rod_idx
        e_e = e_s + 1
        if self.rods_info[i_r].is_loop:
            first = self.rods_info[i_r].first_edge_idx
            n = self.rods_info[i_r].n_verts
            e_e = first + (e_s - first + 1) % n
        return e_s, e_e

    @qd.func
    def _func_hinge_vertices(self, e_s):
        v_s = self.edges_info[e_s].vert_idx
        v_m = self._func_next_vertex(v_s)
        v_e = self._func_next_vertex(v_m)
        return v_s, v_m, v_e

    @qd.func
    def _func_copy_vertex(self, i_v, i_b, dst, src):
        self.vertices[dst, i_v, i_b].vert = self.vertices[src, i_v, i_b].vert
        self.vertices[dst, i_v, i_b].vel = self.vertices[src, i_v, i_b].vel

    @qd.func
    def _func_copy_edge(self, i_e, i_b, dst, src):
        self.edges[dst, i_e, i_b].edge = self.edges[src, i_e, i_b].edge
        self.edges[dst, i_e, i_b].length = self.edges[src, i_e, i_b].length
        self.edges[dst, i_e, i_b].d1 = self.edges[src, i_e, i_b].d1
        self.edges[dst, i_e, i_b].d2 = self.edges[src, i_e, i_b].d2
        self.edges[dst, i_e, i_b].d3 = self.edges[src, i_e, i_b].d3
        self.edges[dst, i_e, i_b].d1_ref = self.edges[src, i_e, i_b].d1_ref
        self.edges[dst, i_e, i_b].d2_ref = self.edges[src, i_e, i_b].d2_ref
        self.edges[dst, i_e, i_b].theta = self.edges[src, i_e, i_b].theta
        self.edges[dst, i_e, i_b].omega = self.edges[src, i_e, i_b].omega

    @qd.func
    def _func_copy_internal_vertex(self, i_iv, i_b, dst, src):
        self.internal_vertices[dst, i_iv, i_b].kb = self.internal_vertices[src, i_iv, i_b].kb
        self.internal_vertices[dst, i_iv, i_b].twist = self.internal_vertices[src, i_iv, i_b].twist
        self.internal_vertices[dst, i_iv, i_b].kappa_rest = self.internal_vertices[src, i_iv, i_b].kappa_rest

    @qd.func
    def _func_is_driven(self, i_v, i_b):
        return self.vertices_flags[i_v, i_b].fixed != 0 or self.vertex_constraints[i_v, i_b].constrained != 0

    @qd.func
    def _func_inv_mass(self, i_v, i_b):
        mass = self.vertices_param[i_v, i_b].mass
        inv_mass = 0.0
        if not (self._func_is_driven(i_v, i_b) or mass <= 0.0):
            inv_mass = 1.0 / mass
        return inv_mass

    # ------------------------------------------------------------------------------------
    # ------------------------------------- stepping -------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self) -> None:
        if not self.is_active:
            return
        dt = float(self.sim._substep_dt)
        self._kernel_begin_substep()
        self._kernel_stretching()
        self._kernel_bending()
        self._kernel_twisting()
        damping = float(self.options.damping)
        angular_damping = float(self.options.angular_damping)
        gravity = self._gravity
        self._kernel_update_velocities(dt, damping, angular_damping, gravity[0], gravity[1], gravity[2])

    def substep_post_coupling(self) -> None:
        if not self.is_active:
            return
        dt = float(self.sim._substep_dt)
        rigid = self.sim.rigid_solver
        if self._is_coupled:
            self._kernel_update_attached_targets(rigid.dyn_state.links)
        self._kernel_integrate(dt)
        for i in range(self.options.n_pbd_iters):
            self._kernel_inextensibility()
            if self._n_pairs > 0:
                self._kernel_self_collision(i)
            if self._is_coupled:
                self._kernel_rigid_contact(
                    i,
                    dt,
                    rigid.dyn_state.geoms,
                    rigid.dyn_state.links,
                    rigid.dyn_info.geoms,
                    rigid.dyn_info.links,
                    rigid.dyn_info.verts,
                    rigid.dyn_info.faces,
                    rigid.rigid_info,
                    rigid.collider.sdf.sdf_info,
                    rigid.rigid_config,
                    rigid.collider.collider_config,
                )
            self._kernel_rigid_friction(dt, rigid.dyn_state.links, rigid.dyn_info.geoms)
        self._kernel_update_edges_and_frames()
        self._kernel_velocities_after_projection(dt)
        if self._n_pairs > 0:
            self._kernel_self_friction(dt)
        self._kernel_hard_constraints(dt)
        self._kernel_commit()

    @qd.kernel
    def _kernel_begin_substep(self):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            self._func_copy_vertex(i_v, i_b, NXT, CUR)
            for k in qd.static(range(3)):
                self.gradients[3 * i_v + k, i_b] = 0.0
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            self.edges[NXT, i_e, i_b].theta = self.edges[CUR, i_e, i_b].theta
            self.edges[NXT, i_e, i_b].omega = self.edges[CUR, i_e, i_b].omega
            self.gradients[3 * self._n_vertices + i_e, i_b] = 0.0
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            self.internal_vertices[NXT, i_iv, i_b].kappa_rest = self.internal_vertices[CUR, i_iv, i_b].kappa_rest

    @qd.func
    def _func_add_vert_gradient(self, i_v, i_b, g):
        for k in qd.static(range(3)):
            qd.atomic_add(self.gradients[3 * i_v + k, i_b], g[k])

    @qd.kernel
    def _kernel_stretching(self):
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_s, v_e = self._func_edge_vertices(i_e)
            i_r = self.vertices_info[v_s].rod_idx
            K = self.rods_param[i_r, i_b].K
            if K > 0.0:
                r = 0.5 * (self.vertices_param[v_s, i_b].radius + self.vertices_param[v_e, i_b].radius)
                A = pi * r * r
                strain = self.edges[CUR, i_e, i_b].length / self.edges_info[i_e].length_rest - 1.0
                g = K * A * strain * self.edges[CUR, i_e, i_b].d3
                self._func_add_vert_gradient(v_s, i_b, -g)
                self._func_add_vert_gradient(v_e, i_b, g)

    @qd.kernel
    def _kernel_bending(self):
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            e_s, e_e = self._func_hinge_edges(i_iv)
            v_s, v_m, v_e = self._func_hinge_vertices(e_s)
            i_r = self.vertices_info[v_s].rod_idx
            E = self.rods_param[i_r, i_b].E
            if E > 0.0:
                r = self.vertices_param[v_m, i_b].radius
                A = pi * r * r
                B11 = E * A * r * r / 4.0
                B22 = B11
                kb = self.internal_vertices[CUR, i_iv, i_b].kb
                l_s = self.edges_info[e_s].length_rest
                l_e = self.edges_info[e_e].length_rest
                l_i = 0.5 * (l_s + l_e)
                d1_s = self.edges[CUR, e_s, i_b].d1
                d2_s = self.edges[CUR, e_s, i_b].d2
                d3_s = self.edges[CUR, e_s, i_b].d3
                d1_e = self.edges[CUR, e_e, i_b].d1
                d2_e = self.edges[CUR, e_e, i_b].d2
                d3_e = self.edges[CUR, e_e, i_b].d3
                kappa1 = 0.5 * qm.dot(kb, d2_s + d2_e)
                kappa2 = -0.5 * qm.dot(kb, d1_s + d1_e)

                kappa = qd.Vector([kappa1, kappa2], dt=gs.qd_float)
                kappa_rest = self.internal_vertices[CUR, i_iv, i_b].kappa_rest
                elastic = kappa - kappa_rest
                yield_thres = self.rods_param[i_r, i_b].plastic_yield
                elastic_sq = qm.dot(elastic, elastic)
                excess_sq = qd.max(0.0, elastic_sq - yield_thres * yield_thres)
                kappa_rest = (
                    kappa_rest + (self.rods_param[i_r, i_b].plastic_creep * excess_sq / (elastic_sq + EPS)) * elastic
                )
                self.internal_vertices[NXT, i_iv, i_b].kappa_rest = kappa_rest

                chi = 1.0 + qm.dot(d3_s, d3_e)
                d1_t = (d1_s + d1_e) / chi
                d2_t = (d2_s + d2_e) / chi
                d3_t = (d3_s + d3_e) / chi
                dk1_de_s = qm.cross(d2_t, -d3_e / l_s) - kappa1 * d3_t / l_s
                dk1_de_e = qm.cross(d2_t, d3_s / l_e) - kappa1 * d3_t / l_e
                dk2_de_s = qm.cross(d1_t, d3_e / l_s) - kappa2 * d3_t / l_s
                dk2_de_e = qm.cross(d1_t, -d3_s / l_e) - kappa2 * d3_t / l_e

                c1 = B11 * (kappa1 - kappa_rest[0]) / l_i
                c2 = B22 * (kappa2 - kappa_rest[1]) / l_i
                g_s = -(c1 * dk1_de_s + c2 * dk2_de_s)
                g_m = c1 * (dk1_de_s - dk1_de_e) + c2 * (dk2_de_s - dk2_de_e)
                g_e = c1 * dk1_de_e + c2 * dk2_de_e
                self._func_add_vert_gradient(v_s, i_b, g_s)
                self._func_add_vert_gradient(v_m, i_b, g_m)
                self._func_add_vert_gradient(v_e, i_b, g_e)

                g_theta_s = -(c1 * 0.5 * qm.dot(kb, d1_s) + c2 * 0.5 * qm.dot(kb, d2_s))
                g_theta_e = -(c1 * 0.5 * qm.dot(kb, d1_e) + c2 * 0.5 * qm.dot(kb, d2_e))
                qd.atomic_add(self.gradients[3 * self._n_vertices + e_s, i_b], g_theta_s)
                qd.atomic_add(self.gradients[3 * self._n_vertices + e_e, i_b], g_theta_e)

    @qd.kernel
    def _kernel_twisting(self):
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            e_s, e_e = self._func_hinge_edges(i_iv)
            v_s, v_m, v_e = self._func_hinge_vertices(e_s)
            i_r = self.vertices_info[v_s].rod_idx
            G = self.rods_param[i_r, i_b].G
            if G > 0.0:
                r = self.vertices_param[v_m, i_b].radius
                A = pi * r * r
                beta = G * A * (2.0 * r * r) / 4.0
                kb = self.internal_vertices[CUR, i_iv, i_b].kb
                l_i = 0.5 * (self.edges_info[e_s].length_rest + self.edges_info[e_e].length_rest)
                c = (
                    beta
                    / l_i
                    * (self.internal_vertices[CUR, i_iv, i_b].twist - self.internal_vertices_info[i_iv].twist_rest)
                )
                gm_s = -kb / (2.0 * self.edges[CUR, e_s, i_b].length)
                gm_e = kb / (2.0 * self.edges[CUR, e_e, i_b].length)
                self._func_add_vert_gradient(v_s, i_b, c * gm_s)
                self._func_add_vert_gradient(v_m, i_b, -c * (gm_s + gm_e))
                self._func_add_vert_gradient(v_e, i_b, c * gm_e)
                qd.atomic_add(self.gradients[3 * self._n_vertices + e_s, i_b], -c)
                qd.atomic_add(self.gradients[3 * self._n_vertices + e_e, i_b], c)

    @qd.kernel
    def _kernel_update_velocities(
        self, dt: float, damping: float, angular_damping: float, gx: float, gy: float, gz: float
    ):
        gravity = qd.Vector([gx, gy, gz], dt=gs.qd_float)
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            if not self._func_is_driven(i_v, i_b):
                g = qd.Vector(
                    [
                        self.gradients[3 * i_v + 0, i_b],
                        self.gradients[3 * i_v + 1, i_b],
                        self.gradients[3 * i_v + 2, i_b],
                    ],
                    dt=gs.qd_float,
                )
                vel = self.vertices[NXT, i_v, i_b].vel - g / self.vertices_param[i_v, i_b].mass * dt
                vel = vel * qd.exp(-dt * damping)
                self.vertices[NXT, i_v, i_b].vel = vel + dt * gravity
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_s, v_e = self._func_edge_vertices(i_e)
            if not (self._func_is_driven(v_s, i_b) and self._func_is_driven(v_e, i_b)):
                omega = self.edges[NXT, i_e, i_b].omega - self.gradients[3 * self._n_vertices + i_e, i_b] * dt
                self.edges[NXT, i_e, i_b].omega = omega * qd.exp(-dt * angular_damping)

    @qd.kernel
    def _kernel_update_attached_targets(self, links_state: LinksState):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            if self.vertex_constraints[i_v, i_b].constrained != 0:
                i_l = self.vertex_constraints[i_v, i_b].link_idx
                self.vertex_constraints[i_v, i_b].target_pos = gu.qd_transform_by_trans_quat(
                    self.vertex_constraints[i_v, i_b].local_pos, links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
                )

    @qd.func
    def _func_segment_geom_distance(
        self,
        i_g,
        i_b,
        p0,
        p1,
        geoms_state: GeomsState,
        geoms_info: GeomsInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        rigid_info: RigidInfo,
        sdf_info: SDFInfo,
        collider_config: qd.template(),
    ):
        """Signed distance of the segment (p0, p1) to a rigid geom, the segment parameter there and the contact normal.

        Planes and spheres take the closed form of their SDF at the closest point of the segment, capsules the distance
        between the segment and their axis. Other geoms take the
        closest point over the triangles of their collision mesh, exact at any distance, and the SDF at the endpoints and
        at that point when one of them is inside the geom, where the SDF grid is always valid.
        """
        geom_type = geoms_info.type[i_g]
        g_pos = geoms_state.pos[i_g, i_b]
        g_quat = geoms_state.quat[i_g, i_b]
        seg = p1 - p0
        seg_sq = qm.dot(seg, seg)
        t_center = 0.0
        if seg_sq > EPS:
            t_center = qm.clamp(qm.dot(g_pos - p0, seg) / seg_sq, 0.0, 1.0)
        signed_dist = sdf.sdf_func_world(i_g, i_b, p0, geoms_state, geoms_info, sdf_info)
        t_best = 0.0
        sd1 = sdf.sdf_func_world(i_g, i_b, p1, geoms_state, geoms_info, sdf_info)
        if sd1 < signed_dist:
            signed_dist = sd1
            t_best = 1.0
        is_closed_form = geom_type == gs.GEOM_TYPE.PLANE or geom_type == gs.GEOM_TYPE.SPHERE
        is_capsule = geom_type == gs.GEOM_TYPE.CAPSULE
        t_mesh = t_center
        dist_mesh = 0.0
        q_mesh = p0
        normal_capsule = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
        if is_closed_form:
            sd_c = sdf.sdf_func_world(i_g, i_b, p0 + t_center * seg, geoms_state, geoms_info, sdf_info)
            if sd_c < signed_dist:
                signed_dist = sd_c
                t_best = t_center
        elif is_capsule:
            half_axis = gu.qd_transform_by_quat_fast(
                qd.Vector([0.0, 0.0, 0.5 * geoms_info.data[i_g][1]], dt=gs.qd_float), g_quat
            )
            t_c, u_c = func_closest_points_segments(p0, p1, g_pos - half_axis, g_pos + half_axis)
            d_c = p0 + t_c * seg - (g_pos + (2.0 * u_c - 1.0) * half_axis)
            n_c = d_c.norm()
            signed_dist = n_c - geoms_info.data[i_g][0]
            t_best = t_c
            if n_c > EPS:
                normal_capsule = d_c / n_c
        else:
            dist_mesh = gs.qd_float(1.0e10)
            for i_f in range(geoms_info.face_start[i_g], geoms_info.face_end[i_g]):
                i_va = faces_info.verts_idx[i_f][0]
                i_vb = faces_info.verts_idx[i_f][1]
                i_vc = faces_info.verts_idx[i_f][2]
                a = gu.qd_transform_by_trans_quat(verts_info.init_pos[i_va], g_pos, g_quat)
                b = gu.qd_transform_by_trans_quat(verts_info.init_pos[i_vb], g_pos, g_quat)
                c = gu.qd_transform_by_trans_quat(verts_info.init_pos[i_vc], g_pos, g_quat)
                dist, t, q = func_closest_points_segment_triangle(p0, p1, a, b, c)
                if dist < dist_mesh:
                    dist_mesh = dist
                    t_mesh = t
                    q_mesh = q
            sd_m = sdf.sdf_func_world(i_g, i_b, p0 + t_mesh * seg, geoms_state, geoms_info, sdf_info)
            if sd_m < signed_dist:
                signed_dist = sd_m
                t_best = t_mesh
        normal = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
        if is_capsule:
            normal = normal_capsule
        elif not is_closed_form and signed_dist >= 0.0:
            signed_dist = dist_mesh
            t_best = t_mesh
            if dist_mesh > EPS:
                normal = (p0 + t_mesh * seg - q_mesh) / dist_mesh
            else:
                normal = sdf.sdf_func_normal_world(
                    i_g, i_b, p0 + t_mesh * seg, geoms_state, geoms_info, rigid_info, sdf_info, collider_config
                )
        else:
            normal = sdf.sdf_func_normal_world(
                i_g, i_b, p0 + t_best * seg, geoms_state, geoms_info, rigid_info, sdf_info, collider_config
            )
        return signed_dist, t_best, normal

    @qd.kernel
    def _kernel_rigid_contact(
        self,
        iter_idx: int,
        dt: float,
        geoms_state: GeomsState,
        links_state: LinksState,
        geoms_info: GeomsInfo,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        rigid_info: RigidInfo,
        sdf_info: SDFInfo,
        rigid_config: qd.template(),
        collider_config: qd.template(),
    ):
        # Each segment is a capsule, and each of its contacts an inequality constraint C = signed distance - radius >= 0
        # of compliance 1 / contact_stiffness acting on its two vertices through the contact parameter t, whose
        # multiplier 'impulse' accumulates over the iterations and stays non-negative. The compliance keeps a segment
        # pinched between two geoms closer than its diameter at a finite force, where a rigid contact has none. The
        # reaction on a movable link is the multiplier over the squared substep, an undamped spring that throws a light
        # link such as a finger back at its approach speed, so the constraint carries the damping term of compliant
        # constraints on the normal displacement of the segment relative to the surface of the link. Its coefficient is
        # contact_damping_ratio times the critical damping of the contact stiffness against the effective mass of the
        # link, the inverse of its translational inverse weight: a pinched segment cannot move away, which leaves the
        # link alone on the spring. A fixed link takes no reaction and no damping.
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_a, v_b = self._func_edge_vertices(i_e)
            w_a = self._func_inv_mass(v_a, i_b)
            w_b = self._func_inv_mass(v_b, i_b)
            radius = 0.5 * (self.vertices_param[v_a, i_b].radius + self.vertices_param[v_b, i_b].radius)
            stiffness = 0.5 * (
                self.vertices_param[v_a, i_b].contact_stiffness + self.vertices_param[v_b, i_b].contact_stiffness
            )
            compliance = 1.0 / (stiffness * dt * dt)
            damping_ratio = 0.5 * (
                self.vertices_param[v_a, i_b].contact_damping_ratio
                + self.vertices_param[v_b, i_b].contact_damping_ratio
            )
            p0_prev = self.vertices[CUR, v_a, i_b].vert
            p1_prev = self.vertices[CUR, v_b, i_b].vert
            p0 = self.vertices[NXT, v_a, i_b].vert
            p1 = self.vertices[NXT, v_b, i_b].vert
            for i_g in range(self._n_geoms):
                if iter_idx == 0:
                    self.rigid_contacts[i_e, i_g, i_b].impulse = 0.0
                lo = qd.min(p0, p1) - radius
                hi = qd.max(p0, p1) + radius
                is_near = geoms_info.type[i_g] == gs.GEOM_TYPE.PLANE or (
                    (lo <= geoms_state.aabb_max[i_g, i_b]).all() and (hi >= geoms_state.aabb_min[i_g, i_b]).all()
                )
                if w_a + w_b > 0.0 and geoms_info.needs_coup[i_g] and is_near:
                    signed_dist, t, normal = self._func_segment_geom_distance(
                        i_g,
                        i_b,
                        p0,
                        p1,
                        geoms_state,
                        geoms_info,
                        verts_info,
                        faces_info,
                        rigid_info,
                        sdf_info,
                        collider_config,
                    )
                    impulse = self.rigid_contacts[i_e, i_g, i_b].impulse
                    constraint = signed_dist - radius
                    if constraint < 0.0 or impulse > 0.0:
                        w = (1.0 - t) * (1.0 - t) * w_a + t * t * w_b
                        point = p0 + t * (p1 - p0)
                        i_l = geoms_info.link_idx[i_g]
                        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                        invweight = links_info.invweight[I_l][0]
                        gamma = 0.0
                        if invweight > EPS:
                            gamma = 2.0 * damping_ratio * qd.sqrt(stiffness / invweight) / (stiffness * dt)
                        disp = (1.0 - t) * (p0 - p0_prev) + t * (p1 - p1_prev)
                        disp_rel = qm.dot(disp - func_vel_at_point(i_l, i_b, point, links_state) * dt, normal)
                        d_impulse = (-constraint - compliance * impulse - gamma * disp_rel) / (
                            (1.0 + gamma) * w + compliance
                        )
                        d_impulse = qd.max(impulse + d_impulse, 0.0) - impulse
                        dp0 = w_a * (1.0 - t) * d_impulse * normal
                        dp1 = w_b * t * d_impulse * normal
                        p0 = p0 + dp0
                        p1 = p1 + dp1
                        for k in qd.static(range(3)):
                            qd.atomic_add(self.vertices[NXT, v_a, i_b].vert[k], dp0[k])
                            qd.atomic_add(self.vertices[NXT, v_b, i_b].vert[k], dp1[k])
                        self.rigid_contacts[i_e, i_g, i_b].impulse = impulse + d_impulse
                        self.rigid_contacts[i_e, i_g, i_b].normal = normal
                        self.rigid_contacts[i_e, i_g, i_b].t = t
                        self.rigid_contacts[i_e, i_g, i_b].point = p0 + t * (p1 - p0)

    @qd.kernel
    def _kernel_rigid_friction(self, dt: float, links_state: LinksState, geoms_info: GeomsInfo):
        # Coulomb friction acts on positions, as the contacts do: the tangential displacement of the segment relative
        # to the surface of the link over the substep is cancelled within the static cone, friction times the normal
        # displacement 'impulse * w', and cut down to that bound beyond it. A bound on the velocity instead leaves in
        # place the tangential drift that pinching on a tilted face adds through the normal corrections of every
        # substep, which creeps the segment along the face. The normal and friction multipliers act back on the link.
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_a, v_b = self._func_edge_vertices(i_e)
            w_a = self._func_inv_mass(v_a, i_b)
            w_b = self._func_inv_mass(v_b, i_b)
            for i_g in range(self._n_geoms):
                impulse = self.rigid_contacts[i_e, i_g, i_b].impulse
                if impulse > 0.0:
                    t = self.rigid_contacts[i_e, i_g, i_b].t
                    w = (1.0 - t) * (1.0 - t) * w_a + t * t * w_b
                    normal = self.rigid_contacts[i_e, i_g, i_b].normal
                    point = self.rigid_contacts[i_e, i_g, i_b].point
                    i_l = geoms_info.link_idx[i_g]
                    disp = (1.0 - t) * (self.vertices[NXT, v_a, i_b].vert - self.vertices[CUR, v_a, i_b].vert) + t * (
                        self.vertices[NXT, v_b, i_b].vert - self.vertices[CUR, v_b, i_b].vert
                    )
                    disp_rel = disp - func_vel_at_point(i_l, i_b, point, links_state) * dt
                    disp_tan = disp_rel - qm.dot(disp_rel, normal) * normal
                    disp_tan_norm = qm.length(disp_tan)
                    friction_impulse = qd.Vector.zero(gs.qd_float, 3)
                    if w > 0.0:
                        disp_max = geoms_info.coup_friction[i_g] * impulse * w
                        corr = -disp_tan
                        if disp_tan_norm >= disp_max:
                            corr = -disp_tan / qd.max(disp_tan_norm, EPS) * disp_max
                        friction_impulse = corr / w
                        dp_a = w_a * (1.0 - t) * friction_impulse
                        dp_b = w_b * t * friction_impulse
                        for k in qd.static(range(3)):
                            qd.atomic_add(self.vertices[NXT, v_a, i_b].vert[k], dp_a[k])
                            qd.atomic_add(self.vertices[NXT, v_b, i_b].vert[k], dp_b[k])
                    force = -(impulse * normal + friction_impulse) / (dt * dt)
                    if qd.static(self._wrench_exact):
                        func_add_external_wrench(
                            i_l, i_b, point, force, qd.Vector.zero(gs.qd_float, 3), links_state, is_exact=True
                        )
                    else:
                        func_add_external_wrench(
                            i_l, i_b, point, force, qd.Vector.zero(gs.qd_float, 3), links_state, is_exact=False
                        )

    @qd.kernel
    def _kernel_integrate(self, dt: float):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            if self.vertex_constraints[i_v, i_b].constrained != 0:
                self.vertices[NXT, i_v, i_b].vert = self.vertex_constraints[i_v, i_b].target_pos
            elif self.vertices_flags[i_v, i_b].fixed == 0:
                self.vertices[NXT, i_v, i_b].vert = (
                    self.vertices[CUR, i_v, i_b].vert + self.vertices[NXT, i_v, i_b].vel * dt
                )
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_s, v_e = self._func_edge_vertices(i_e)
            if not (self._func_is_driven(v_s, i_b) and self._func_is_driven(v_e, i_b)):
                self.edges[NXT, i_e, i_b].theta = self.edges[CUR, i_e, i_b].theta + self.edges[NXT, i_e, i_b].omega * dt

    @qd.kernel
    def _kernel_inextensibility(self):
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_s, v_e = self._func_edge_vertices(i_e)
            i_r = self.vertices_info[v_s].rod_idx
            if self.rods_param[i_r, i_b].use_inextensible != 0:
                w_s = self._func_inv_mass(v_s, i_b)
                w_e = self._func_inv_mass(v_e, i_b)
                w = w_s + w_e
                if w > EPS:
                    edge = self.vertices[NXT, v_e, i_b].vert - self.vertices[NXT, v_s, i_b].vert
                    dist = qm.length(edge)
                    if dist > EPS:
                        n = edge / dist
                        lam = (dist - self.edges_info[i_e].length_rest) / w
                        self.vertices[NXT, v_s, i_b].vert += lam * w_s * n
                        self.vertices[NXT, v_e, i_b].vert -= lam * w_e * n

    @qd.kernel
    def _kernel_self_collision(self, iter_idx: int):
        for i_p, i_b in qd.ndrange(self._n_pairs, self._B):
            a1 = self.rr_pairs[i_p][0]
            a2 = self._func_next_vertex(a1)
            b1 = self.rr_pairs[i_p][1]
            b2 = self._func_next_vertex(b1)
            p_a1 = self.vertices[NXT, a1, i_b].vert
            p_a2 = self.vertices[NXT, a2, i_b].vert
            p_b1 = self.vertices[NXT, b1, i_b].vert
            p_b2 = self.vertices[NXT, b2, i_b].vert
            r_a = 0.5 * (self.vertices_param[a1, i_b].radius + self.vertices_param[a2, i_b].radius)
            r_b = 0.5 * (self.vertices_param[b1, i_b].radius + self.vertices_param[b2, i_b].radius)
            t, u = func_closest_points_segments(p_a1, p_a2, p_b1, p_b2)
            d = (p_a1 + t * (p_a2 - p_a1)) - (p_b1 + u * (p_b2 - p_b1))
            dist = qm.length(d)
            penetration = r_a + r_b - dist
            if iter_idx == 0:
                self.rr_state[i_p, i_b].penetration = 0.0
            if penetration > 0.0:
                n = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
                if dist > EPS:
                    n = d / dist
                w0 = 1.0 - t
                w1 = t
                w2 = 1.0 - u
                w3 = u
                im0 = self._func_inv_mass(a1, i_b)
                im1 = self._func_inv_mass(a2, i_b)
                im2 = self._func_inv_mass(b1, i_b)
                im3 = self._func_inv_mass(b2, i_b)
                denom = w0 * w0 * im0 + w1 * w1 * im1 + w2 * w2 * im2 + w3 * w3 * im3
                if denom > EPS:
                    lam = penetration / denom
                    self.vertices[NXT, a1, i_b].vert += lam * im0 * w0 * n
                    self.vertices[NXT, a2, i_b].vert += lam * im1 * w1 * n
                    self.vertices[NXT, b1, i_b].vert -= lam * im2 * w2 * n
                    self.vertices[NXT, b2, i_b].vert -= lam * im3 * w3 * n
                if iter_idx == 0:
                    self.rr_state[i_p, i_b].normal = n
                    self.rr_state[i_p, i_b].penetration = penetration

    @qd.kernel
    def _kernel_update_edges_and_frames(self):
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            v_s, v_e = self._func_edge_vertices(i_e)
            edge = self.vertices[NXT, v_e, i_b].vert - self.vertices[NXT, v_s, i_b].vert
            self.edges[NXT, i_e, i_b].edge = edge
            self.edges[NXT, i_e, i_b].length = qm.length(edge)
            d3 = edge.normalized()
            d3_prev = self.edges[CUR, i_e, i_b].d3
            d1_ref = func_parallel_transport(d3_prev, d3, self.edges[CUR, i_e, i_b].d1_ref)
            d2_ref = func_parallel_transport(d3_prev, d3, self.edges[CUR, i_e, i_b].d2_ref)
            theta = self.edges[NXT, i_e, i_b].theta
            c = qd.cos(theta)
            s = qd.sin(theta)
            self.edges[NXT, i_e, i_b].d3 = d3
            self.edges[NXT, i_e, i_b].d1_ref = d1_ref
            self.edges[NXT, i_e, i_b].d2_ref = d2_ref
            self.edges[NXT, i_e, i_b].d1 = c * d1_ref + s * d2_ref
            self.edges[NXT, i_e, i_b].d2 = -s * d1_ref + c * d2_ref
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            e_s, e_e = self._func_hinge_edges(i_iv)
            d3_s = self.edges[NXT, e_s, i_b].d3
            d3_e = self.edges[NXT, e_e, i_b].d3
            self.internal_vertices[NXT, i_iv, i_b].kb = func_curvature_binormal(d3_s, d3_e)
            ref_twist = func_signed_angle(
                d3_e,
                func_parallel_transport(d3_s, d3_e, self.edges[NXT, e_s, i_b].d1_ref),
                self.edges[NXT, e_e, i_b].d1_ref,
            )
            self.internal_vertices[NXT, i_iv, i_b].twist = (
                self.edges[NXT, e_e, i_b].theta - self.edges[NXT, e_s, i_b].theta + ref_twist
            )

    @qd.kernel
    def _kernel_velocities_after_projection(self, dt: float):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            if not self._func_is_driven(i_v, i_b):
                vel = (self.vertices[NXT, i_v, i_b].vert - self.vertices[CUR, i_v, i_b].vert) / dt
                v_max = self.vertices_param[i_v, i_b].max_speed
                speed = vel.norm()
                if v_max > 0.0 and speed > v_max:
                    vel = vel * (v_max / speed)
                self.vertices[NXT, i_v, i_b].vel = vel

    @qd.kernel
    def _kernel_self_friction(self, dt: float):
        for i_p, i_b in qd.ndrange(self._n_pairs, self._B):
            penetration = self.rr_state[i_p, i_b].penetration
            if penetration > 0.0:
                a1 = self.rr_pairs[i_p][0]
                a2 = self._func_next_vertex(a1)
                b1 = self.rr_pairs[i_p][1]
                b2 = self._func_next_vertex(b1)
                t, u = func_closest_points_segments(
                    self.vertices[NXT, a1, i_b].vert,
                    self.vertices[NXT, a2, i_b].vert,
                    self.vertices[NXT, b1, i_b].vert,
                    self.vertices[NXT, b2, i_b].vert,
                )
                v_a = (1.0 - t) * self.vertices[NXT, a1, i_b].vel + t * self.vertices[NXT, a2, i_b].vel
                v_b = (1.0 - u) * self.vertices[NXT, b1, i_b].vel + u * self.vertices[NXT, b2, i_b].vel
                n = self.rr_state[i_p, i_b].normal
                v_rel = v_a - v_b
                v_tan = v_rel - qm.dot(v_rel, n) * n
                v_tan_norm = qm.length(v_tan)
                w0 = 1.0 - t
                w1 = t
                w2 = 1.0 - u
                w3 = u
                im0 = self._func_inv_mass(a1, i_b)
                im1 = self._func_inv_mass(a2, i_b)
                im2 = self._func_inv_mass(b1, i_b)
                im3 = self._func_inv_mass(b2, i_b)
                denom = w0 * w0 * im0 + w1 * w1 * im1 + w2 * w2 * im2 + w3 * w3 * im3
                if denom > EPS:
                    v_n = penetration / dt
                    mu_s = 0.25 * (
                        self.vertices_param[a1, i_b].mu_s
                        + self.vertices_param[a2, i_b].mu_s
                        + self.vertices_param[b1, i_b].mu_s
                        + self.vertices_param[b2, i_b].mu_s
                    )
                    mu_k = 0.25 * (
                        self.vertices_param[a1, i_b].mu_k
                        + self.vertices_param[a2, i_b].mu_k
                        + self.vertices_param[b1, i_b].mu_k
                        + self.vertices_param[b2, i_b].mu_k
                    )
                    dv = -v_tan
                    if v_tan_norm >= mu_s * v_n:
                        dv = -v_tan / qd.max(v_tan_norm, EPS) * mu_k * v_n
                    lam = dv / denom
                    self.vertices[NXT, a1, i_b].vel += lam * im0 * w0
                    self.vertices[NXT, a2, i_b].vel += lam * im1 * w1
                    self.vertices[NXT, b1, i_b].vel -= lam * im2 * w2
                    self.vertices[NXT, b2, i_b].vel -= lam * im3 * w3

    @qd.kernel
    def _kernel_hard_constraints(self, dt: float):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            if self.vertex_constraints[i_v, i_b].constrained != 0:
                target = self.vertex_constraints[i_v, i_b].target_pos
                self.vertices[NXT, i_v, i_b].vel = (target - self.vertices[CUR, i_v, i_b].vert) / dt
                self.vertices[NXT, i_v, i_b].vert = target
            elif self.vertices_flags[i_v, i_b].fixed != 0:
                self.vertices[NXT, i_v, i_b].vert = self.vertices[CUR, i_v, i_b].vert
                self.vertices[NXT, i_v, i_b].vel = qd.Vector.zero(gs.qd_float, 3)

    @qd.kernel
    def _kernel_commit(self):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            self._func_copy_vertex(i_v, i_b, CUR, NXT)
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            self._func_copy_edge(i_e, i_b, CUR, NXT)
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            self._func_copy_internal_vertex(i_iv, i_b, CUR, NXT)

    # ------------------------------------------------------------------------------------
    # ---------------------------------- state and control -------------------------------
    # ------------------------------------------------------------------------------------

    def _envs_idx(self, envs_idx) -> torch.Tensor:
        if envs_idx is None:
            return torch.arange(self._B, dtype=gs.tc_int, device=gs.device)
        idx = torch.as_tensor(envs_idx, dtype=gs.tc_int, device=gs.device).reshape(-1)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= self._B):
            gs.raise_exception(f"Environment indices {idx.tolist()} out of range [0, {self._B}).")
        return idx.contiguous()

    def _checkpoint_fields(self):
        """The fields of the state of the rods, by name, with whether they hold a frame of the substep buffer."""
        return {
            "vert": (self.vertices.vert, True),
            "vel": (self.vertices.vel, True),
            "edge": (self.edges.edge, True),
            "length": (self.edges.length, True),
            "d1": (self.edges.d1, True),
            "d2": (self.edges.d2, True),
            "d3": (self.edges.d3, True),
            "d1_ref": (self.edges.d1_ref, True),
            "d2_ref": (self.edges.d2_ref, True),
            "theta": (self.edges.theta, True),
            "omega": (self.edges.omega, True),
            "kb": (self.internal_vertices.kb, True),
            "twist": (self.internal_vertices.twist, True),
            "kappa_rest": (self.internal_vertices.kappa_rest, True),
            "fixed": (self.vertices_flags.fixed, False),
            "constrained": (self.vertex_constraints.constrained, False),
            "link_idx": (self.vertex_constraints.link_idx, False),
            "local_pos": (self.vertex_constraints.local_pos, False),
            "target_pos": (self.vertex_constraints.target_pos, False),
        }

    def get_state(self) -> SolverCheckpoint:
        """Return a copy of the state of every rod in every environment, for 'set_state' to restore.

        It holds the positions and velocities, the frames and twist of the segments, the plastic rest curvature, and
        the fixed and welded vertices. Each array keeps the element index first and the environment index second.
        """
        arrays = {}
        for name, (field, has_frame) in self._checkpoint_fields().items():
            tensor = qd_to_torch(field, copy=True)
            arrays[name] = (tensor[CUR] if has_frame else tensor).clone()
        return SolverCheckpoint(arrays=arrays, configs={}, kinds=frozenset({DataKind.STATE}))

    def set_state(self, state: SolverCheckpoint, envs_idx=None) -> None:
        """Write back a state 'get_state' returned, in the given environments, all of them if None."""
        envs = self._envs_idx(None if envs_idx is None else self.sim.sanitize_envs_idx(envs_idx)).long()
        for name, (field, has_frame) in self._checkpoint_fields().items():
            tensor = qd_to_torch(field, copy=True)
            target = tensor[CUR] if has_frame else tensor
            target[:, envs] = state.arrays[name].to(device=target.device, dtype=target.dtype)[:, envs]
            field.from_torch(tensor)
        self._kernel_sync_next_frame()

    @qd.kernel
    def _kernel_sync_next_frame(self):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            self._func_copy_vertex(i_v, i_b, NXT, CUR)
        for i_e, i_b in qd.ndrange(self._n_edges, self._B):
            self._func_copy_edge(i_e, i_b, NXT, CUR)
        for i_iv, i_b in qd.ndrange(self._n_internal_vertices, self._B):
            self._func_copy_internal_vertex(i_iv, i_b, NXT, CUR)

    def set_rod_vel(self, entity: RodEntity, vel, envs_idx=None) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        envs = self._envs_idx(envs_idx)
        vel = torch.as_tensor(vel, dtype=gs.tc_float, device=gs.device)
        if vel.ndim == 2:
            vel = vel.unsqueeze(0).expand(len(envs), -1, -1)
        if vel.shape != (len(envs), entity.n_vertices, 3):
            gs.raise_exception(
                f"Expected velocities of shape ({len(envs)}, {entity.n_vertices}, 3), got {tuple(vel.shape)}."
            )
        self._kernel_set_rod_vel(entity.v_start, entity.n_vertices, envs, vel.contiguous())

    @qd.kernel
    def _kernel_set_rod_vel(self, v_start: int, n_verts: int, envs_idx: qd.types.ndarray(), vel: qd.types.ndarray()):
        for i_v, i_b_ in qd.ndrange(n_verts, envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            self.vertices[CUR, v_start + i_v, i_b].vel = qd.Vector(
                [vel[i_b_, i_v, 0], vel[i_b_, i_v, 1], vel[i_b_, i_v, 2]], dt=gs.qd_float
            )

    def set_rod_params(self, entity: RodEntity, envs_idx=None, **params) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        envs = self._envs_idx(envs_idx).long()
        for name, value in params.items():
            if value is None:
                continue
            field = getattr(self.rods_param, name)
            tensor = qd_to_torch(field, copy=True)
            tensor[entity.idx, envs] = torch.as_tensor(value, dtype=tensor.dtype, device=tensor.device)
            field.from_torch(tensor)

    def set_rod_friction(self, entity: RodEntity, static_friction=None, kinetic_friction=None, envs_idx=None) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        envs = self._envs_idx(envs_idx).long()
        verts = slice(entity.v_start, entity.v_start + entity.n_vertices)
        for field, value in ((self.vertices_param.mu_s, static_friction), (self.vertices_param.mu_k, kinetic_friction)):
            if value is None:
                continue
            tensor = qd_to_torch(field, copy=True)
            tensor[verts, envs] = torch.as_tensor(value, dtype=tensor.dtype, device=tensor.device)
            field.from_torch(tensor)

    def set_rod_pos(self, entity: RodEntity, pos, envs_idx=None) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        envs = self._envs_idx(envs_idx)
        pos = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
        if pos.ndim == 2:
            pos = pos.unsqueeze(0).expand(len(envs), -1, -1)
        if pos.shape != (len(envs), entity.n_vertices, 3):
            gs.raise_exception(
                f"Expected positions of shape ({len(envs)}, {entity.n_vertices}, 3), got {tuple(pos.shape)}."
            )
        self._kernel_set_rod_pos(entity.idx, envs, pos.contiguous())

    @qd.kernel
    def _kernel_set_rod_pos(self, i_r: int, envs_idx: qd.types.ndarray(), pos: qd.types.ndarray()):
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            v_start = self.rods_info[i_r].first_vert_idx
            for i_v in range(self.rods_info[i_r].n_verts):
                p = qd.Vector([pos[i_b_, i_v, 0], pos[i_b_, i_v, 1], pos[i_b_, i_v, 2]], dt=gs.qd_float)
                self.vertices[CUR, v_start + i_v, i_b].vert = p
                self.vertices[CUR, v_start + i_v, i_b].vel = qd.Vector.zero(gs.qd_float, 3)
            self._func_init_rod_frames(i_r, i_b)

    def set_fixed(self, verts_idx: np.ndarray, fixed: bool) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        idx = torch.as_tensor(verts_idx, dtype=gs.tc_int, device=gs.device).contiguous()
        self._kernel_set_fixed(idx, int(fixed))

    @qd.kernel
    def _kernel_set_fixed(self, verts_idx: qd.types.ndarray(), fixed: int):
        for k, i_b in qd.ndrange(verts_idx.shape[0], self._B):
            self.vertices_flags[verts_idx[k], i_b].fixed = fixed

    def attach(self, verts_idx: np.ndarray, link, envs_idx=None) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        if len(verts_idx) == 0:
            return
        envs = self._envs_idx(envs_idx)
        idx = torch.as_tensor(verts_idx, dtype=gs.tc_int, device=gs.device).contiguous()
        l_pos = link.get_pos(relative=False).reshape(-1, 3).to(dtype=gs.tc_float)
        l_quat = link.get_quat(relative=False).reshape(-1, 4).to(dtype=gs.tc_float)
        R = gu.quat_to_R(l_quat)[envs.long()]
        p = self.get_pos()[envs.long()][:, idx.long()]
        local = torch.einsum("bji,bkj->bki", R, p - l_pos[envs.long()].unsqueeze(1))
        self._kernel_attach(idx, int(link.idx), envs, local.contiguous())

    @qd.kernel
    def _kernel_attach(
        self, verts_idx: qd.types.ndarray(), link_idx: int, envs_idx: qd.types.ndarray(), local_pos: qd.types.ndarray()
    ):
        for k, i_b_ in qd.ndrange(verts_idx.shape[0], envs_idx.shape[0]):
            i_v = verts_idx[k]
            i_b = envs_idx[i_b_]
            local = qd.Vector([local_pos[i_b_, k, 0], local_pos[i_b_, k, 1], local_pos[i_b_, k, 2]], dt=gs.qd_float)
            self.vertex_constraints[i_v, i_b].constrained = 1
            self.vertex_constraints[i_v, i_b].link_idx = link_idx
            self.vertex_constraints[i_v, i_b].local_pos = local
            self.vertex_constraints[i_v, i_b].target_pos = self.vertices[CUR, i_v, i_b].vert

    def detach(self, verts_idx: np.ndarray, envs_idx=None) -> None:
        if not self._is_built:
            gs.raise_exception("The scene must be built first.")
        envs = self._envs_idx(envs_idx)
        idx = torch.as_tensor(verts_idx, dtype=gs.tc_int, device=gs.device).contiguous()
        self._kernel_detach(idx, envs)

    @qd.kernel
    def _kernel_detach(self, verts_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray()):
        for k, i_b_ in qd.ndrange(verts_idx.shape[0], envs_idx.shape[0]):
            i_v = verts_idx[k]
            i_b = envs_idx[i_b_]
            self.vertex_constraints[i_v, i_b].constrained = 0
            self.vertex_constraints[i_v, i_b].link_idx = -1

    def get_pos(self) -> torch.Tensor:
        """Positions of all the rod vertices [m], shape (B, n_vertices, 3)."""
        out = torch.empty((self._B, self._n_vertices, 3), dtype=gs.tc_float, device=gs.device)
        self._kernel_get_state(out, 0)
        return out

    def get_vel(self) -> torch.Tensor:
        """Velocities of all the rod vertices [m/s], shape (B, n_vertices, 3)."""
        out = torch.empty((self._B, self._n_vertices, 3), dtype=gs.tc_float, device=gs.device)
        self._kernel_get_state(out, 1)
        return out

    @qd.kernel
    def _kernel_get_state(self, out: qd.types.ndarray(), is_vel: int):
        for i_v, i_b in qd.ndrange(self._n_vertices, self._B):
            v = self.vertices[CUR, i_v, i_b].vert
            if is_vel != 0:
                v = self.vertices[CUR, i_v, i_b].vel
            for k in qd.static(range(3)):
                out[i_b, i_v, k] = v[k]
