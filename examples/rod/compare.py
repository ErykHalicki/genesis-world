import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

q_ref, q_port = np.load(os.path.join(HERE, "log_quick_ref.npy")), np.load(os.path.join(HERE, "log_quick_port.npy"))
print("quick shapes", q_ref.shape, q_port.shape, "finite", np.isfinite(q_ref).all(), np.isfinite(q_port).all())
dev = np.linalg.norm(q_ref - q_port, axis=-1)
for t in (0, 1, 10, 50, 100, 250, 500, 1000, 1500, len(dev) - 1):
    if t < len(dev):
        print(f"quick step {t:5d}: max vertex deviation {dev[t].max() * 1000:8.3f} mm, mean {dev[t].mean() * 1000:8.3f} mm")
for name, sl in (("v1", slice(0, 100)), ("v2", slice(100, 180))):
    print(f"{name} final z min ref {q_ref[-1, sl, 2].min():.4f} port {q_port[-1, sl, 2].min():.4f} | mid vertex ref {q_ref[-1, sl][len(q_ref[-1, sl]) // 2]} port {q_port[-1, sl][len(q_port[-1, sl]) // 2]}")

g_ref, g_port = np.load(os.path.join(HERE, "log_grasp_ref.npy")), np.load(os.path.join(HERE, "log_grasp_port.npy"))
print("grasp shapes", g_ref.shape, g_port.shape, "finite", np.isfinite(g_ref).all(), np.isfinite(g_port).all())
stages = {"grasp end": 499, "lift end": 899, "move x end": 1299, "move y end": 1699}
for name, g in (("ref", g_ref), ("port", g_port)):
    for st, t in stages.items():
        p = g[t]
        print(f"{name:4s} {st:11s}: max z {p[:, 2].max():.3f}  com {p.mean(0).round(3)}  highest vertex {p[:, 2].argmax()}  lowest z {p[:, 2].min():.3f}")
