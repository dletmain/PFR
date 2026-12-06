"""Input pipeline of the CTR-GCN encoders trained by the authors.

Every sequence (persons x frames x 25 joints x 3) is

1. resampled uniformly in time to ``max_frames`` frames (64);
2. translated so that joint 2 (middle of the spine) of the first person in the first frame is the origin;
3. rotated once for the whole sequence so that, in the first frame with a non-degenerate spine, the spine
   (joint 1 to joint 21) points along +z and the shoulder line (joint 9 to joint 5, projected on the xy plane)
   along +x;
4. during training only, randomly rotated (uniform +-17 degrees about each axis) and scaled (0.9 to 1.1);
5. cut or padded to two persons (a missing second person is all zeros) and returned as a (C, T, V, M) tensor.

All arithmetic is in float32 except the rotation matrices, which are computed in float64 and cast to float32.
"""
import numpy as np
import torch


def _rot_between(a, b):
    """Rotation matrix sending the direction of a to the direction of b (Rodrigues)."""
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-8:                      # parallel or anti-parallel
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (np.linalg.norm(v) ** 2))


def rotation_normalize(sk, spine=(0, 20), shoulders=(8, 4)):
    """sk: (T, 25, 3) or (M, T, 25, 3); one rotation, computed on the first person, applied to the whole sequence."""
    single = sk.ndim == 3
    if single:
        sk = sk[None]
    ref = sk[0]
    t0 = 0
    for t in range(ref.shape[0]):                     # first frame with a spine of non-zero length
        if np.linalg.norm(ref[t, spine[1]] - ref[t, spine[0]]) > 1e-4:
            t0 = t
            break
    R1 = _rot_between(ref[t0, spine[1]] - ref[t0, spine[0]], np.array([0., 0., 1.]))
    sh = R1 @ (ref[t0, shoulders[1]] - ref[t0, shoulders[0]])
    sh[2] = 0.0                                       # projection on the xy plane
    if np.linalg.norm(sh) > 1e-6:
        R2 = _rot_between(sh, np.array([1., 0., 0.]))
    else:
        R2 = np.eye(3)
    R = (R2 @ R1).astype(sk.dtype)
    out = np.einsum("ij,mtvj->mtvi", R, sk)
    return out[0] if single else out


def random_rotate_scale(kp, max_deg=17.0, scale_range=(0.9, 1.1), rng=None):
    """Training augmentation on (M, T, V, C): random rotation about the three axes and isotropic scaling."""
    rng = rng or np.random.default_rng()
    ang = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    cx, cy, cz = np.cos(ang)
    sx, sy, sz = np.sin(ang)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = (Rz @ Ry @ Rx) * rng.uniform(*scale_range)
    return np.einsum("ij,mtvj->mtvi", R, kp).astype(kp.dtype)


def resample_index(n_frames, max_frames=64):
    """Frame indices of the uniform temporal resampling."""
    return np.linspace(0, n_frames - 1, max_frames).round().astype(int)


def preprocess_skeleton(kp, max_frames=64, num_joints=25, augment=False):
    """(M, T, V, 3) persons x frames x joints x coordinates -> float32 tensor (3, max_frames, 25, 2)."""
    if kp.ndim == 3:
        kp = kp[None]
    kp = np.asarray(kp, dtype=np.float32)
    M, T, V, C = kp.shape
    kp = kp[:, resample_index(T, max_frames)]
    center = kp[0, 0, 1:2, :]
    kp = kp - center[None, None]
    kp = rotation_normalize(kp)
    if augment:
        kp = random_rotate_scale(kp)
    out = np.zeros((2, max_frames, num_joints, 3), dtype=np.float32)
    out[: min(M, 2)] = kp[:2, :, :num_joints, :3]
    return torch.from_numpy(out).permute(3, 1, 2, 0).contiguous()
