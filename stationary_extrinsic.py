"""Sequential fixed-board calibration. All spatial quantities are in metres."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from config import BOARD, CAMERAS, FPS, SIZE, SQUARE_M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "calibration_results" / "stationary_extrinsic"
DATA = ROOT / "calibration_data" / "stationary_extrinsic"
NAMES = ("front", "right", "left")
PAIRS = (("front", "left"), ("front", "right"), ("left", "right"))
W, H = BOARD
GRID = np.indices((H, W))[::-1].reshape(2, -1).T.copy()
OBJ = np.c_[GRID, np.zeros(W * H)] * SQUARE_M
WINDOW = "MotionBridge | Q / Esc to cancel"
Array = np.ndarray


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def intrinsic(name: str) -> tuple[Array, Array]:
    with np.load(OUT.parent / f"{name}_intrinsic.npz") as f:
        if tuple(f["size"]) != SIZE or tuple(f["board"]) != BOARD:
            raise ValueError(f"{name}: intrinsic resolution or board differs from config")
        if not np.isclose(f["square_m"], SQUARE_M):
            print("WARNING: intrinsic square size differs. Verify measured scale.")
        return f["K"], f["D"]


def rms(x: Array) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def norm(x: Array) -> Array:
    return np.linalg.norm(x, axis=-1)


def angle(R: Array) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


def project(X: Array, r: Array, t: Array, K: Array, D: Array) -> Array:
    return cv.projectPoints(X, r, t, K, D)[0].reshape(-1, 2)


def relative(a: dict, b: dict) -> tuple[Array, Array]:
    R = b["R"] @ a["R"].T
    return R, b["t"] - R @ a["t"]


def quality(e: float) -> str:
    if e < .3:
        return "Excellent"
    if e <= .5:
        return "Good"
    return "Warning" if e <= 1 else "Failed"


def solve(frames: Array, K: Array, D: Array) -> dict:
    p = np.median(frames, axis=0)
    _, rotations, translations, *_ = cv.solvePnPGeneric(
        OBJ, p, K, D, flags=cv.SOLVEPNP_IPPE)
    candidates = []
    for r, t in zip(rotations, translations):
        r, t = cv.solvePnPRefineLM(OBJ, p, K, D, r.copy(), t.copy())
        R = cv.Rodrigues(r)[0]
        C = -R.T @ t
        # Printed side faces the cameras. +Z points into the board.
        if not (C[2, 0] < 0 and np.all((R @ OBJ.T + t)[2] > 0)):
            continue
        q = project(OBJ, r, t, K, D)
        errors = norm(q-p)
        stability = []
        for obs in frames:
            u, v = cv.solvePnPRefineLM(OBJ, obs, K, D, r.copy(), t.copy())
            A = cv.Rodrigues(u)[0]
            stability.append([angle(A @ R.T), np.linalg.norm(-A.T @ v - C)])
        deg, metres = np.array(stability).T
        if not np.isfinite(errors).all() or not (deg.max() <= 3 and metres.max() <= .05):
            continue
        T = np.vstack((np.c_[R, t], [0, 0, 0, 1]))
        candidates.append(dict(K=K, D=D, rvec=r, tvec=t, R=R, t=t, C=C,
            world_to_camera=T, camera_to_world=np.linalg.inv(T), P=K @ T[:3],
            corners=p, errors_px=errors, frame_rms_px=np.array([rms(norm(q-f)) for f in frames]),
            rotation_delta_deg=deg, centre_delta_m=metres, rms=rms(errors),
            mean_px=float(errors.mean()), median_px=float(np.median(errors)),
            max_px=float(errors.max()), stability_deg=rms(deg), stability_m=rms(metres),
            square_m=SQUARE_M, size=SIZE, board=BOARD))
    if not candidates:
        raise ValueError("No stable front-facing pose. Check order, rigidity and board tilt.")
    candidates.sort(key=lambda c: c["rms"])
    best = candidates[0]
    for other in candidates[1:]:
        R, t = relative(best, other)
        if other["rms"] - best["rms"] < .1 and (angle(R) > .5 or np.linalg.norm(t) > .005):
            raise ValueError("Ambiguous planar pose. Tilt board and restart entire calibration.")
    return best


def detect(gray: Array) -> Array | None:
    ok, p = cv.findChessboardCornersSB(gray, BOARD, cv.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok, p = cv.findChessboardCorners(gray, BOARD)
        if ok:
            cv.cornerSubPix(gray, p, (4, 4), (-1, -1), (3, 30, .001))
    if not ok or len(p) != len(OBJ):
        return None
    return p.reshape(-1, 2).astype(float)


def marker(im: Array, p: Array) -> tuple[Array, bool]:
    # Search just beyond the two possible outer corners in board coordinates.
    M = cv.findHomography(GRID.astype(float), p)[0]
    targets = np.array([[[-1.4, -1.4], [W+.4, H+.4]]])
    ends = cv.perspectiveTransform(targets, M)[0]
    mask = cv.inRange(cv.cvtColor(im, cv.COLOR_BGR2HSV), (40, 90, 60), (85, 255, 255))
    _, _, stats, centres = cv.connectedComponentsWithStats(mask)
    hits = []
    for s, c in zip(stats[1:], centres[1:]):
        d = norm(ends-c)
        if s[4] >= 10 and d.min() < .85*np.linalg.norm(p[1]-p[0]):
            hits.append(int(d.argmin()))
            cv.circle(im, tuple(c.astype(int)), 10, (0, 255, 0), 2)
    return (p[::-1] if hits == [1] else p), len(hits) == 1


def draw(im: Array, p: Array) -> None:
    cv.drawChessboardCorners(im, BOARD, p.astype("f").reshape(-1, 1, 2), True)
    origin = tuple(p[0].astype(int))
    cv.circle(im, origin, 7, (0, 255, 255), 2)
    for i, label, color in [(3, "+X", (0, 0, 255)), (3*W, "+Y", (255, 180, 0))]:
        end = tuple(p[i].astype(int))
        cv.arrowedLine(im, origin, end, color, 3)
        cv.putText(im, label, end, 0, .65, color, 2)


def capture(name: str, folder: Path | None, args: argparse.Namespace) -> tuple[Array, dict]:
    idx = CAMERAS[name]
    intrinsic(name)
    print(f"{args.command} {name} #{idx}: warming up. Check yellow origin by green dot.")
    cap = cv.VideoCapture(idx, cv.CAP_DSHOW)
    frames, rejected = [], Counter()
    anchor = previous = None
    last = stable = 0
    confirmed = False
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {name} #{idx}. Close other camera apps.")
        for prop, value in zip((cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT,
                                cv.CAP_PROP_FPS), (*SIZE, FPS)):
            cap.set(prop, value)
        for i in range(15):
            ok, raw = cap.read()
        while True:
            ok, raw = cap.read()
            if not ok or raw.shape[1::-1] != SIZE:
                raise ValueError(f"{name}: read failed or resolution differs from {SIZE}")
            im = raw.copy()
            gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
            p = detect(gray)
            reason = "Board incomplete or missing"
            if p is not None:
                p, found = marker(im, p)
                if anchor is not None and rms(norm(p[::-1]-anchor)) < rms(norm(p-anchor)):
                    p = p[::-1]
                draw(im, p)
                x, y, w, h = cv.boundingRect(p.astype("f"))
                blur = cv.Laplacian(gray[y:y+h, x:x+w], cv.CV_64F).var()
                reason = ""
                if blur < args.blur:
                    reason = "Blurry"
                elif anchor is not None and (rms(norm(p-anchor)) > .8 or norm(p-anchor).max() > 2):
                    reason = "Motion! Restore board or restart"
                elif previous is None or rms(norm(p-previous)) > .45:
                    reason = "Settling"
                status = f"{len(p)} corners | sharpness {blur:.0f} | green dot " + ("found" if found else "check manually")
            else:
                status = "Searching"
            previous = p
            stable = 0 if reason else stable+1
            if reason:
                rejected[reason] += 1
            ready = stable >= 3
            action = "Locked - collecting" if confirmed else "R reverse | C confirm yellow origin near dot"
            if folder is None:
                action = "N next camera"
            lines = [f"{args.command} {name} #{idx}   {len(frames)}/{args.frames}   Q quit",
                     status, reason or ("Stable" if ready else "Settling"), action]
            for j, line in enumerate(lines):
                for color, thick in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
                    cv.putText(im, line, (8, (22, 44, 438, 465)[j]), 0, .55, color, thick)
            if getattr(args, "display", None):
                key = args.display(name, im)
            else:
                cv.imshow(WINDOW, im)
                key = cv.waitKey(10) & 255
            if key in (27, ord("q")):
                raise KeyboardInterrupt
            if folder is None:
                if key == ord("n"):
                    return np.array([]), rejected
                continue
            if not confirmed and p is not None:
                if key == ord("r"):
                    anchor = p[::-1].copy()
                if key == ord("c") and ready:
                    anchor = p.copy()
                    confirmed = True
                    folder.mkdir(parents=True)
            if confirmed and ready and time.monotonic()-last >= args.interval:
                if not cv.imwrite(str(folder / f"{len(frames):03}.png"), raw):
                    raise OSError("Image write failed")
                frames.append(p.copy())
                last = time.monotonic()
                if len(frames) == args.frames:
                    np.savez(folder / "observations.npz", frames=frames, rejected=json.dumps(rejected))
                    print(name, "rejected", dict(rejected))
                    return np.array(frames), rejected
    finally:
        cap.release()
        if not getattr(args, "display", None):
            cv.destroyAllWindows()


def table(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plots(folder: Path, poses: dict, lengths: dict, measured: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir()
    ax = plt.figure().add_subplot(projection="3d")
    ax.scatter(*OBJ.T, s=3)
    for n, a in poses.items():
        ax.scatter(*a["C"].flatten())
        ax.text(*a["C"].flatten(), n)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    plt.savefig(folder / "camera_positions.png")
    plt.close()
    for n, a in poses.items():
        plt.plot(a["errors_px"], label=n)
    plt.xlabel("Corner index")
    plt.ylabel("Error (px)")
    plt.legend()
    plt.savefig(folder / "reprojection_errors.png")
    plt.close()
    plt.bar(list(lengths), list(lengths.values()), label="Computed")
    if measured:
        plt.scatter(list(measured), list(measured.values()), color="red", label="Measured")
    plt.ylabel("Baseline (m)")
    plt.legend()
    plt.savefig(folder / "baseline_comparison.png")
    plt.close()


def load_poses(run: Path) -> dict:
    poses = {}
    for n in NAMES:
        with np.load(run / f"{n}_extrinsic.npz") as f:
            a = dict(f)
        K, D = intrinsic(n)
        if (not np.array_equal(K, a["K"]) or not np.array_equal(D, a["D"])
                or a["square_m"] != SQUARE_M or a["index"] != CAMERAS[n]):
            raise ValueError("Configuration or intrinsics changed. Start a fresh run.")
        poses[n] = a
    return poses


def verify(run: Path, measured: dict) -> None:
    poses = load_poses(run)
    dest = run if not (run / "relative_transforms.npz").exists() else run / ("verify_"+stamp())
    dest.mkdir(exist_ok=True)
    lengths, transforms, projections = {}, {}, {}
    rows = []
    for n, a in poses.items():
        R, t = relative(poses["front"], a)
        P = a["K"] @ np.c_[R, t]
        projections[n] = P
        np.savez(dest / f"{n}_projection.npz", K=a["K"], D=a["D"], P=P, R=R, t=t)
        row = {k: a[k].item() for k in ("rms", "mean_px", "median_px", "max_px",
                                        "stability_deg", "stability_m", "rejected")}
        rows.append(dict(camera=n, quality=quality(row["rms"]), **row))
    for i, j in PAIRS:
        a, b = poses[i], poses[j]
        key = i+"_"+j
        R, t = relative(a, b)
        if not np.allclose(R @ (a["R"] @ OBJ.T+a["t"])+t, b["R"] @ OBJ.T+b["t"]):
            raise ValueError("Transformation direction mismatch")
        transforms[key+"_R"], transforms[key+"_t"] = R, t
        lengths[key] = float(np.linalg.norm(a["C"]-b["C"]))
        print(f"{key} {lengths[key]:.5f} m ({100*lengths[key]:.2f} cm)")
    loop = np.eye(4)
    for i, j in (("front", "left"), ("left", "right"), ("right", "front")):
        R, t = relative(poses[i], poses[j])
        loop = np.vstack((np.c_[R, t], [0, 0, 0, 1])) @ loop
    summary = dict(cameras=rows, baseline_m=lengths, measured_m=measured,
                   difference_mm={k: 1000*(lengths[k]-v) for k, v in measured.items()},
                   loop_deg=angle(loop[:3, :3]), loop_m=float(norm(loop[:3, 3])),
                   note="Shared absolute poses close algebraically. This checks implementation only. Validate at new depths.")
    np.savez(dest / "relative_transforms.npz", **transforms)
    np.savez(dest / "projection_matrices.npz", **projections)
    table(dest / "calibration_report.csv", rows)
    plots(dest / "plots", poses, lengths, measured)
    report = json.dumps(summary, indent=2)
    (dest / "calibration_summary.json").write_text(report)
    print(dest, report)


def triangulate(poses: dict, obs: dict, names: tuple, weights: dict | None = None) -> Array:
    rows = []
    for n in names:
        a = poses[n]
        P = a["P"]
        uv = cv.undistortPoints(obs[n].reshape(-1, 1, 2), a["K"], a["D"], P=a["K"])
        weight = 1. if weights is None else weights[n]
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("DLT requires positive finite weights")
        rows.extend(np.sqrt(weight)*(uv.reshape(-1, 2).T[:, :, None]*P[2] - P[:2, None, :]))
    _, s, V = np.linalg.svd(np.stack(rows, axis=1), full_matrices=False)
    h = V[:, -1]
    if np.any(abs(h[:, 3]) < 1e-10) or np.any(s[:, -2] < 1e-9):
        raise ValueError("Degenerate triangulation")
    X = np.ascontiguousarray(h[:, :3]/h[:, 3:])
    if any(np.any((a["R"] @ X.T+a["t"])[2] <= 0) for a in poses.values()):
        raise ValueError("Points behind camera. Check orientation and camera mapping.")
    return X


def evaluate(poses: dict, obs: dict, position: int) -> tuple[list, Array]:
    clouds = {"_".join(group): triangulate(poses, obs, group) for group in (*PAIRS, NAMES)}
    rows = []
    def record(label: str, metric: str, err: Array, px: float = None) -> None:
        mm = 1000*np.abs(err)
        rows.append(dict(position=position, views=label, metric=metric, mean_mm=mm.mean(),
                         median_mm=np.median(mm), max_mm=mm.max(), rms_mm=rms(mm),
                         all_view_rms_px=px))
    i, j = np.triu_indices(len(OBJ), 1)
    known = norm(OBJ[i]-OBJ[j])
    for label, X in clouds.items():
        px = rms(np.stack([norm(project(X, a["rvec"], a["t"], a["K"], a["D"])-obs[n])
                           for n, a in poses.items()]))
        lengths = norm(X[i]-X[j])
        mask = np.isclose(known, SQUARE_M)
        record(label, "square", lengths[mask]-SQUARE_M, px)
        record(label, "all_distances", lengths-known, px)
        print(label, f"square mean {1000*lengths[mask].mean():.2f} mm, RMS error {rows[-2]['rms_mm']:.2f} mm, all views {px:.3f} px")
    for a, b in combinations(clouds, 2):
        record(a+" vs "+b, "point_difference", norm(clouds[a]-clouds[b]))
    return rows, clouds["_".join(NAMES)]


def validate(run: Path, args: argparse.Namespace) -> None:
    poses = load_poses(run)
    folder = DATA / run.name / ("validate_"+stamp())
    rows, depths = [], [0.]
    for i in range(1, args.positions+1):
        if args.repeat_last and i < args.positions:
            source = DATA / run.name / args.repeat_last / str(i) / "reconstruction.npz"
            with np.load(source) as saved:
                obs = {n:saved[n] for n in NAMES}
            print("Reusing", source)
        else:
            print(f"Position {i}: move board to another depth, then hold fixed through left camera.")
            obs = {}
            for n in NAMES:
                frames, _ = capture(n, folder / str(i) / n, args)
                obs[n] = np.median(frames, axis=0)
        (folder / str(i)).mkdir(parents=True, exist_ok=True)
        result, X = evaluate(poses, obs, i)
        depth = X[:, 2].mean()
        if min(abs(depth-d) for d in depths) < .02:
            raise ValueError("Use distinct board-centre depths at least 20 mm apart along world Z.")
        depths.append(depth)
        rows.extend(result)
        np.savez(folder / str(i) / "reconstruction.npz", X=X, **obs)
    path = run / "validation_report.csv"
    if path.exists():
        path = run / (folder.name+".csv")
    table(path, rows)
    print(path.read_text())


def calibrate_one(run, n, args):
    path = run / f"{n}_extrinsic.npz"
    if path.exists() or any(not (run / f"{k}_extrinsic.npz").exists() for k in NAMES[:NAMES.index(n)]):
        raise ValueError("Use front, right, left in order. Start front again for a new run.")
    frames, reasons = capture(n, DATA / run.name / (n+"_"+stamp()), args)
    pose = solve(frames, *intrinsic(n))
    print(n, quality(pose["rms"]), f"RMS {pose['rms']:.4f} px")
    if pose["rms"] > 1:
        raise ValueError("Above 1 px. Check optics and board flatness.")
    with path.open("xb") as f:
        np.savez(f, **pose, rejected=json.dumps(reasons), index=CAMERAS[n])
    print("Saved", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preview", "calibrate", "calibrate-all", "verify", "validate", "report"])
    parser.add_argument("--camera", choices=NAMES)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--interval", type=float, default=.2)
    parser.add_argument("--blur", type=float, default=40)
    parser.add_argument("--positions", type=int, default=2)
    parser.add_argument("--baselines", nargs=3, type=float, metavar=("FL", "FR", "LR"))
    parser.add_argument("--run", help="Existing timestamp directory name")
    parser.add_argument("--repeat-last", help="Reuse earlier positions from this validation folder and recapture the final one")
    args = parser.parse_args()
    if args.repeat_last and (args.command != "validate" or not args.repeat_last.startswith("validate_")
                             or Path(args.repeat_last).name != args.repeat_last):
        parser.error("Use --repeat-last with validate and a validation folder name")
    if (args.frames < 3 or args.positions < 2 or args.interval < 0 or SQUARE_M <= 0
            or not np.isfinite([args.interval, args.blur, SQUARE_M]).all()):
        parser.error("Need >=3 frames, >=2 positions, finite nonnegative interval and positive scale")
    if args.baselines and not all(np.isfinite(v) and v > 0 for v in args.baselines):
        parser.error("Baselines must be positive metres")
    measured = dict(zip(["front_left", "front_right", "left_right"], args.baselines or []))
    cmd = args.command
    print(f"WARNING: accurately measure physical squares. Config uses {SQUARE_M} m.")
    if cmd == "preview":
        for n in NAMES:
            capture(n, None, args)
        return
    if cmd == "calibrate" and not args.camera:
        parser.error("Specify --camera")
    if cmd == "calibrate-all" or (cmd == "calibrate" and args.camera == "front"):
        if args.run:
            parser.error("Front starts a new run. Omit --run.")
        run = OUT / stamp()
        run.mkdir(parents=True)
    else:
        runs = sorted(p for p in OUT.glob("20*") if p.is_dir() and (not args.run or p.name == args.run))
        if not runs:
            parser.error("No run found. Start with calibrate-all or calibrate --camera front.")
        run = runs[-1]
    print("Run", run)
    if cmd == "report":
        reports = sorted(run.rglob("calibration_summary.json"))
        if not reports:
            raise ValueError("No summary. Complete calibration and run verify.")
        print(reports[-1].read_text())
        for path in run.glob("valid*.csv"):
            print(path.read_text())
    elif cmd == "validate":
        validate(run, args)
    elif cmd == "verify":
        verify(run, measured)
    else:
        for n in NAMES if cmd == "calibrate-all" else [args.camera]:
            calibrate_one(run, n, args)
        if cmd == "calibrate-all":
            verify(run, measured)
        else:
            print("Keep everything fixed. Continue in front/right/left order, then verify.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Cancelled. Cameras released.")
    except (OSError, ValueError, cv.error, KeyError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"Failed: {exc}")
