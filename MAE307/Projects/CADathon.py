#!/usr/bin/env python3

import numpy as np
import open3d as o3d

REFERENCE_MESH_PATH = "  PATH HERE  "
DESIGN_MESH_PATH    = "  PATH HERE  "

# Basic configs
RELATIVE_TOLERANCE = 0.005
NUM_POINTS = 100000
ICP_THRESHOLD = 10.0
ICP_MAX_ITER  = 100
RUN_ICP = True


def load_mesh(path: str) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(path)
    if not mesh.has_vertices():
        raise ValueError(f"Mesh at {path} has no vertices.")
    mesh.compute_vertex_normals()
    return mesh


def sample_points(mesh: o3d.geometry.TriangleMesh,
                  n_points: int) -> o3d.geometry.PointCloud:
    return mesh.sample_points_uniformly(number_of_points=n_points)


def run_icp(source_pc: o3d.geometry.PointCloud,
            target_pc: o3d.geometry.PointCloud,
            threshold: float = 1.0,
            max_iterations: int = 100):

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=max_iterations
    )

    reg_p2point = o3d.pipelines.registration.registration_icp(
        source_pc,
        target_pc,
        threshold,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria
    )

    reg_p2plane = o3d.pipelines.registration.registration_icp(
        source_pc,
        target_pc,
        threshold,
        reg_p2point.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria
    )

    return reg_p2plane.transformation, reg_p2plane.fitness, reg_p2plane.inlier_rmse


def compute_stats(distances: np.ndarray) -> dict:
    distances = np.asarray(distances)
    return {
        "mean": float(distances.mean()),
        "median": float(np.median(distances)),
        "rms": float(np.sqrt((distances ** 2).mean())),
        "p95": float(np.percentile(distances, 95)),
        "max": float(distances.max()),
    }


def get_bounding_box_diagonal(mesh: o3d.geometry.TriangleMesh) -> float:
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    return float(np.linalg.norm(extent))


def compute_accuracy_score(stats: dict, tolerance: float,
                           volume_diff_pct: float,
                           surface_area_diff_pct: float) -> dict:

    # RMS <= 0.5x tolerance: 100 points (excellent)
    # RMS <= 1.0x tolerance: 90-100 points (very good)
    # RMS <= 2.0x tolerance: 70-90 points (good)
    # RMS <= 3.0x tolerance: 50-70 points (acceptable)
    # RMS > 3.0x tolerance: 0-50 points (poor)

    rms_ratio = stats['rms'] / tolerance

    # RMS/geometric score
    if rms_ratio <= 0.5:
        geometric_score = 100
    elif rms_ratio <= 1.0:
        geometric_score = 100 - 10 * (rms_ratio - 0.5) / 0.5
    elif rms_ratio <= 2.0:
        geometric_score = 90 - 20 * (rms_ratio - 1.0)
    elif rms_ratio <= 3.0:
        geometric_score = 70 - 20 * (rms_ratio - 2.0)
    else:
        geometric_score = max(0, 50 - 50 * (rms_ratio - 3.0) / 3.0)

    # Volume score
    if volume_diff_pct <= 2.0:
        volume_score = 100
    elif volume_diff_pct <= 10.0:
        volume_score = 100 - 100 * (volume_diff_pct - 2.0) / 8.0
    else:
        volume_score = 0

    # Surface area score
    if surface_area_diff_pct <= 2.0:
        surface_score = 100
    elif surface_area_diff_pct <= 10.0:
        surface_score = 100 - 100 * (surface_area_diff_pct - 2.0) / 8.0
    else:
        surface_score = 0

    # Weighted overall score
    overall_score = (0.6 * geometric_score +
                    0.2 * volume_score +
                    0.2 * surface_score)

    # Grading
    if overall_score >= 95:
        grade = "A+ (Excellent)"
        verdict = "Exceptional match - virtually identical geometry"
    elif overall_score >= 90:
        grade = "A (Excellent)"
        verdict = "Excellent match - minor differences only"
    elif overall_score >= 85:
        grade = "B+ (Very Good)"
        verdict = "Very good match - small acceptable deviations"
    elif overall_score >= 80:
        grade = "B (Good)"
        verdict = "Good match - some noticeable differences"
    elif overall_score >= 70:
        grade = "C+ (Acceptable)"
        verdict = "Acceptable - moderate differences present"
    elif overall_score >= 60:
        grade = "C (Acceptable)"
        verdict = "Acceptable - significant differences in some areas"
    elif overall_score >= 50:
        grade = "D (Poor)"
        verdict = "Poor match - major differences throughout"
    else:
        grade = "F (Very Poor)"
        verdict = "Very poor match - substantial geometry mismatch"

    return {
        'geometric_score': geometric_score,
        'volume_score': volume_score,
        'surface_score': surface_score,
        'overall_score': overall_score,
        'grade': grade,
        'verdict': verdict
    }


def main():
    print(f"Loading reference mesh: {REFERENCE_MESH_PATH}")
    ref_mesh = load_mesh(REFERENCE_MESH_PATH)
    print(f"Loading design mesh   : {DESIGN_MESH_PATH}")
    design_mesh = load_mesh(DESIGN_MESH_PATH)
    
    bbox_diagonal = get_bounding_box_diagonal(ref_mesh)
    tolerance = RELATIVE_TOLERANCE * bbox_diagonal
    print(f"\nReference bounding box diagonal: {bbox_diagonal:.4f}")
    print(f"Scale-relative tolerance ({RELATIVE_TOLERANCE*100:.2f}%): {tolerance:.4f}")

    volume_diff_pct = None
    surface_area_diff_pct = None

    print("\n=== High-level comparisons ===")
    try:
        ref_volume = ref_mesh.get_volume()
        design_volume = design_mesh.get_volume()
        volume_diff_pct = abs(ref_volume - design_volume) / ref_volume * 100
        print(f"Reference volume : {ref_volume:.4f}")
        print(f"Design volume : {design_volume:.4f}")
        print(f"Volume difference : {volume_diff_pct:.2f}%")
    except RuntimeError:
        print("Volume : Cannot compute (mesh not watertight)")
        volume_diff_pct = 0.0

    try:
        ref_surface_area = ref_mesh.get_surface_area()
        design_surface_area = design_mesh.get_surface_area()
        surface_area_diff_pct = abs(ref_surface_area - design_surface_area) / ref_surface_area * 100
        print(f"Reference surf. area : {ref_surface_area:.4f}")
        print(f"Design surf. area : {design_surface_area:.4f}")
        print(f"Surf. area difference : {surface_area_diff_pct:.2f}%")
    except RuntimeError:
        print("Surface area : Cannot compute (mesh not watertight)")
        surface_area_diff_pct = 0.0

    print(f"\nSampling {NUM_POINTS} points on each mesh...")
    ref_pc = sample_points(ref_mesh, NUM_POINTS)
    design_pc = sample_points(design_mesh, NUM_POINTS)

    if RUN_ICP:
        print("\nRunning ICP alignment (design → reference)...")
        T, fitness, icp_rmse = run_icp(design_pc, ref_pc, ICP_THRESHOLD, ICP_MAX_ITER)
        print(f"ICP fitness: {fitness:.4f}, inlier RMSE: {icp_rmse:.4f}")

        translation = T[:3, 3]
        print(f"Translation applied: [{translation[0]:.3f}, {translation[1]:.3f}, {translation[2]:.3f}]")

        design_mesh.transform(T)
        design_pc.transform(T)
    else:
        print("\nSkipping ICP alignment (using original poses).")

    print("\nComputing geometric deviation (design → reference)...")
    distances = np.asarray(design_pc.compute_point_cloud_distance(ref_pc))
    stats = compute_stats(distances)

    print("\n=== Geometric deviation (absolute units) ===")
    print(f"Samples used       : {len(distances)} points")
    print(f"Mean distance      : {stats['mean']:.4f}")
    print(f"Median distance    : {stats['median']:.4f}")
    print(f"RMS distance       : {stats['rms']:.4f}")
    print(f"95th percentile    : {stats['p95']:.4f}")
    print(f"Max distance       : {stats['max']:.4f}")

    print("\n=== Geometric deviation (normalized to model size) ===")
    print(f"Mean distance      : {stats['mean']/bbox_diagonal*100:.3f}%")
    print(f"Median distance    : {stats['median']/bbox_diagonal*100:.3f}%")
    print(f"RMS distance       : {stats['rms']/bbox_diagonal*100:.3f}%")
    print(f"95th percentile    : {stats['p95']/bbox_diagonal*100:.3f}%")
    print(f"Max distance       : {stats['max']/bbox_diagonal*100:.3f}%")

    within = (distances <= tolerance).sum()
    frac = within / len(distances)
    print(f"\nWithin tolerance   : {within} / {len(distances)} ({frac * 100:.2f}%)")

    # Compute multi-metric accuracy score
    score_data = compute_accuracy_score(stats, tolerance,
                                        volume_diff_pct,
                                        surface_area_diff_pct)

    print("\n" + "="*60)
    print("=== ACCURACY ASSESSMENT ===")
    print("="*60)
    print(f"Geometric accuracy : {score_data['geometric_score']:.1f}/100")
    print(f"Volume accuracy    : {score_data['volume_score']:.1f}/100")
    print(f"Surface accuracy   : {score_data['surface_score']:.1f}/100")
    print(f"\nOVERALL SCORE      : {score_data['overall_score']:.1f}/100")
    print(f"GRADE              : {score_data['grade']}")
    print(f"\n{score_data['verdict']}")
    print("="*60)

    # Visualization
    ref_mesh.paint_uniform_color([0.96, 0.96, 0.96])
    design_mesh.paint_uniform_color([0.5, 0.0, 0.0])

    print("\nOpening 3D viewer (reference = off-white, design = maroon, both 75% opacity)...")

    app = o3d.visualization.gui.Application.instance
    app.initialize()

    vis = o3d.visualization.O3DVisualizer("Mesh comparison", 1024, 768)
    vis.show_settings = True

    mat_ref = o3d.visualization.rendering.MaterialRecord()
    mat_ref.shader = "defaultLit"
    mat_ref.base_color = [0.96, 0.96, 0.96, 0.75]

    mat_design = o3d.visualization.rendering.MaterialRecord()
    mat_design.shader = "defaultLit"
    mat_design.base_color = [0.5, 0.0, 0.0, 0.75]

    vis.add_geometry("Reference", ref_mesh, mat_ref)
    vis.add_geometry("Design", design_mesh, mat_design)

    vis.reset_camera_to_default()

    app.add_window(vis)
    app.run()


if __name__ == "__main__":
    main()
