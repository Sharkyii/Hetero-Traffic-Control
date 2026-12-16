"""
Main Command-Line Interface (CLI) Entry Point.

Unified runner for interactive simulation, single-flight evaluation,
parallel Monte Carlo benchmarks, publication figure rendering, and test execution.
"""

import sys
import os
import argparse
import subprocess

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)


def run_interactive_simulation(args):
    """Launches the real-time Pygame simulator with live telemetry HUD."""
    source = args.flight or "flight_dji0003_13_5"
    cmd = [sys.executable, os.path.join(ROOT_DIR, "simulation", "visualizer.py"), "--source", source]
    subprocess.run(cmd)


def run_evaluation(args):
    """Executes headless comparative evaluation of Model 1 vs Model 2 on a single flight."""
    source = args.flight or "flight_dji0003_13_5"
    profile = os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")
    cmd = [
        sys.executable,
        os.path.join(ROOT_DIR, "experiments", "evaluate_flight.py"),
        "--source", source,
        "--profile", profile
    ]
    if args.frames:
        cmd += ["--frames", str(args.frames)]
    subprocess.run(cmd)


def run_benchmark(args):
    """Runs every model variant on every flight in parallel (deterministic: one run each)."""
    workers = str(args.workers or 16)
    cmd = [
        sys.executable,
        os.path.join(ROOT_DIR, "experiments", "run_monte_carlo.py"),
        "--workers", workers
    ]
    if args.frames:
        cmd += ["--frames", str(args.frames)]
    subprocess.run(cmd)


def run_calibration(args):
    """Re-fits the global IDM + force parameters against the drone approach segments."""
    if not args.segments:
        sys.exit("--calibrate needs --segments <folder with flight_*/road_*/polygon_points.json>")
    cmd = [
        sys.executable,
        os.path.join(ROOT_DIR, "calibration", "force_optimizer.py"),
        "--root", os.path.abspath(args.segments),
        "--source", "all",
        "--trials", str(args.trials),
        "--out", "calibration/profiles/universal_profile.json",
    ]
    subprocess.run(cmd)


def run_figures(args):
    """Generates all publication figures in results/figures/."""
    from experiments.generate_figures import generate_all_figures
    generate_all_figures()
    print(f"Publication figures successfully written to {os.path.join(ROOT_DIR, 'results', 'figures')}")


def run_tests(args):
    """Runs the automated pytest test suite."""
    cmd = [sys.executable, "-m", "pytest", os.path.join(ROOT_DIR, "tests")]
    subprocess.run(cmd)


def run_demo(args):
    """Renders the side-by-side comparison videos (every number is live from the simulation).

    The presentation slide cards (experiments/generate_presentation_assets.py) are NOT
    regenerated: every number in them is a hard-coded literal (e.g. +73.3% throughput,
    +4.2 s earlier green, 0 collisions) that the corrected benchmark does not support.
    Rebuild them from results/logs/benchmark/benchmark_summary.json before using them.
    """
    print("\n--- Rendering side-by-side comparison videos & GIFs (needs pygame + imageio) ---")
    subprocess.run([sys.executable, os.path.join(ROOT_DIR, "experiments", "render_comparisons.py"), "--clip", "all"])
    print("\nPresentation slide cards skipped: their numbers are hard-coded and not supported by "
          "the benchmark (see experiments/generate_presentation_assets.py).")


def main():
    parser = argparse.ArgumentParser(
        description="Hetero-Traffic-Control: Empirical Traffic Modelling & Adaptive Signal Control CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --sim --flight flight_dji0003_13_5
  python main.py --calibrate --segments ../Traffic-Modelling-/new_sim/segments_new_versions --trials 50
  python main.py --eval --flight flight_dji0003_13_5
  python main.py --benchmark --workers 16
  python main.py --figures
  python main.py --demo
  python main.py --test
        """
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sim", action="store_true", help="Launch interactive Pygame visual simulator")
    group.add_argument("--eval", action="store_true", help="Run head-to-head dual model evaluation")
    group.add_argument("--benchmark", action="store_true", help="Run all models on all flights in parallel")
    group.add_argument("--calibrate", action="store_true", help="Re-fit calibrated parameters (writes universal_profile.json)")
    group.add_argument("--figures", action="store_true", help="Generate all publication figures")
    group.add_argument("--demo", action="store_true", help="Render comparison videos and presentation assets")
    group.add_argument("--test", action="store_true", help="Execute pytest test suite")

    parser.add_argument("--flight", type=str, default="flight_dji0003_13_5",
                        help="Drone flight dataset (e.g. flight_dji0003_13_5, flight_dji0007, flight_dji0005_21_8, flight_dji003_21_8)")
    parser.add_argument("--frames", type=int, default=None, help="Simulation duration in frames (default: whole recording)")
    parser.add_argument("--segments", type=str, default=None, help="Calibration segment folder (for --calibrate)")
    parser.add_argument("--trials", type=int, default=50, help="Calibration optimisation trials (default: 50)")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes for benchmark (default: 16)")

    args = parser.parse_args()

    if args.sim:
        run_interactive_simulation(args)
    elif args.eval:
        run_evaluation(args)
    elif args.benchmark:
        run_benchmark(args)
    elif args.calibrate:
        run_calibration(args)
    elif args.figures:
        run_figures(args)
    elif args.demo:
        run_demo(args)
    elif args.test:
        run_tests(args)


if __name__ == "__main__":
    main()
