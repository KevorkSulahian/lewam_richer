"""Canonical registry of official Hugging Face LeWAM benchmarks, datasets, and eval protocols."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkSpec:
    task: str
    hf_model_repo: str
    policy_name: str
    hf_dataset_repo: str
    dataset_filename: str
    dataset_stem: str
    compressed_zst: bool
    goal_offset_steps: int
    eval_budget: int
    long_goal_offset_steps: int
    long_eval_budget: int
    domain: str
    approx_h5_gb: float
    published_reactive_sr: float | None = None
    published_bok32_sr: float | None = None
    published_grad_sr: float | None = None


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "pusht": BenchmarkSpec(
        task="pusht",
        hf_model_repo="LeWAM/lewam-pusht",
        policy_name="lewam-pusht",
        hf_dataset_repo="LeWAM/lewam-pusht",
        dataset_filename="pusht.h5.zst",
        dataset_stem="pusht",
        compressed_zst=True,
        goal_offset_steps=25,
        eval_budget=50,
        long_goal_offset_steps=50,
        long_eval_budget=100,
        domain="2d_contact",
        approx_h5_gb=46.0,
        published_reactive_sr=0.853,
        published_bok32_sr=0.953,
        published_grad_sr=0.987,
    ),
    "pointmaze": BenchmarkSpec(
        task="pointmaze",
        hf_model_repo="LeWAM/lewam-pointmaze-large",
        policy_name="lewam-pointmaze-large",
        hf_dataset_repo="LeWAM/lewam-pointmaze-large",
        dataset_filename="pointmaze_large.h5",
        dataset_stem="pointmaze_large",
        compressed_zst=False,
        goal_offset_steps=50,
        eval_budget=100,
        long_goal_offset_steps=75,
        long_eval_budget=150,
        domain="2d_navigation",
        approx_h5_gb=12.0,
    ),
    "tworoom": BenchmarkSpec(
        task="tworoom",
        hf_model_repo="LeWAM/lewam-tworoom",
        policy_name="lewam-tworoom",
        hf_dataset_repo="LeWAM/lewam-tworoom",
        dataset_filename="tworoom.h5",
        dataset_stem="tworoom",
        compressed_zst=False,
        goal_offset_steps=100,
        eval_budget=150,
        long_goal_offset_steps=125,
        long_eval_budget=200,
        domain="2d_navigation",
        approx_h5_gb=12.8,
    ),
    "reacher": BenchmarkSpec(
        task="reacher",
        hf_model_repo="LeWAM/lewam-reacher",
        policy_name="lewam-reacher",
        hf_dataset_repo="LeWAM/lewam-reacher",
        dataset_filename="reacher_policy.h5",
        dataset_stem="reacher_policy",
        compressed_zst=False,
        goal_offset_steps=25,
        eval_budget=50,
        long_goal_offset_steps=50,
        long_eval_budget=100,
        domain="2d_control",
        approx_h5_gb=10.0,
    ),
    "cube": BenchmarkSpec(
        task="cube",
        hf_model_repo="LeWAM/lewam-cube",
        policy_name="lewam-cube",
        hf_dataset_repo="LeWAM/lewam-cube",
        dataset_filename="cube.h5.zst",
        dataset_stem="cube",
        compressed_zst=True,
        goal_offset_steps=25,
        eval_budget=50,
        long_goal_offset_steps=50,
        long_eval_budget=100,
        domain="3d_manipulation",
        approx_h5_gb=102.0,
        published_reactive_sr=0.993,
        published_bok32_sr=1.000,
        published_grad_sr=1.000,
    ),
    "scene": BenchmarkSpec(
        task="scene",
        hf_model_repo="LeWAM/lewam-scene",
        policy_name="lewam-scene",
        hf_dataset_repo="LeWAM/lewam-scene",
        dataset_filename="scene_expert.h5.zst",
        dataset_stem="scene_expert",
        compressed_zst=True,
        goal_offset_steps=25,
        eval_budget=50,
        long_goal_offset_steps=50,
        long_eval_budget=100,
        domain="3d_manipulation",
        approx_h5_gb=100.0,
        published_reactive_sr=0.907,
        published_bok32_sr=0.960,
        published_grad_sr=0.973,
    ),
    "puzzle": BenchmarkSpec(
        task="puzzle",
        hf_model_repo="LeWAM/lewam-puzzle",
        policy_name="lewam-puzzle",
        hf_dataset_repo="LeWAM/lewam-puzzle",
        dataset_filename="puzzle_expert.h5.zst",
        dataset_stem="puzzle_expert",
        compressed_zst=True,
        goal_offset_steps=25,
        eval_budget=50,
        long_goal_offset_steps=50,
        long_eval_budget=100,
        domain="3d_combinatorial",
        approx_h5_gb=100.0,
        published_reactive_sr=0.767,
        published_bok32_sr=0.767,
        published_grad_sr=0.787,
    ),
    "drawer": BenchmarkSpec(
        task="drawer",
        hf_model_repo="LeWAM/lewam-drawer",
        policy_name="lewam-drawer",
        hf_dataset_repo="LeWAM/lewam-drawer",
        dataset_filename="drawer.h5.zst",
        dataset_stem="drawer",
        compressed_zst=True,
        goal_offset_steps=50,
        eval_budget=100,
        long_goal_offset_steps=75,
        long_eval_budget=150,
        domain="3d_dexterous",
        approx_h5_gb=18.5,
        published_reactive_sr=0.640,
        published_bok32_sr=0.640,
        published_grad_sr=0.600,
    ),
    "toolhang": BenchmarkSpec(
        task="toolhang",
        hf_model_repo="LeWAM/lewam-toolhang",
        policy_name="lewam-toolhang",
        hf_dataset_repo="LeWAM/lewam-toolhang",
        dataset_filename="toolhang.h5",
        dataset_stem="toolhang",
        compressed_zst=False,
        goal_offset_steps=50,
        eval_budget=100,
        long_goal_offset_steps=75,
        long_eval_budget=150,
        domain="3d_precision",
        approx_h5_gb=5.0,
    ),
    "transport": BenchmarkSpec(
        task="transport",
        hf_model_repo="LeWAM/lewam-transport",
        policy_name="lewam-transport",
        hf_dataset_repo="LeWAM/lewam-transport",
        dataset_filename="transport.h5",
        dataset_stem="transport",
        compressed_zst=False,
        goal_offset_steps=50,
        eval_budget=100,
        long_goal_offset_steps=75,
        long_eval_budget=150,
        domain="3d_bimanual",
        approx_h5_gb=32.4,
    ),
}

PRIMARY_8_TASKS: tuple[str, ...] = (
    "pusht",
    "pointmaze",
    "tworoom",
    "reacher",
    "cube",
    "scene",
    "puzzle",
    "drawer",
)

# Balanced waves of 4 tasks for 4x L40S VM (keeps simultaneous disk footprint <= ~170 GB)
BLOCK1_WAVES: tuple[tuple[str, ...], ...] = (
    ("pusht", "pointmaze", "tworoom", "drawer"),   # ~89 GB total h5
    ("reacher", "cube", "scene", "puzzle"),        # large h5s handled carefully with disk cleanup
)

LONG_HORIZON_STRESS_TASKS: tuple[str, ...] = ("pusht", "cube", "scene")
STREAM_DISSECTION_TASKS: tuple[str, ...] = ("pusht", "drawer", "toolhang")
CALIBRATION_SEED: int = 42
TEST_SEEDS: tuple[int, ...] = (0, 1)
ALL_SEEDS: tuple[int, ...] = (42, 0, 1)
