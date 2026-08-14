from mfbo4bio.config import BOConfig, ExperimentConfig, RunConfig
from mfbo4bio.pipeline import run_industrial
from mfbo4bio.presets import DEFAULT_INDUSTRIAL_PRESET_ALPHA, DEFAULT_INDUSTRIAL_PRESET_BETA

# ── Settings ──────────────────────────────────────────────────────────────────
MTP_FEED_MODE = "none"  # "none" | "fixed_max" | "variable"
# ─────────────────────────────────────────────────────────────────────────────


def _run_industrial(
    *,
    output_name: str,
    sampling_method: str,
    seed: int,
    clone_distribution: str,
    platform_cond: bool,
    mtp_feed_mode: str,
) -> None:
    cfg = RunConfig(
        method="industrial",
        output_name=output_name,
        seed=seed,
        experiment=ExperimentConfig(
            clone_distribution=clone_distribution,
            mtp_feed_mode=mtp_feed_mode,
        ),
        bo=BOConfig(n_iterations=10),
    )
    run_industrial(cfg, sampling_method=sampling_method, platform_cond=platform_cond)


def _run_preset(preset):
    for i in range(preset.repeats):
        _run_industrial(
            output_name=f"factorial_{preset.date}_{i+1}",
            sampling_method="factorial",
            seed=i,
            clone_distribution=preset.clone_dist,
            platform_cond=preset.platform_cond,
            mtp_feed_mode=MTP_FEED_MODE,
        )
        _run_industrial(
            output_name=f"lhs_{preset.date}_{i+1}",
            sampling_method="latin_hypercube",
            seed=i,
            clone_distribution=preset.clone_dist,
            platform_cond=preset.platform_cond,
            mtp_feed_mode=MTP_FEED_MODE,
        )
        _run_industrial(
            output_name=f"sobol_{preset.date}_{i+1}",
            sampling_method="sobol",
            seed=i,
            clone_distribution=preset.clone_dist,
            platform_cond=preset.platform_cond,
            mtp_feed_mode=MTP_FEED_MODE,
        )


def main() -> None:
    _run_preset(DEFAULT_INDUSTRIAL_PRESET_ALPHA)
    _run_preset(DEFAULT_INDUSTRIAL_PRESET_BETA)


if __name__ == "__main__":
    main()
