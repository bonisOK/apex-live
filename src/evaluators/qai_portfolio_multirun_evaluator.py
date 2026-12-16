from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datamodules.qai_datamodule import (
    _align_quarter_close_prices,
    _align_target_prices,
    _attach_future_targets,
    _load_price_history,
    _load_split_frame,
)
from src.evaluators.portfolio_performance import (
    apply_hold_until_next_rebalance,
    load_market_benchmark_prices,
    market_growth_for_periods,
    performance_stats,
    portfolio_turnover,
    strategy_performance_row,
    summarize_holding_periods,
)
from src.utils.console import announce, render_kv_table, render_records_table
from src.utils.io import save_json
from src.utils.logging import ensure_dir


os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise ImportError("matplotlib is required for QaiPortfolioMultirunEvaluator") from exc


class QaiPortfolioMultirunEvaluator:
    WEIGHTS_COLUMNS = [
        "evaluation_scope",
        "source_split",
        "run_id",
        "risk_penalty",
        "concentration_penalty",
        "model_family",
        "model_target",
        "sample_key",
        "time_range",
        "quarter_end_date",
        "future_quarter_end_date",
        "ticker",
        "weight",
        "equal_weight",
        "current_price",
        "future_price",
        "target_future_price",
        "target_future_date",
        "holding_end_date",
        "holding_price_source",
        "ticker_return",
        "portfolio_growth",
        "benchmark_growth",
        "growth_alpha",
        "max_weight",
        "effective_holdings",
    ]
    SAMPLE_SUMMARY_COLUMNS = [
        "evaluation_scope",
        "source_split",
        "run_id",
        "sample_key",
        "time_range",
        "quarter_end_date",
        "future_quarter_end_date",
        "holding_end_date",
        "risk_penalty",
        "concentration_penalty",
        "model_family",
        "model_target",
        "ticker_count",
        "portfolio_growth",
        "benchmark_growth",
        "growth_alpha",
        "market_benchmark_growth",
        "max_weight",
        "effective_holdings",
    ]
    SAMPLE_KEY_COLUMNS = ["evaluation_scope", "source_split", "sample_key"]
    SUPPORTED_SCOPES = ("val", "test", "all")

    def __init__(
        self,
        multirun_root: str = "saves/run_artifacts/train_qai_portfolio",
        evaluation_scopes: list[str] | None = None,
        checkpoint_filename: str = "artifacts/best_checkpoint.pt",
        checkpoint_fallback_filenames: list[str] | None = None,
        top_strategy_count: int = 5,
        top_holdings_per_quarter: int = 10,
        device: str = "cpu",
        write_outputs: bool = True,
        allow_incomplete_runs: bool = False,
        build_best_family_ensemble: bool = True,
        ensemble_model_families: list[str] | None = None,
        ensemble_weighting: str = "equal",
        market_benchmark_path: str | None = "data/raw/spy_daily.csv",
        market_benchmark_symbol: str = "SPY",
        risk_free_rate: float = 0.0,
    ) -> None:
        self.multirun_root = multirun_root
        self.evaluation_scopes = evaluation_scopes or ["val", "test", "all"]
        unsupported = [scope for scope in self.evaluation_scopes if scope not in self.SUPPORTED_SCOPES]
        if unsupported:
            raise ValueError(
                f"Unsupported evaluation_scopes {unsupported}; expected any of {list(self.SUPPORTED_SCOPES)}."
            )
        self.checkpoint_filename = checkpoint_filename
        self.checkpoint_fallback_filenames = checkpoint_fallback_filenames or [
            "artifacts/best_checkpoint.pt",
            "artifacts/last_checkpoint.pt",
        ]
        self.top_strategy_count = top_strategy_count
        self.top_holdings_per_quarter = top_holdings_per_quarter
        self.device = device
        self.write_outputs = write_outputs
        self.allow_incomplete_runs = allow_incomplete_runs
        self.build_best_family_ensemble = build_best_family_ensemble
        self.ensemble_model_families = ensemble_model_families or ["attention", "bilstm"]
        self.ensemble_weighting = ensemble_weighting
        self.market_benchmark_path = market_benchmark_path
        self.market_benchmark_symbol = market_benchmark_symbol
        self.risk_free_rate = float(risk_free_rate)
        self._market_prices: pd.Series | None = None

    def evaluate(self, datamodule, model, metric_fn, run_dir: Path) -> dict:
        _ = model, metric_fn
        self._runtime_data_overrides = self._data_overrides_from_datamodule(datamodule)
        multirun_root = self._resolve_multirun_root(self.multirun_root)
        run_dirs = self._discover_run_dirs(multirun_root)
        diagnostic_run_cfg = (
            self._with_runtime_data_overrides(self._load_yaml(run_dirs[0] / "config_resolved.yaml"))
            if run_dirs
            else None
        )
        device = self._resolve_device(self.device)
        self._market_prices = self._load_market_prices()
        eval_output_dir = run_dir / "eval_outputs"
        if self.write_outputs:
            ensure_dir(eval_output_dir)

        render_kv_table(
            "Portfolio Multirun Evaluation",
            {
                "multirun_root": str(multirun_root),
                "run_count": len(run_dirs),
                "evaluation_scopes": ", ".join(self.evaluation_scopes),
                "device": str(device),
                "write_outputs": self.write_outputs,
                "allow_incomplete_runs": self.allow_incomplete_runs,
                "build_best_family_ensemble": self.build_best_family_ensemble,
                "ensemble_model_families": ", ".join(self.ensemble_model_families),
                "ensemble_weighting": self.ensemble_weighting,
                "return_accounting": "sum(weight * stock return), held until next rebalance",
                "market_benchmark": (
                    f"{self.market_benchmark_symbol} ({self._market_prices.index.min().date()} to "
                    f"{self._market_prices.index.max().date()})"
                    if self._market_prices is not None
                    else f"{self.market_benchmark_symbol} not loaded (missing {self.market_benchmark_path})"
                ),
            },
        )

        raw_counts_df, target_counts_df, sample_counts_df = self._build_validation_diagnostics(
            diagnostic_run_cfg
        )
        render_records_table(
            "Validation Raw Counts",
            raw_counts_df.to_dict(orient="records"),
        )
        render_records_table(
            "Validation Target Availability",
            target_counts_df.to_dict(orient="records"),
        )
        render_records_table(
            "Portfolio Samples by Split",
            sample_counts_df.to_dict(orient="records"),
        )

        val_results = self._summarize_scope(run_dirs, "val", device)
        if val_results["run_summary"].empty:
            skipped_runs = val_results.get("skipped_runs", pd.DataFrame())
            raise FileNotFoundError(
                "No replayable portfolio runs were found in the multirun directory."
                + (
                    f" Skipped runs: {skipped_runs.to_dict(orient='records')}"
                    if not skipped_runs.empty
                    else ""
                )
            )
        top_run_ids = val_results["run_summary"].head(self.top_strategy_count)["run_id"].tolist()
        best_family_ensemble = (
            self._build_best_family_ensemble(
                scope_results=val_results,
                selection_run_summary_df=val_results["run_summary"],
            )
            if self.build_best_family_ensemble
            else None
        )
        render_records_table(
            "Validation Top Strategies",
            val_results["run_summary"].head(self.top_strategy_count).to_dict(orient="records"),
        )
        if best_family_ensemble is not None:
            render_records_table(
                "Validation Best-Family Ensemble",
                [best_family_ensemble["summary"]],
            )
        render_kv_table(
            "Validation Indicator Feature Profile",
            self._indicator_feature_profile(val_results["run_summary"].head(1)),
        )

        metrics_payload: dict[str, Any] = {
            "multirun_root": str(multirun_root),
            "run_eval_output_dir": str(eval_output_dir),
            "top_runs_from_val": top_run_ids,
            "validation_diagnostics": {
                "raw_row_groups": raw_counts_df.to_dict(orient="records"),
                "target_availability": target_counts_df.to_dict(orient="records"),
                "portfolio_sample_counts": sample_counts_df.to_dict(orient="records"),
            },
            "best_family_ensemble": {
                "enabled": self.build_best_family_ensemble,
                "model_families": list(self.ensemble_model_families),
                "weighting": self.ensemble_weighting,
            },
            "skipped_runs": val_results.get("skipped_runs", pd.DataFrame()).to_dict(orient="records"),
            "scopes": {},
        }

        heatmap_path = multirun_root / "portfolio_eval_heatmaps_val.png"
        run_heatmap_path = eval_output_dir / "portfolio_eval_heatmaps_val.png"
        self._plot_validation_heatmaps(val_results["run_summary"], heatmap_path)
        self._plot_validation_heatmaps(val_results["run_summary"], run_heatmap_path)

        for scope in self.evaluation_scopes:
            scope_results = val_results if scope == "val" else self._summarize_scope(run_dirs, scope, device)
            output_paths = self._make_output_paths(multirun_root, scope)
            run_output_paths = self._make_output_paths(eval_output_dir, scope)
            scope_ensemble = (
                best_family_ensemble
                if scope == "val"
                else (
                    self._build_best_family_ensemble(
                        scope_results=scope_results,
                        selection_run_summary_df=val_results["run_summary"],
                    )
                    if self.build_best_family_ensemble
                    else None
                )
            )
            top_tables = self._build_top_strategy_tables(
                scope_results["weights"],
                scope_results["sample_summary"],
                val_results["run_summary"],
                top_run_ids,
            )
            nav_frames = self._build_nav_frames(scope_results["sample_summary"])
            self._plot_scope_growth(
                scope,
                nav_frames,
                top_run_ids,
                output_paths["growth_plot"],
                ensemble_nav_df=scope_ensemble["nav"] if scope_ensemble is not None else None,
            )
            self._plot_scope_growth(
                scope,
                nav_frames,
                top_run_ids,
                run_output_paths["growth_plot"],
                ensemble_nav_df=scope_ensemble["nav"] if scope_ensemble is not None else None,
            )

            render_records_table(
                f"{scope.upper()} Run Summary",
                scope_results["run_summary"].to_dict(orient="records"),
            )
            render_records_table(
                f"{scope.upper()} Total Portfolio Return",
                self._performance_table(scope_results["run_summary"], scope_ensemble),
            )
            render_records_table(
                f"{scope.upper()} Top-{self.top_strategy_count} Growth",
                top_tables["growth"].to_dict(orient="records"),
            )

            if self.write_outputs:
                scope_results["run_summary"].to_csv(output_paths["run_summary"], index=False)
                scope_results["weights"].to_csv(output_paths["sample_weights"], index=False)
                top_tables["growth"].to_csv(output_paths["growth_by_quarter"], index=False)
                top_tables["allocations"].to_csv(output_paths["top5_allocations"], index=False)
                top_tables["prices"].to_csv(output_paths["top_holdings_prices"], index=False)
                scope_results["run_summary"].to_csv(run_output_paths["run_summary"], index=False)
                scope_results["weights"].to_csv(run_output_paths["sample_weights"], index=False)
                top_tables["growth"].to_csv(run_output_paths["growth_by_quarter"], index=False)
                top_tables["allocations"].to_csv(run_output_paths["top5_allocations"], index=False)
                top_tables["prices"].to_csv(run_output_paths["top_holdings_prices"], index=False)
                if scope_ensemble is not None:
                    scope_ensemble["growth"].to_csv(
                        output_paths["best_family_ensemble_growth_by_quarter"], index=False
                    )
                    scope_ensemble["allocations"].to_csv(
                        output_paths["best_family_ensemble_allocations"], index=False
                    )
                    scope_ensemble["growth"].to_csv(
                        run_output_paths["best_family_ensemble_growth_by_quarter"], index=False
                    )
                    scope_ensemble["allocations"].to_csv(
                        run_output_paths["best_family_ensemble_allocations"], index=False
                    )

            metrics_payload["scopes"][scope] = {
                "run_count": int(len(scope_results["run_summary"])),
                "sample_count": int(len(scope_results["sample_summary"])),
                "dates": sorted(
                    {
                        pd.Timestamp(value).strftime("%Y-%m-%d")
                        for value in scope_results["sample_summary"]["quarter_end_date"].dropna()
                    }
                ),
                "top_strategies": scope_results["run_summary"]
                .head(self.top_strategy_count)
                .to_dict(orient="records"),
                "benchmark_terminal_nav": float(nav_frames["benchmark"]["rebased_nav"].iloc[-1]),
                "market_terminal_nav": (
                    float(nav_frames["market"]["rebased_nav"].iloc[-1])
                    if not nav_frames["market"].empty
                    else None
                ),
                "benchmarks": self._benchmark_stats(scope_results["run_summary"]),
                "indicator_feature_profile": self._indicator_feature_profile(
                    scope_results["run_summary"].head(1)
                ),
                "best_family_ensemble": (
                    {
                        **scope_ensemble["summary"],
                        "outputs": {
                            "multirun_root": {
                                "growth_by_quarter": str(
                                    output_paths["best_family_ensemble_growth_by_quarter"]
                                ),
                                "allocations": str(output_paths["best_family_ensemble_allocations"]),
                            },
                            "run_dir": {
                                "growth_by_quarter": str(
                                    run_output_paths["best_family_ensemble_growth_by_quarter"]
                                ),
                                "allocations": str(
                                    run_output_paths["best_family_ensemble_allocations"]
                                ),
                            },
                        },
                    }
                    if scope_ensemble is not None
                    else None
                ),
                "outputs": {
                    "multirun_root": {key: str(value) for key, value in output_paths.items()},
                    "run_dir": {key: str(value) for key, value in run_output_paths.items()},
                },
            }

        diagnostics_csv_path = multirun_root / "portfolio_eval_val_diagnostics.csv"
        run_diagnostics_csv_path = eval_output_dir / "portfolio_eval_val_diagnostics.csv"
        summary_json_path = multirun_root / "portfolio_eval_summary.json"
        run_summary_json_path = eval_output_dir / "portfolio_eval_summary.json"
        if self.write_outputs:
            target_counts_df.to_csv(diagnostics_csv_path, index=False)
            target_counts_df.to_csv(run_diagnostics_csv_path, index=False)
            save_json(metrics_payload, summary_json_path)
            save_json(metrics_payload, run_summary_json_path)

        ensure_dir(run_dir)
        save_json(metrics_payload, run_dir / "metrics_eval.json")
        return metrics_payload

    def _resolve_device(self, configured_device: str) -> torch.device:
        if configured_device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if configured_device == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(configured_device)

    def _resolve_multirun_root(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = (self._repo_root() / candidate).resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"Multirun path does not exist: {candidate}")
        if (candidate / "multirun.yaml").exists():
            return candidate
        if candidate.name.isdigit() and (candidate.parent / "multirun.yaml").exists():
            return candidate.parent
        raise FileNotFoundError(
            f"Could not resolve a multirun root from {candidate}; expected multirun.yaml in that folder or its parent."
        )

    def _repo_root(self) -> Path:
        current = Path.cwd().resolve()
        for candidate in [current, *current.parents]:
            if (candidate / "pyproject.toml").exists() and (candidate / "src").exists():
                if str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
                return candidate
        raise FileNotFoundError("Could not locate project root.")

    def _discover_run_dirs(self, multirun_root: Path) -> list[Path]:
        return sorted(
            [path for path in multirun_root.iterdir() if path.is_dir() and path.name.isdigit()],
            key=lambda item: int(item.name),
        )

    def _resolve_checkpoint_path(self, run_dir: Path) -> Path:
        candidate_paths = [run_dir / self.checkpoint_filename]
        candidate_paths.extend(run_dir / filename for filename in self.checkpoint_fallback_filenames)

        seen: list[Path] = []
        for candidate in candidate_paths:
            if candidate in seen:
                continue
            seen.append(candidate)
            if candidate.exists():
                return candidate

        checked = ", ".join(str(path) for path in seen)
        raise FileNotFoundError(f"Could not find a checkpoint for run {run_dir}. Checked: {checked}")

    def _load_yaml(self, path: Path) -> dict:
        return yaml.safe_load(path.read_text())

    def _load_json(self, path: Path) -> dict | list | None:
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def _resolve_repo_path(self, path_value: str | Path | None) -> str | None:
        if path_value in {None, "", "null"}:
            return path_value
        path = Path(path_value)
        return str(path if path.is_absolute() else (self._repo_root() / path).resolve())

    def _build_datamodule(self, run_cfg: dict):
        data_cfg_dict = dict(run_cfg["data"])
        for key in ["train_path", "val_path", "test_path", "price_history_path"]:
            if key in data_cfg_dict:
                data_cfg_dict[key] = self._resolve_repo_path(data_cfg_dict[key])
        datamodule = instantiate(OmegaConf.create(data_cfg_dict))
        datamodule.setup()
        return datamodule

    def _data_overrides_from_datamodule(self, datamodule) -> dict[str, Any]:
        if datamodule is None:
            return {}

        override_keys = [
            "train_path",
            "val_path",
            "test_path",
            "price_history_path",
            "horizons",
            "target_horizon",
            "target_frequency",
            "price_field",
            "flat_return_threshold",
        ]
        overrides = {}
        for key in override_keys:
            if hasattr(datamodule, key):
                value = getattr(datamodule, key)
                if value is not None:
                    overrides[key] = value
        return overrides

    def _with_runtime_data_overrides(self, run_cfg: dict) -> dict:
        overrides = getattr(self, "_runtime_data_overrides", {}) or {}
        if not overrides:
            return run_cfg
        merged = dict(run_cfg)
        merged["data"] = {**dict(run_cfg.get("data", {}) or {}), **overrides}
        return merged

    def _build_model(self, run_cfg: dict, datamodule):
        return self._build_model_from_cfg(
            model_cfg=dict(run_cfg["model"]),
            datamodule=datamodule,
            seed=run_cfg.get("seed", 123),
        )

    def _build_model_from_cfg(self, model_cfg: dict[str, Any], datamodule, seed: int = 123):
        materialized_cfg = dict(model_cfg)
        if materialized_cfg.get("input_dim") in {None, "auto"}:
            materialized_cfg["input_dim"] = datamodule.feature_dim
        if materialized_cfg.get("sequence_length") in {None, "auto"}:
            materialized_cfg["sequence_length"] = datamodule.max_sequence_length
        if materialized_cfg.get("theme_prefixes") and hasattr(datamodule, "feature_names"):
            from src.models.theme_bottleneck import materialize_theme_columns

            materialized_cfg = materialize_theme_columns(materialized_cfg, datamodule.feature_names)
        if materialized_cfg.get("cash_feature") and hasattr(datamodule, "feature_names"):
            from src.models.weight_cap import materialize_cash_index

            materialized_cfg = materialize_cash_index(materialized_cfg, datamodule.feature_names)
        parent_cfg = OmegaConf.create({"seed": seed, "model": materialized_cfg})
        return instantiate(parent_cfg.model)

    def _restore_model_from_checkpoint(self, run_cfg: dict, datamodule, checkpoint: dict, run_dir: Path):
        state_dict = checkpoint.get("model_state_dict", {})
        if not state_dict:
            raise RuntimeError(f"Checkpoint for run {run_dir.name} does not contain model_state_dict.")

        model = self._build_model(run_cfg, datamodule)
        model_target = self._resolve_model_target(run_cfg)
        model_family = self._resolve_model_family(run_cfg)
        try:
            model.load_state_dict(state_dict)
            return model, model_target, model_family
        except RuntimeError as primary_error:
            inferred_cfg, inferred_family = self._infer_model_cfg_from_state_dict(
                state_dict=state_dict,
                datamodule=datamodule,
                run_cfg=run_cfg,
            )
            if inferred_cfg is None:
                raise primary_error
            recovered_model = self._build_model_from_cfg(
                model_cfg=inferred_cfg,
                datamodule=datamodule,
                seed=run_cfg.get("seed", 123),
            )
            try:
                recovered_model.load_state_dict(state_dict)
            except RuntimeError as fallback_error:
                raise RuntimeError(
                    f"{primary_error}\nFallback model inference also failed: {fallback_error}"
                ) from fallback_error
            recovered_target = self._resolve_model_target({"model": inferred_cfg})
            announce(
                f"Recovered run {run_dir.name} model from checkpoint signature: {recovered_target}",
                style="yellow",
            )
            return recovered_model, recovered_target, inferred_family

    def _infer_model_cfg_from_state_dict(
        self,
        *,
        state_dict: dict[str, Any],
        datamodule,
        run_cfg: dict,
    ) -> tuple[dict[str, Any] | None, str]:
        model_cfg = dict(run_cfg.get("model", {}) or {})
        keys = set(state_dict.keys())

        if any(key.startswith("encoder.weight_ih_l") for key in keys):
            embedding_dim = int(state_dict["norm.weight"].numel())
            hidden_dim = max(1, embedding_dim // 2)
            input_dim = int(state_dict["encoder.weight_ih_l0"].shape[1])
            layer_ids = [
                int(match.group(1))
                for key in keys
                if (match := re.match(r"encoder\.weight_ih_l(\d+)$", key))
            ]
            num_layers = max(layer_ids) + 1 if layer_ids else int(model_cfg.get("num_layers", 1))
            inferred = {
                "_target_": "src.models.qai_portfolio_bilstm.QaiPortfolioBiLSTMModel",
                "input_dim": input_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": float(model_cfg.get("dropout", 0.1)),
                "sequence_length": datamodule.max_sequence_length,
            }
            return inferred, "bilstm"

        if "input_projection.weight" in keys and "position_embedding" in keys:
            hidden_dim = int(state_dict["input_projection.weight"].shape[0])
            input_dim = int(state_dict["input_projection.weight"].shape[1])
            sequence_length = int(state_dict["position_embedding"].shape[1])
            layer_ids = [
                int(match.group(1))
                for key in keys
                if (match := re.match(r"history_encoder\.layers\.(\d+)\.", key))
            ]
            num_layers = max(layer_ids) + 1 if layer_ids else int(model_cfg.get("num_layers", 1))
            configured_heads = int(model_cfg.get("num_heads", 4))
            num_heads = configured_heads if hidden_dim % configured_heads == 0 else next(
                (candidate for candidate in [8, 6, 4, 3, 2, 1] if hidden_dim % candidate == 0),
                1,
            )
            inferred = {
                "_target_": "src.models.qai_portfolio_attention.QaiPortfolioAttentionModel",
                "input_dim": input_dim,
                "hidden_dim": hidden_dim,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "dropout": float(model_cfg.get("dropout", 0.1)),
                "sequence_length": sequence_length,
            }
            return inferred, "attention"

        return None, self._resolve_model_family(run_cfg)

    def _resolve_model_target(self, run_cfg: dict) -> str:
        model_cfg = run_cfg.get("model", {}) or {}
        return str(model_cfg.get("_target_", "unknown"))

    def _resolve_model_family(self, run_cfg: dict) -> str:
        portfolio_model = run_cfg.get("portfolio_model")
        if portfolio_model not in {None, "", "null"}:
            return str(portfolio_model)
        target = self._resolve_model_target(run_cfg)
        target_name = target.rsplit(".", 1)[-1]
        if target_name.startswith("QaiPortfolio") and target_name.endswith("Model"):
            target_name = target_name[len("QaiPortfolio") : -len("Model")]
        return target_name.lower()

    def _feature_profile(self, datamodule) -> dict[str, int]:
        feature_names = list(getattr(datamodule, "feature_names", []) or [])
        economics_feature_count = sum(1 for column in feature_names if column.startswith("econ_"))
        technical_feature_count = sum(1 for column in feature_names if column.startswith("tech_"))
        return {
            "feature_dim": int(getattr(datamodule, "feature_dim", len(feature_names))),
            "economics_feature_count": economics_feature_count,
            "technical_feature_count": technical_feature_count,
            "indicator_feature_count": economics_feature_count + technical_feature_count,
        }

    def _indicator_feature_profile(self, run_summary_df: pd.DataFrame) -> dict[str, Any]:
        if run_summary_df.empty:
            return {}
        row = run_summary_df.iloc[0]
        return {
            "model_family": row.get("model_family"),
            "feature_dim": int(row.get("feature_dim", 0) or 0),
            "economics_feature_count": int(row.get("economics_feature_count", 0) or 0),
            "technical_feature_count": int(row.get("technical_feature_count", 0) or 0),
            "indicator_feature_count": int(row.get("indicator_feature_count", 0) or 0),
        }

    def _dataloaders_for_scope(self, datamodule, evaluation_scope: str):
        if evaluation_scope == "val":
            return [("val", datamodule.val_dataloader())]
        if evaluation_scope == "test":
            return [("test", datamodule.test_dataloader())]
        if evaluation_scope == "all":
            return [
                ("train", datamodule.train_dataloader()),
                ("val", datamodule.val_dataloader()),
                ("test", datamodule.test_dataloader()),
            ]
        raise ValueError(f"Unsupported evaluation_scope: {evaluation_scope}")

    def _move_to_device(self, value, device: torch.device):
        if isinstance(value, dict):
            return {key: self._move_to_device(item, device) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._move_to_device(item, device) for item in value)
        return value.to(device) if hasattr(value, "to") else value

    def _evaluate_run(
        self,
        run_dir: Path,
        evaluation_scope: str,
        device: torch.device,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        run_cfg = self._with_runtime_data_overrides(self._load_yaml(run_dir / "config_resolved.yaml"))
        final_metrics = self._load_json(run_dir / "metrics.json") or {}
        best_metrics = self._load_json(run_dir / "artifacts" / "best_metrics.json") or {}
        best_checkpoint_summary = (
            self._load_json(run_dir / "artifacts" / "best_checkpoint_summary.json") or {}
        )

        datamodule = self._build_datamodule(run_cfg)
        checkpoint_path = self._resolve_checkpoint_path(run_dir)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model, model_target, model_family = self._restore_model_from_checkpoint(
            run_cfg=run_cfg,
            datamodule=datamodule,
            checkpoint=checkpoint,
            run_dir=run_dir,
        )
        feature_profile = self._feature_profile(datamodule)
        model.to(device)
        model.eval()

        sample_rows: list[dict[str, Any]] = []
        sample_summary_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for source_split, dataloader in self._dataloaders_for_scope(datamodule, evaluation_scope):
                for batch in dataloader:
                    batch = self._move_to_device(batch, device)
                    outputs = model(
                        batch["features"],
                        history_attention_mask=batch.get("history_attention_mask"),
                        ticker_attention_mask=batch.get("ticker_attention_mask"),
                    )
                    weights = outputs["weights"].detach().cpu()
                    current_prices = batch["current_prices"].detach().cpu()
                    future_prices = batch["future_prices"].detach().cpu()
                    ticker_attention_mask = batch["ticker_attention_mask"].detach().cpu().bool()

                    for sample_idx in range(weights.size(0)):
                        valid_mask = ticker_attention_mask[sample_idx]
                        ticker_count = int(valid_mask.sum().item())
                        if ticker_count == 0:
                            continue

                        valid_weights = weights[sample_idx][valid_mask].numpy().astype(float)
                        valid_weights = valid_weights / max(valid_weights.sum(), 1e-8)
                        valid_current = current_prices[sample_idx][valid_mask].numpy().astype(float)
                        valid_future = future_prices[sample_idx][valid_mask].numpy().astype(float)
                        equal_weights = np.full(ticker_count, 1.0 / ticker_count, dtype=float)
                        tickers = list(batch["tickers"][sample_idx])[:ticker_count]
                        quarter_end_date = pd.Timestamp(batch["quarter_end_date"][sample_idx]).normalize()
                        future_quarter_end_date = pd.Timestamp(
                            batch["future_quarter_end_date"][sample_idx]
                        ).normalize()
                        time_range = str(batch["time_range"][sample_idx])

                        # Provisional one-step growth; replaced in _finalize_run_frames by the
                        # hold-until-next-rebalance return (sum of weight * stock return).
                        ticker_returns = valid_future / np.maximum(valid_current, 1e-8) - 1.0
                        portfolio_growth = 1.0 + float(np.sum(valid_weights * ticker_returns))
                        benchmark_growth = 1.0 + float(np.mean(ticker_returns))
                        growth_alpha = portfolio_growth - benchmark_growth
                        max_weight = float(valid_weights.max())
                        effective_holdings = float(1.0 / max(np.square(valid_weights).sum(), 1e-8))
                        sample_key = f"{source_split}__{time_range}__{quarter_end_date.date()}"

                        sample_summary_rows.append(
                            {
                                "evaluation_scope": evaluation_scope,
                                "source_split": source_split,
                                "run_id": int(run_dir.name),
                                "sample_key": sample_key,
                                "time_range": time_range,
                                "quarter_end_date": quarter_end_date,
                                "future_quarter_end_date": future_quarter_end_date,
                                "risk_penalty": float(run_cfg["loss"]["risk_penalty"]),
                                "concentration_penalty": float(run_cfg["loss"]["concentration_penalty"]),
                                "model_family": model_family,
                                "model_target": model_target,
                                **feature_profile,
                                "ticker_count": ticker_count,
                                "portfolio_growth": portfolio_growth,
                                "benchmark_growth": benchmark_growth,
                                "growth_alpha": growth_alpha,
                                "max_weight": max_weight,
                                "effective_holdings": effective_holdings,
                            }
                        )

                        for ticker, weight, equal_weight, current_price, future_price, ticker_return in zip(
                            tickers,
                            valid_weights,
                            equal_weights,
                            valid_current,
                            valid_future,
                            ticker_returns,
                        ):
                            sample_rows.append(
                                {
                                    "evaluation_scope": evaluation_scope,
                                    "source_split": source_split,
                                    "run_id": int(run_dir.name),
                                    "risk_penalty": float(run_cfg["loss"]["risk_penalty"]),
                                    "concentration_penalty": float(run_cfg["loss"]["concentration_penalty"]),
                                    "model_family": model_family,
                                    "model_target": model_target,
                                    **feature_profile,
                                    "sample_key": sample_key,
                                    "time_range": time_range,
                                    "quarter_end_date": quarter_end_date,
                                    "future_quarter_end_date": future_quarter_end_date,
                                    "ticker": str(ticker),
                                    "weight": float(weight),
                                    "equal_weight": float(equal_weight),
                                    "current_price": float(current_price),
                                    "future_price": float(future_price),
                                    "ticker_return": float(ticker_return),
                                    "portfolio_growth": portfolio_growth,
                                    "benchmark_growth": benchmark_growth,
                                    "growth_alpha": growth_alpha,
                                    "max_weight": max_weight,
                                    "effective_holdings": effective_holdings,
                                }
                            )

        metadata = {
            "evaluation_scope": evaluation_scope,
            "run_id": int(run_dir.name),
            "risk_penalty": float(run_cfg["loss"]["risk_penalty"]),
            "concentration_penalty": float(run_cfg["loss"]["concentration_penalty"]),
            "model_family": model_family,
            "model_target": model_target,
            **feature_profile,
            "best_epoch": best_metrics.get("epoch")
            or best_checkpoint_summary.get("epoch")
            or checkpoint.get("epoch"),
            "final_epoch": final_metrics.get("epoch"),
            "saved_best_val_growth_alpha": best_metrics.get("val_growth_alpha"),
            "saved_best_val_effective_holdings": best_metrics.get("val_effective_holdings"),
            "saved_final_val_growth_alpha": final_metrics.get("val_growth_alpha"),
            "saved_final_val_effective_holdings": final_metrics.get("val_effective_holdings"),
        }
        sample_df, sample_summary_df = self._finalize_run_frames(
            pd.DataFrame(sample_rows) if sample_rows else pd.DataFrame(columns=self.WEIGHTS_COLUMNS),
            pd.DataFrame(sample_summary_rows)
            if sample_summary_rows
            else pd.DataFrame(columns=self.SAMPLE_SUMMARY_COLUMNS),
        )
        return sample_df, sample_summary_df, metadata

    PERFORMANCE_TABLE_COLUMNS = [
        "start_date",
        "end_date",
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "avg_turnover",
        "equal_weight_total_return",
        "market_total_return",
        "excess_return_vs_equal_weight",
        "excess_return_vs_market",
    ]

    def _performance_table(
        self,
        run_summary_df: pd.DataFrame,
        ensemble: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if ensemble is not None:
            rows.append(
                {"strategy": ensemble["summary"]["strategy_label"]}
                | {key: ensemble["summary"].get(key) for key in self.PERFORMANCE_TABLE_COLUMNS}
            )
        for record in run_summary_df.to_dict(orient="records"):
            rows.append(
                {"strategy": f"run {record['run_id']} ({record['model_family']})"}
                | {key: record.get(key) for key in self.PERFORMANCE_TABLE_COLUMNS}
            )
        return rows

    def _benchmark_stats(self, run_summary_df: pd.DataFrame) -> dict[str, Any]:
        if run_summary_df.empty:
            return {}
        record = run_summary_df.iloc[0].to_dict()
        keys = [
            "total_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
        ]
        return {
            "start_date": record.get("start_date"),
            "end_date": record.get("end_date"),
            "equal_weight": {key: record.get(f"equal_weight_{key}") for key in keys},
            "market": {
                "symbol": self.market_benchmark_symbol,
                **{key: record.get(f"market_{key}") for key in keys},
            },
        }

    def _load_market_prices(self) -> pd.Series | None:
        if not self.market_benchmark_path:
            return None
        path = Path(self.market_benchmark_path)
        if not path.is_absolute():
            path = self._repo_root() / path
        prices = load_market_benchmark_prices(path, symbol=self.market_benchmark_symbol)
        if prices is None:
            announce(
                f"Market benchmark {self.market_benchmark_symbol} not found at {path}; "
                "run scripts/download_benchmark_prices.py to add it. Continuing without it."
            )
        return prices

    def _finalize_run_frames(
        self,
        sample_df: pd.DataFrame,
        sample_summary_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Turn per-ticker allocations into total-portfolio holding-period returns.

        Each allocation is held until the run's next rebalance date (so Fri/weekend/
        holiday moves are included and quarterly rebalancing works the same way),
        and growth is sum(weight * stock return) for the model and 1/N for the
        equal-weight benchmark.
        """
        if sample_df.empty or sample_summary_df.empty:
            return sample_df, sample_summary_df
        sample_df = apply_hold_until_next_rebalance(sample_df, strategy_columns=["run_id"])
        group_columns = ["run_id"] + self.SAMPLE_KEY_COLUMNS
        periods_df = summarize_holding_periods(sample_df, group_columns)
        periods_df["market_benchmark_growth"] = self._market_growth(
            periods_df.merge(
                sample_summary_df[group_columns + ["quarter_end_date"]], on=group_columns, how="left"
            )
        )
        growth_columns = [
            "holding_end_date",
            "portfolio_growth",
            "benchmark_growth",
            "growth_alpha",
            "market_benchmark_growth",
            "max_weight",
            "effective_holdings",
        ]
        sample_summary_df = sample_summary_df.drop(
            columns=[column for column in growth_columns if column in sample_summary_df.columns]
        ).merge(periods_df[group_columns + growth_columns], on=group_columns, how="left")
        sample_df = sample_df.drop(
            columns=[
                column
                for column in ["portfolio_growth", "benchmark_growth", "growth_alpha", "max_weight", "effective_holdings"]
                if column in sample_df.columns
            ]
        ).merge(
            periods_df[group_columns + ["portfolio_growth", "benchmark_growth", "growth_alpha", "max_weight", "effective_holdings"]],
            on=group_columns,
            how="left",
        )
        return sample_df, sample_summary_df

    def _market_growth(self, periods_df: pd.DataFrame) -> np.ndarray:
        if periods_df.empty:
            return np.array([], dtype=float)
        return market_growth_for_periods(
            self._market_prices,
            periods_df["quarter_end_date"],
            periods_df["holding_end_date"],
        )

    def _summarize_scope(
        self,
        run_dirs: list[Path],
        evaluation_scope: str,
        device: torch.device,
    ) -> dict[str, pd.DataFrame]:
        all_sample_frames = []
        all_sample_summary_frames = []
        run_summary_rows = []
        skipped_runs: list[dict[str, Any]] = []

        for run_dir in run_dirs:
            try:
                sample_df, sample_summary_df, metadata = self._evaluate_run(
                    run_dir, evaluation_scope, device
                )
            except (FileNotFoundError, RuntimeError) as exc:
                if not self.allow_incomplete_runs:
                    raise RuntimeError(
                        f"Run {run_dir.name} cannot be evaluated for scope {evaluation_scope}: {exc}"
                    ) from exc
                skipped_runs.append(
                    {
                        "run_id": int(run_dir.name) if run_dir.name.isdigit() else run_dir.name,
                        "evaluation_scope": evaluation_scope,
                        "reason": str(exc),
                    }
                )
                continue
            if sample_summary_df.empty:
                skipped_runs.append(
                    {
                        "run_id": int(run_dir.name) if run_dir.name.isdigit() else run_dir.name,
                        "evaluation_scope": evaluation_scope,
                        "reason": "No portfolio samples were produced for this evaluation scope.",
                    }
                )
                continue

            all_sample_frames.append(sample_df)
            all_sample_summary_frames.append(sample_summary_df)

            sample_summary_df = sample_summary_df.sort_values(
                ["quarter_end_date", "source_split"]
            ).reset_index(drop=True)
            cumulative_growth = (
                float(sample_summary_df["portfolio_growth"].cumprod().iloc[-1])
                if not sample_summary_df.empty
                else float("nan")
            )
            cumulative_benchmark_growth = (
                float(sample_summary_df["benchmark_growth"].cumprod().iloc[-1])
                if not sample_summary_df.empty
                else float("nan")
            )
            performance_row = strategy_performance_row(
                sample_summary_df,
                risk_free_rate=self.risk_free_rate,
                turnover=portfolio_turnover(sample_df, strategy_columns=["run_id"])["turnover"],
            )
            run_summary_rows.append(
                {
                    **metadata,
                    "strategy_label": (
                        f"run {metadata['run_id']} | model={metadata['model_family']} | "
                        f"risk={metadata['risk_penalty']} | "
                        f"conc={metadata['concentration_penalty']}"
                    ),
                    "sample_count": int(len(sample_summary_df)),
                    "portfolio_growth_mean": float(sample_summary_df["portfolio_growth"].mean()),
                    "benchmark_growth_mean": float(sample_summary_df["benchmark_growth"].mean()),
                    "growth_alpha_mean": float(sample_summary_df["growth_alpha"].mean()),
                    "max_weight_mean": float(sample_summary_df["max_weight"].mean()),
                    "effective_holdings_mean": float(sample_summary_df["effective_holdings"].mean()),
                    "ticker_count_mean": float(sample_summary_df["ticker_count"].mean()),
                    "cumulative_growth": cumulative_growth,
                    "benchmark_cumulative_growth": cumulative_benchmark_growth,
                    "cumulative_alpha": cumulative_growth - cumulative_benchmark_growth,
                    **performance_row,
                }
            )

        weights_df = pd.concat(all_sample_frames, ignore_index=True) if all_sample_frames else pd.DataFrame()
        sample_summary_df = (
            pd.concat(all_sample_summary_frames, ignore_index=True)
            if all_sample_summary_frames
            else pd.DataFrame()
        )
        run_summary_df = pd.DataFrame(run_summary_rows)
        if not run_summary_df.empty:
            run_summary_df = run_summary_df.sort_values("growth_alpha_mean", ascending=False).reset_index(
                drop=True
            )
        return {
            "weights": weights_df.sort_values(["run_id", "quarter_end_date", "source_split", "ticker"]).reset_index(drop=True)
            if not weights_df.empty
            else weights_df,
            "sample_summary": sample_summary_df.sort_values(["run_id", "quarter_end_date", "source_split"]).reset_index(
                drop=True
            )
            if not sample_summary_df.empty
            else sample_summary_df,
            "run_summary": run_summary_df,
            "skipped_runs": pd.DataFrame(skipped_runs),
        }

    def _build_validation_diagnostics(
        self,
        run_cfg: dict | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        repo_root = self._repo_root()
        data_cfg = dict((run_cfg or {}).get("data", {}) or {})
        val_path = Path(self._resolve_repo_path(data_cfg.get("val_path", "data/preprocessed/val.csv")))
        train_path = Path(self._resolve_repo_path(data_cfg.get("train_path", "data/preprocessed/train.csv")))
        test_path = Path(self._resolve_repo_path(data_cfg.get("test_path", "data/preprocessed/test.csv")))
        price_history_path = Path(
            self._resolve_repo_path(data_cfg.get("price_history_path", "data/raw/us-shareprices-daily.csv"))
        )
        target_frequency = str(data_cfg.get("target_frequency", "quarterly"))
        price_field = str(data_cfg.get("price_field", "Adj. Close"))
        horizons = [int(value) for value in data_cfg.get("horizons", [1])]
        target_horizon = int(data_cfg.get("target_horizon") or max(horizons))
        flat_return_threshold = float(data_cfg.get("flat_return_threshold", 0.02))

        val_df = pd.read_csv(val_path)
        val_df["quarter_end_date"] = pd.to_datetime(val_df["quarter_end_date"])
        raw_counts_df = (
            val_df.groupby(["time_range", "quarter_end_date"], as_index=False)
            .agg(ticker_count=("ticker", "size"))
            .sort_values("quarter_end_date")
        )

        val_split = _load_split_frame(
            val_path,
            "val",
            target_frequency=target_frequency,
        )
        price_history = _load_price_history(
            price_history_path,
            price_field=price_field,
        )
        quarter_prices = _align_quarter_close_prices(
            price_history,
            price_field=price_field,
        ) if target_frequency == "quarterly" else _align_target_prices(
            price_history,
            price_field=price_field,
            target_frequency=target_frequency,
        )
        targets = _attach_future_targets(
            quarter_prices,
            horizons=horizons,
            flat_return_threshold=flat_return_threshold,
            target_frequency=target_frequency,
        )
        merged = val_split.merge(targets, how="left", on=["ticker", "quarter_end_date", "time_range"])
        future_price_column = f"future_price_t{target_horizon}"
        target_counts_df = (
            merged.groupby(["time_range", "quarter_end_date"], as_index=False)
            .agg(
                tickers=("ticker", "size"),
                quarter_price_nonnull=("quarter_price", lambda s: int(s.notna().sum())),
                **{
                    f"{future_price_column}_nonnull": (
                        future_price_column,
                        lambda s: int(s.notna().sum()),
                    )
                },
            )
            .sort_values("quarter_end_date")
        )

        datamodule = instantiate(
            OmegaConf.create(
                {
                    "_target_": "src.datamodules.qai_portfolio_datamodule.QaiPortfolioDataModule",
                    "train_path": str(train_path),
                    "val_path": str(val_path),
                    "test_path": str(test_path),
                    "price_history_path": str(price_history_path),
                    "sequence_length": int(data_cfg.get("sequence_length", 4)),
                    "feature_columns": data_cfg.get("feature_columns"),
                    "exclude_columns": data_cfg.get(
                        "exclude_columns",
                        [
                            "split",
                            "window_ready",
                            "horizon_target_ready",
                            "ticker_history_index",
                        ],
                    ),
                    "horizons": horizons,
                    "target_horizon": target_horizon,
                    "target_frequency": target_frequency,
                    "price_field": price_field,
                    "flat_return_threshold": flat_return_threshold,
                    "batch_size": int(data_cfg.get("batch_size", 8)),
                    "num_workers": int(data_cfg.get("num_workers", 0)),
                    # Quarterly rebalancing: keep the same sample filters as the runs.
                    **{
                        key: data_cfg[key]
                        for key in ["eval_rebalance_months", "purge_target_overlap_splits"]
                        if data_cfg.get(key) is not None
                    },
                }
            )
        )
        datamodule.setup()
        sample_counts_df = pd.DataFrame(
            [
                {
                    "split": split,
                    "portfolio_samples": len(datamodule.samples_by_split[split]),
                    "sample_dates": ", ".join(
                        sorted(
                            {
                                pd.Timestamp(sample["quarter_end_date"]).strftime("%Y-%m-%d")
                                for sample in datamodule.samples_by_split[split]
                            }
                        )
                    ),
                }
                for split in ["train", "val", "test"]
            ]
        )
        return raw_counts_df, target_counts_df, sample_counts_df

    def _build_best_family_ensemble(
        self,
        scope_results: dict[str, pd.DataFrame],
        selection_run_summary_df: pd.DataFrame,
    ) -> dict[str, Any]:
        if self.ensemble_weighting != "equal":
            raise ValueError(
                f"Unsupported ensemble_weighting: {self.ensemble_weighting}. Expected 'equal'."
            )
        if len(self.ensemble_model_families) != 2:
            raise ValueError(
                "Best-family ensemble currently requires exactly two model families."
            )

        selected_rows = []
        for family in self.ensemble_model_families:
            family_df = selection_run_summary_df.loc[
                selection_run_summary_df["model_family"] == family
            ].reset_index(drop=True)
            if family_df.empty:
                raise ValueError(
                    f"Could not build best-family ensemble; missing model_family={family} in validation summary."
                )
            selected_rows.append(family_df.iloc[0].to_dict())

        run_ids = [int(row["run_id"]) for row in selected_rows]
        family_labels = [str(row["model_family"]) for row in selected_rows]
        weights_df = scope_results["weights"]
        sample_summary_df = scope_results["sample_summary"]
        if weights_df.empty or sample_summary_df.empty:
            raise ValueError("Cannot build best-family ensemble from empty scope results.")
        if "holding_end_date" not in weights_df.columns:
            # Older saved CSVs: re-price each allocation at the next rebalance date.
            weights_df = apply_hold_until_next_rebalance(weights_df, strategy_columns=["run_id"])

        join_columns = [
            "evaluation_scope",
            "source_split",
            "sample_key",
            "time_range",
            "quarter_end_date",
            "future_quarter_end_date",
            "ticker",
        ]
        per_family_frames = []
        for family, run_id in zip(family_labels, run_ids):
            family_weights_df = weights_df.loc[weights_df["run_id"] == run_id].copy()
            if family_weights_df.empty:
                raise ValueError(
                    f"Could not build best-family ensemble; no replayed weights for run_id={run_id}."
                )
            family_weights_df = family_weights_df[
                join_columns
                + ["weight", "equal_weight", "current_price", "future_price", "holding_end_date"]
            ]
            family_weights_df = family_weights_df.rename(
                columns={"weight": f"weight_{family}"}
            )
            per_family_frames.append(family_weights_df)

        merged_weights_df = per_family_frames[0]
        for family, family_frame in zip(family_labels[1:], per_family_frames[1:]):
            merged_weights_df = merged_weights_df.merge(
                family_frame[join_columns + [f"weight_{family}"]],
                on=join_columns,
                how="inner",
                validate="one_to_one",
            )

        expected_rows = [len(frame) for frame in per_family_frames]
        if len(set(expected_rows + [len(merged_weights_df)])) != 1:
            raise ValueError(
                "Best-family ensemble requires identical sample/ticker alignment across selected runs."
            )

        weight_columns = [f"weight_{family}" for family in family_labels]
        merged_weights_df["ensemble_weight"] = merged_weights_df[weight_columns].mean(axis=1)
        merged_weights_df["weight"] = merged_weights_df.groupby(
            ["evaluation_scope", "source_split", "sample_key"]
        )["ensemble_weight"].transform(lambda values: values / max(float(values.sum()), 1e-8))
        merged_weights_df["run_id"] = "ensemble_best_attention_bilstm"
        merged_weights_df["strategy_label"] = "best attention + best bilstm (50/50)"
        merged_weights_df["model_family"] = "ensemble"
        merged_weights_df["selected_run_ids"] = ",".join(str(run_id) for run_id in run_ids)
        merged_weights_df["selected_model_families"] = ",".join(family_labels)
        merged_weights_df["ticker_return"] = (
            merged_weights_df["future_price"] / merged_weights_df["current_price"].clip(lower=1e-8) - 1.0
        )

        ensemble_summary_df = self._summarize_ensemble_samples(merged_weights_df)
        if ensemble_summary_df.empty:
            raise ValueError("Best-family ensemble produced no summary rows.")
        ensemble_turnover = portfolio_turnover(merged_weights_df, strategy_columns=["run_id"])

        nav_base_date = pd.Timestamp(ensemble_summary_df["quarter_end_date"].min())
        ensemble_nav_df = self._build_rebased_curve(
            ensemble_summary_df,
            value_column="portfolio_growth",
            group_columns=["strategy_label"],
            label_column="strategy_label",
            base_date=nav_base_date,
        )
        summary = {
            "strategy_label": "best attention + best bilstm (50/50)",
            "attention_run_id": run_ids[0] if family_labels[0] == "attention" else run_ids[1],
            "bilstm_run_id": run_ids[0] if family_labels[0] == "bilstm" else run_ids[1],
            "portfolio_growth_mean": float(ensemble_summary_df["portfolio_growth"].mean()),
            "benchmark_growth_mean": float(ensemble_summary_df["benchmark_growth"].mean()),
            "growth_alpha_mean": float(ensemble_summary_df["growth_alpha"].mean()),
            "max_weight_mean": float(ensemble_summary_df["max_weight"].mean()),
            "effective_holdings_mean": float(ensemble_summary_df["effective_holdings"].mean()),
            "sample_count": int(len(ensemble_summary_df)),
            "cumulative_growth": float(ensemble_summary_df["portfolio_growth"].cumprod().iloc[-1]),
            "benchmark_cumulative_growth": float(
                ensemble_summary_df["benchmark_growth"].cumprod().iloc[-1]
            ),
        }
        summary["cumulative_alpha"] = (
            summary["cumulative_growth"] - summary["benchmark_cumulative_growth"]
        )
        summary.update(
            strategy_performance_row(
                ensemble_summary_df,
                risk_free_rate=self.risk_free_rate,
                turnover=ensemble_turnover["turnover"],
            )
        )
        return {
            "summary": summary,
            "allocations": merged_weights_df.sort_values(
                ["quarter_end_date", "source_split", "weight", "ticker"],
                ascending=[True, True, False, True],
            ).reset_index(drop=True),
            "growth": ensemble_summary_df,
            "nav": ensemble_nav_df,
        }

    def _summarize_ensemble_samples(self, ensemble_weights_df: pd.DataFrame) -> pd.DataFrame:
        summary_columns = [
            "evaluation_scope",
            "source_split",
            "sample_key",
            "time_range",
            "quarter_end_date",
            "future_quarter_end_date",
            "holding_end_date",
            "portfolio_growth",
            "benchmark_growth",
            "growth_alpha",
            "market_benchmark_growth",
            "max_weight",
            "effective_holdings",
            "ticker_count",
            "strategy_label",
            "run_id",
            "selected_run_ids",
            "selected_model_families",
            "model_family",
        ]
        if ensemble_weights_df.empty:
            return pd.DataFrame(columns=summary_columns)
        periods_df = summarize_holding_periods(ensemble_weights_df, self.SAMPLE_KEY_COLUMNS)
        meta_columns = [
            "time_range",
            "quarter_end_date",
            "future_quarter_end_date",
            "strategy_label",
            "run_id",
            "selected_run_ids",
            "selected_model_families",
            "model_family",
        ]
        meta_df = ensemble_weights_df.groupby(self.SAMPLE_KEY_COLUMNS, as_index=False, sort=True)[
            meta_columns
        ].first()
        summary_df = meta_df.merge(periods_df, on=self.SAMPLE_KEY_COLUMNS, how="left")
        summary_df["market_benchmark_growth"] = self._market_growth(summary_df)
        return (
            summary_df.loc[:, summary_columns]
            .sort_values(["quarter_end_date", "source_split"])
            .reset_index(drop=True)
        )

    def _make_output_paths(self, multirun_root: Path, scope: str) -> dict[str, Path]:
        return {
            "run_summary": multirun_root / f"portfolio_eval_run_summary_{scope}.csv",
            "sample_weights": multirun_root / f"portfolio_eval_sample_weights_{scope}.csv",
            "growth_by_quarter": multirun_root / f"portfolio_eval_top5_growth_by_quarter_{scope}.csv",
            "top5_allocations": multirun_root / f"portfolio_eval_top5_allocations_{scope}.csv",
            "top_holdings_prices": multirun_root
            / f"portfolio_eval_top5_top_holdings_prices_{scope}.csv",
            "best_family_ensemble_growth_by_quarter": multirun_root
            / f"portfolio_eval_best_family_ensemble_growth_by_quarter_{scope}.csv",
            "best_family_ensemble_allocations": multirun_root
            / f"portfolio_eval_best_family_ensemble_allocations_{scope}.csv",
            "growth_plot": multirun_root / f"portfolio_eval_growth_{scope}.png",
        }

    def _build_top_strategy_tables(
        self,
        weights_df: pd.DataFrame,
        sample_summary_df: pd.DataFrame,
        val_run_summary_df: pd.DataFrame,
        top_run_ids: list[int],
    ) -> dict[str, pd.DataFrame]:
        strategy_labels = val_run_summary_df[["run_id", "strategy_label"]]
        top_growth_df = (
            sample_summary_df.loc[sample_summary_df["run_id"].isin(top_run_ids)]
            .merge(strategy_labels, on="run_id", how="left")
            .sort_values(["run_id", "quarter_end_date", "source_split"])
            .reset_index(drop=True)
        )
        top_allocations_df = (
            weights_df.loc[weights_df["run_id"].isin(top_run_ids)]
            .merge(strategy_labels, on="run_id", how="left")
            .sort_values(
                ["run_id", "quarter_end_date", "source_split", "weight", "ticker"],
                ascending=[True, True, True, False, True],
            )
            .reset_index(drop=True)
        )
        top_prices_df = (
            top_allocations_df.groupby(["run_id", "quarter_end_date", "source_split"], group_keys=False)
            .head(self.top_holdings_per_quarter)
            .reset_index(drop=True)
        )
        return {
            "growth": top_growth_df,
            "allocations": top_allocations_df,
            "prices": top_prices_df,
        }

    def _build_nav_frames(self, sample_summary_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        date_keys = ["evaluation_scope", "source_split", "quarter_end_date", "time_range"]
        has_market = (
            "market_benchmark_growth" in sample_summary_df.columns
            and sample_summary_df["market_benchmark_growth"].notna().any()
        )
        benchmark_agg = {"benchmark_growth": ("benchmark_growth", "mean")}
        if "holding_end_date" in sample_summary_df.columns:
            benchmark_agg["holding_end_date"] = ("holding_end_date", "max")
        if has_market:
            benchmark_agg["market_benchmark_growth"] = ("market_benchmark_growth", "mean")
        benchmark_curve_df = (
            sample_summary_df.groupby(date_keys, as_index=False)
            .agg(**benchmark_agg)
            .sort_values(["quarter_end_date", "source_split"])
        )
        # NAV starts at 1.0 on the first rebalance date; each later point is the
        # NAV at the end of that holding period.
        base_date = pd.Timestamp(benchmark_curve_df["quarter_end_date"].min())
        benchmark_curve_df["strategy_label"] = "equal weight benchmark"
        benchmark_nav_df = self._build_rebased_curve(
            benchmark_curve_df,
            value_column="benchmark_growth",
            group_columns=["strategy_label"],
            label_column="strategy_label",
            base_date=base_date,
        )
        market_nav_df = pd.DataFrame()
        if has_market and benchmark_curve_df["market_benchmark_growth"].notna().all():
            market_curve_df = benchmark_curve_df.copy()
            market_curve_df["strategy_label"] = f"{self.market_benchmark_symbol} (buy and hold)"
            market_nav_df = self._build_rebased_curve(
                market_curve_df,
                value_column="market_benchmark_growth",
                group_columns=["strategy_label"],
                label_column="strategy_label",
                base_date=base_date,
            )

        strategy_keys = [
            "run_id",
            "risk_penalty",
            "concentration_penalty",
            "source_split",
            "quarter_end_date",
            "time_range",
        ]
        strategy_agg = {"portfolio_growth": ("portfolio_growth", "mean")}
        if "holding_end_date" in sample_summary_df.columns:
            strategy_agg["holding_end_date"] = ("holding_end_date", "max")
        strategy_curve_df = (
            sample_summary_df.groupby(strategy_keys, as_index=False)
            .agg(**strategy_agg)
            .sort_values(["run_id", "quarter_end_date", "source_split"])
        )
        strategy_curve_df["strategy_label"] = strategy_curve_df.apply(
            lambda row: (
                f"run {int(row['run_id'])} | "
                f"risk={row['risk_penalty']} | "
                f"conc={row['concentration_penalty']}"
            ),
            axis=1,
        )
        strategy_nav_df = self._build_rebased_curve(
            strategy_curve_df,
            value_column="portfolio_growth",
            group_columns=["run_id", "risk_penalty", "concentration_penalty"],
            label_column="strategy_label",
            base_date=base_date,
        )
        return {
            "strategy": strategy_nav_df,
            "benchmark": benchmark_nav_df,
            "market": market_nav_df,
            "base_date": base_date,
        }

    def _build_rebased_curve(
        self,
        curve_df: pd.DataFrame,
        value_column: str,
        group_columns: list[str],
        label_column: str,
        base_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Compound per-period growth into a NAV curve.

        ``nav_date`` is where each NAV value belongs on a time axis: the base
        date for the starting 1.0, then each period's ``holding_end_date`` (or its
        rebalance date when that column is absent).
        """
        rows: list[dict[str, Any]] = []
        for _, group in curve_df.groupby(group_columns, sort=False):
            group = group.sort_values(["quarter_end_date", "source_split"]).reset_index(drop=True)
            label_value = group[label_column].iloc[0]
            base_row = {column: group[column].iloc[0] for column in group_columns}
            base_row[label_column] = label_value
            base_row["quarter_end_date"] = base_date
            base_row["nav_date"] = base_date
            base_row["source_split"] = "base"
            base_row["rebased_nav"] = 1.0
            rows.append(base_row)

            nav = 1.0
            for row in group.itertuples(index=False):
                nav *= float(getattr(row, value_column))
                row_dict = row._asdict()
                row_dict["rebased_nav"] = nav
                holding_end_date = row_dict.get("holding_end_date")
                row_dict["nav_date"] = pd.Timestamp(
                    row_dict["quarter_end_date"]
                    if holding_end_date is None or pd.isna(holding_end_date)
                    else holding_end_date
                )
                row_dict[label_column] = label_value
                rows.append(row_dict)
        return pd.DataFrame(rows)

    def _plot_validation_heatmaps(self, run_summary_df: pd.DataFrame, output_path: Path) -> None:
        if run_summary_df.empty:
            return

        grouped_frames = []
        if "model_family" in run_summary_df.columns:
            for model_family, family_df in run_summary_df.groupby("model_family", dropna=False):
                grouped_frames.append((str(model_family), family_df))
        else:
            grouped_frames.append(("all_models", run_summary_df))

        fig, axes = plt.subplots(len(grouped_frames), 2, figsize=(16, 6 * len(grouped_frames)))
        if len(grouped_frames) == 1:
            axes = np.array([axes])

        for row_idx, (model_family, family_df) in enumerate(grouped_frames):
            alpha_heatmap = (
                family_df.pivot_table(
                    index="risk_penalty",
                    columns="concentration_penalty",
                    values="growth_alpha_mean",
                    aggfunc="mean",
                )
                .sort_index()
                .sort_index(axis=1)
            )
            holdings_heatmap = (
                family_df.pivot_table(
                    index="risk_penalty",
                    columns="concentration_penalty",
                    values="effective_holdings_mean",
                    aggfunc="mean",
                )
                .sort_index()
                .sort_index(axis=1)
            )

            for col_idx, (matrix, title) in enumerate(
                [
                    (alpha_heatmap, f"Validation Growth Alpha ({model_family})"),
                    (holdings_heatmap, f"Validation Effective Holdings ({model_family})"),
                ]
            ):
                ax = axes[row_idx, col_idx]
                if matrix.empty:
                    ax.set_axis_off()
                    continue
                image = ax.imshow(matrix.values, aspect="auto", cmap="viridis")
                ax.set_title(title)
                ax.set_xlabel("concentration_penalty")
                ax.set_ylabel("risk_penalty")
                ax.set_xticks(range(len(matrix.columns)))
                ax.set_xticklabels([str(column) for column in matrix.columns])
                ax.set_yticks(range(len(matrix.index)))
                ax.set_yticklabels([str(index) for index in matrix.index])
                for heat_row_idx in range(matrix.shape[0]):
                    for heat_col_idx in range(matrix.shape[1]):
                        ax.text(
                            heat_col_idx,
                            heat_row_idx,
                            f"{matrix.iloc[heat_row_idx, heat_col_idx]:.3f}",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=9,
                        )
                fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        if self.write_outputs:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_scope_growth(
        self,
        scope: str,
        nav_frames: dict[str, pd.DataFrame],
        top_run_ids: list[int],
        output_path: Path,
        ensemble_nav_df: pd.DataFrame | None = None,
    ) -> None:
        strategy_nav_df = nav_frames["strategy"]
        benchmark_nav_df = nav_frames["benchmark"]
        base_date = nav_frames["base_date"]

        fig, axes = plt.subplots(2, 1, figsize=(18, 12), sharex=True)
        market_nav_df = nav_frames.get("market", pd.DataFrame())
        actual_dates = sorted(
            pd.to_datetime(strategy_nav_df["nav_date"].dropna().unique()).tolist()
        )
        tick_dates = [base_date] + actual_dates
        tick_positions, tick_labels = self._quarter_tick_labels(tick_dates)
        if len(tick_positions) > 24:
            step = int(np.ceil(len(tick_positions) / 24))
            tick_positions, tick_labels = tick_positions[::step], tick_labels[::step]

        for run_id, group in strategy_nav_df.groupby("run_id"):
            label = group["strategy_label"].iloc[0]
            axes[0].plot(
                group["nav_date"],
                group["rebased_nav"],
                marker="o",
                linewidth=1.4,
                alpha=0.85,
                label=label,
            )
        axes[0].plot(
            benchmark_nav_df["nav_date"],
            benchmark_nav_df["rebased_nav"],
            color="black",
            linewidth=2.5,
            linestyle="--",
            marker="o",
            label="equal weight benchmark",
        )
        if market_nav_df is not None and not market_nav_df.empty:
            axes[0].plot(
                market_nav_df["nav_date"],
                market_nav_df["rebased_nav"],
                color="#7f7f7f",
                linewidth=2.5,
                linestyle=":",
                label=market_nav_df["strategy_label"].iloc[0],
            )
        axes[0].set_title(f"Rebased Cumulative NAV: {scope.upper()} Replay")
        axes[0].set_ylabel("NAV")
        axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)

        top_strategy_nav_df = strategy_nav_df.loc[strategy_nav_df["run_id"].isin(top_run_ids)]
        for run_id, group in top_strategy_nav_df.groupby("run_id"):
            label = group["strategy_label"].iloc[0]
            axes[1].plot(
                group["nav_date"],
                group["rebased_nav"],
                marker="o",
                linewidth=2,
                label=label,
            )
        if ensemble_nav_df is not None and not ensemble_nav_df.empty:
            ensemble_label = ensemble_nav_df["strategy_label"].iloc[0]
            for ax in axes:
                ax.plot(
                    ensemble_nav_df["nav_date"],
                    ensemble_nav_df["rebased_nav"],
                    color="#d62728",
                    linewidth=2.5,
                    linestyle="-.",
                    marker="o",
                    label=ensemble_label,
                )
        axes[1].plot(
            benchmark_nav_df["nav_date"],
            benchmark_nav_df["rebased_nav"],
            color="black",
            linewidth=2.5,
            linestyle="--",
            marker="o",
            label="equal weight benchmark",
        )
        if market_nav_df is not None and not market_nav_df.empty:
            axes[1].plot(
                market_nav_df["nav_date"],
                market_nav_df["rebased_nav"],
                color="#7f7f7f",
                linewidth=2.5,
                linestyle=":",
                label=market_nav_df["strategy_label"].iloc[0],
            )
        axes[1].set_title(f"Top {self.top_strategy_count} Rebased NAV: {scope.upper()} Replay")
        axes[1].set_ylabel("NAV")
        axes[1].set_xlabel("Date")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)

        for ax in axes:
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        plt.tight_layout()
        if self.write_outputs:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _quarter_tick_labels(self, dates: list[pd.Timestamp]) -> tuple[list[pd.Timestamp], list[str]]:
        ordered = sorted(pd.to_datetime(pd.Series(dates).dropna().unique()).tolist())
        return ordered, [pd.Timestamp(value).strftime("%Y-%m-%d") for value in ordered]
