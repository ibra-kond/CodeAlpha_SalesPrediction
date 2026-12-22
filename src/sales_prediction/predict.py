"""Inference. The API, the application and the reports all go through this module."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import BUDGET_UNIT, CAUSAL_NOTE, CHANNELS, UNIT, UNIT_NOTE, model_dir
from .data import SchemaError, clean_record, validate_frame
from .messages import message
from .optimizer import Limits, check_request, optimise

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
COLUMNS = list(CHANNELS)


class ModelUnavailableError(RuntimeError):
    """The model files are missing or damaged."""


@dataclass(frozen=True)
class Prediction:
    """Sales forecast with its 80 % interval, in thousand units."""

    estimate: float
    lower: float
    upper: float
    unit: str = UNIT
    model_version: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Allocation:
    """Recommended budget next to the current one.

    `gain_low` and `gain_high` give a 95 % bootstrap interval of the expected difference.
    `clear_gain` is true only when this whole interval is above zero.
    """

    current: dict[str, float]
    recommended: dict[str, float]
    total_budget: float
    current_forecast: Prediction
    recommended_forecast: Prediction
    gain: float
    gain_low: float
    gain_high: float
    clear_gain: bool
    note: str = CAUSAL_NOTE

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Factor:
    """Effect of one budget compared with the median market, and of 1 more unit of budget."""

    channel: str
    value: float
    reference: float
    effect: float
    next_unit: float


def point_predict(model, X: pd.DataFrame) -> np.ndarray:
    """Model output; sales cannot be negative."""
    return np.maximum(np.asarray(model.predict(X[COLUMNS]), float), 0.0)


def mahalanobis(X: pd.DataFrame, centre: list[float], precision: list[list[float]]) -> np.ndarray:
    """Distance to the average market, taking the correlation between channels into account."""
    delta = X[COLUMNS].to_numpy(float) - np.asarray(centre)
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, np.asarray(precision), delta))


def domain_warnings(record: dict, domain: dict, lang: str = "en") -> list[str]:
    """Explain why a valid record is outside what the model has seen in training."""
    messages = []
    for channel, (low, high) in domain["ranges"].items():
        value = record[channel]
        if not low <= value <= high:
            messages.append(message("range", lang, column=channel, value=value, low=low, high=high))
    distance = mahalanobis(pd.DataFrame([record]), domain["centre"], domain["precision"])[0]
    if not messages and distance > domain["max_distance"]:
        messages.append(message("isolated", lang))
    return messages


class Predictor:
    """A trained model with its interval, validity domain and metadata."""

    def __init__(self, artifact: dict, metadata: dict):
        self.model = artifact["model"]
        self.bootstrap_models = artifact["bootstrap_models"]
        self.metadata = metadata

    @classmethod
    def load(cls, directory: Path | None = None) -> Predictor:
        directory = Path(directory or model_dir())
        model_path, meta_path = directory / MODEL_FILE, directory / METADATA_FILE
        if not model_path.is_file() or not meta_path.is_file():
            raise ModelUnavailableError(f"No trained model in {directory}. Run `make train`.")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        content = model_path.read_bytes()
        # joblib executes code when loading: refuse a file that is not the one we trained.
        if hashlib.sha256(content).hexdigest() != metadata["model_sha256"]:
            raise ModelUnavailableError(f"{model_path.name} does not match its metadata.")
        if metadata["versions"]["scikit-learn"] != sklearn.__version__:
            logger.warning(
                "Model trained with scikit-learn %s, running %s: retrain or reinstall.",
                metadata["versions"]["scikit-learn"],
                sklearn.__version__,
            )
        return cls(joblib.load(model_path), metadata)

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @property
    def ranges(self) -> dict[str, tuple[float, float]]:
        """Observed budget range per channel."""
        return {c: tuple(v) for c, v in self.metadata["domain"]["ranges"].items()}

    def predict_clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Forecasts and intervals for rows that already passed validation."""
        pred = point_predict(self.model, frame)
        half = self.metadata["interval"]["half_width"]
        return pd.DataFrame(
            {"estimate": pred, "lower": np.maximum(pred - half, 0.0), "upper": pred + half},
            index=frame.index,
        )

    def _clean(self, record: dict, lang: str = "en") -> dict:
        clean, errors = clean_record(record, require_target=False, lang=lang)
        if errors:
            raise SchemaError("; ".join(errors))
        return clean

    def predict_one(self, record: dict, lang: str = "en") -> Prediction:
        """Forecast one market. Raises SchemaError when the record is invalid."""
        clean = self._clean(record, lang)
        row = self.predict_clean(pd.DataFrame([clean])).iloc[0]
        return Prediction(
            estimate=float(row["estimate"]),
            lower=float(row["lower"]),
            upper=float(row["upper"]),
            model_version=self.version,
            warnings=domain_warnings(clean, self.metadata["domain"], lang),
        )

    def predict_table(self, raw: pd.DataFrame, lang: str = "en") -> pd.DataFrame:
        """Forecast a table. Invalid rows get an `error` message instead of a value."""
        clean, errors = validate_frame(raw, require_target=False, lang=lang)
        out = raw.copy()
        for column in ("estimate", "lower", "upper"):
            out[column] = np.nan
        out["warnings"], out["error"] = "", ""
        if not clean.empty:
            result = self.predict_clean(clean)
            out.loc[clean.index, ["estimate", "lower", "upper"]] = result.round(3)
            out.loc[clean.index, "warnings"] = [
                " ".join(domain_warnings(r, self.metadata["domain"], lang))
                for r in clean.to_dict("records")
            ]
        for index, problems in errors.items():
            out.loc[index, "error"] = "; ".join(problems)
        return out

    def explain(self, record: dict) -> list[Factor]:
        """Compare each budget with the median one, and add one unit of budget to it."""
        clean = self._clean(record)
        reference = self.metadata["reference_market"]
        rows = [clean]
        rows += [clean | {c: reference[c]} for c in CHANNELS]
        rows += [clean | {c: clean[c] + 1} for c in CHANNELS]
        pred = point_predict(self.model, pd.DataFrame(rows))
        n = len(CHANNELS)
        factors = [
            Factor(
                channel=c,
                value=clean[c],
                reference=reference[c],
                effect=float(pred[0] - pred[1 + i]),
                next_unit=float(pred[1 + n + i] - pred[0]),
            )
            for i, c in enumerate(CHANNELS)
        ]
        return sorted(factors, key=lambda f: -abs(f.effect))

    def optimise_budget(
        self,
        current: dict,
        total: float | None = None,
        limits: Limits | None = None,
        lang: str = "en",
    ) -> Allocation:
        """Best allocation of `total` (default: the current total) inside `limits`."""
        clean = self._clean(current, lang)
        total = float(sum(clean.values()) if total is None else total)
        limits = {**self.ranges, **(limits or {})}
        check_request(total, limits, self.ranges, lang)
        best = optimise(lambda X: point_predict(self.model, X), total, limits)
        pair = pd.DataFrame([clean, best])
        # Uncertainty of the difference: same comparison with models refitted on resampled data.
        replicas = np.array([point_predict(m, pair) for m in self.bootstrap_models])
        low, high = np.quantile(replicas[:, 1] - replicas[:, 0], [0.025, 0.975])
        before, after = self.predict_one(clean, lang), self.predict_one(best, lang)
        return Allocation(
            current=clean,
            recommended=best,
            total_budget=total,
            current_forecast=before,
            recommended_forecast=after,
            gain=after.estimate - before.estimate,
            gain_low=float(low),
            gain_high=float(high),
            clear_gain=bool(low > 0),
        )

    def response_curves(self, record: dict | None = None, points: int = 41) -> pd.DataFrame:
        """Forecast when one budget varies over its observed range, the others being fixed."""
        base = self._clean(record) if record else self.metadata["reference_market"]
        parts = []
        for channel, (low, high) in self.ranges.items():
            budget = np.linspace(low, high, points)
            X = pd.DataFrame([base] * points).assign(**{channel: budget})
            replicas = np.array([point_predict(m, X) for m in self.bootstrap_models])
            band = np.quantile(replicas, [0.025, 0.975], axis=0)
            parts.append(
                pd.DataFrame(
                    {
                        "channel": channel,
                        "budget": budget,
                        "sales": point_predict(self.model, X),
                        "low": band[0],
                        "high": band[1],
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)

    def info(self) -> dict:
        """Public description of the model: metrics, date and validity domain."""
        meta = self.metadata
        rows = len(meta["training_row_hashes"])
        return {
            "model_version": meta["model_version"],
            "model_name": meta["model_name"],
            "trained_at": meta["trained_at"],
            "unit": UNIT,
            "budget_unit": BUDGET_UNIT,
            "unit_note": UNIT_NOTE,
            "interval_level": meta["interval"]["level"],
            "test_metrics": meta["test_metrics"],
            "validity_domain": meta["domain"]["ranges"],
            "limits": f"Educational model trained on {rows} markets. {CAUSAL_NOTE}",
        }
