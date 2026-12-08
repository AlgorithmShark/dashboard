"""Loader, validator, inferensi, dan evaluator untuk model Scikit-learn (.joblib) hasil training sendiri."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    ALERT_CLASSES,
    FEATURE_COLUMNS,
    MODEL_ARTIFACT_PATH,
    MODEL_META_PATH,
    MODELS_DIR,
    TARGET_COLUMN,
)

CLASS_IDS = [0, 1, 2, 3]

TEXT_LABEL_MAP = {
    "aman": 0,
    "normal": 0,
    "safe": 0,
    "0": 0,
    "waspada": 1,
    "warning": 1,
    "caution": 1,
    "1": 1,
    "siaga": 2,
    "alert": 2,
    "standby": 2,
    "2": 2,
    "bahaya": 3,
    "danger": 3,
    "kebakaran": 3,
    "fire": 3,
    "3": 3,
}

COLUMN_ALIASES = {
    "temperature_c": ["temperature_c", "temperature", "temp", "temp_c", "suhu", "suhu_c", "t"],
    "humidity_pct": ["humidity_pct", "humidity", "hum", "hum_pct", "kelembapan", "kelembaban", "h"],
    "gas_adc": ["gas_adc", "gas", "mq2", "mq2_adc", "adc", "asap", "smoke", "g"],
    "label": ["label", "class", "kelas", "target", "status", "y"],
}


@dataclass
class PredictionResult:
    class_id: int
    label: str
    confidence: float
    probabilities: Dict[str, float]
    pred_command: str
    algorithm: str
    model_filename: str


def normalize_class_id(raw_value: Any) -> Optional[int]:
    """Memetakan output kelas dari model (int 0..3 atau string Aman/Waspada/Siaga/Bahaya) ke ID 0..3."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return None
    key = str(raw_value).strip().lower()
    if key in TEXT_LABEL_MAP:
        return TEXT_LABEL_MAP[key]
    try:
        num = int(float(key))
        return num if num in ALERT_CLASSES else None
    except ValueError:
        return None


def _resolve_feature_mapping(model: Any, declared_features: Optional[List[str]] = None) -> Optional[List[str]]:
    """Mendeteksi nama kolom fitur yang diharapkan oleh model (.feature_names_in_ atau metadata)."""
    names = declared_features
    if names is None and hasattr(model, "feature_names_in_"):
        names = [str(c) for c in getattr(model, "feature_names_in_")]
    return names if names and len(names) == 3 else None


def _build_input_for_model(
    model: Any,
    temperature_c: float,
    humidity_pct: float,
    gas_adc: float,
    *,
    scaler: Any = None,
    feature_names: Optional[List[str]] = None,
) -> Any:
    """Menyusun input DataFrame/ndarray agar kompatibel dengan nama kolom atau urutan fitur model user."""
    values_by_canonical = {
        "temperature_c": float(temperature_c),
        "humidity_pct": float(humidity_pct),
        "gas_adc": float(gas_adc),
    }

    cols = _resolve_feature_mapping(scaler if scaler is not None else model, feature_names)
    if cols is not None:
        ordered_vals: List[float] = []
        matched_all = True
        for col_name in cols:
            lower = col_name.strip().lower()
            found_val: Optional[float] = None
            for canonical, aliases in COLUMN_ALIASES.items():
                if canonical == TARGET_COLUMN:
                    continue
                if lower in aliases:
                    found_val = values_by_canonical[canonical]
                    break
            if found_val is None:
                matched_all = False
                break
            ordered_vals.append(found_val)

        if matched_all and len(ordered_vals) == 3:
            X = pd.DataFrame([ordered_vals], columns=cols)
        else:
            X = pd.DataFrame(
                [[values_by_canonical["temperature_c"], values_by_canonical["humidity_pct"], values_by_canonical["gas_adc"]]],
                columns=cols,
            )
    else:
        X = np.array(
            [[values_by_canonical["temperature_c"], values_by_canonical["humidity_pct"], values_by_canonical["gas_adc"]]],
            dtype=float,
        )

    if scaler is not None and hasattr(scaler, "transform"):
        X_scaled = scaler.transform(X)
        if hasattr(model, "feature_names_in_"):
            model_cols = [str(c) for c in getattr(model, "feature_names_in_")]
            if len(model_cols) == X_scaled.shape[1]:
                return pd.DataFrame(X_scaled, columns=model_cols)
        return X_scaled
    return X


def _extract_loaded_artifact(loaded: Any, filename: str) -> Dict[str, Any]:
    """Mendukung file .joblib berupa estimator langsung, Pipeline, atau dict {'model', 'scaler', 'label_encoder', 'features'}."""
    scaler = None
    label_encoder = None
    declared_features = None
    extra_meta: Dict[str, Any] = {}

    if isinstance(loaded, dict):
        model = loaded.get("model") or loaded.get("estimator") or loaded.get("classifier") or loaded.get("clf")
        if model is None or not hasattr(model, "predict"):
            raise ValueError(
                "Dictionary .joblib harus memiliki key 'model' (atau 'estimator'/'classifier') yang mendukung .predict()."
            )
        scaler = loaded.get("scaler")
        label_encoder = loaded.get("label_encoder") or loaded.get("le")
        declared_features = loaded.get("features") or loaded.get("feature_names")
        if isinstance(loaded.get("meta"), dict):
            extra_meta = dict(loaded["meta"])
    elif hasattr(loaded, "predict"):
        model = loaded
    else:
        raise ValueError("File .joblib tidak berisi estimator atau Pipeline Scikit-learn yang memiliki method .predict().")

    # Uji inferensi 1 baris untuk memastikan model kompatibel dengan 3 fitur sensor
    probe_X = _build_input_for_model(model, 28.0, 70.0, 400.0, scaler=scaler, feature_names=declared_features)
    raw_pred = model.predict(probe_X)[0]
    if label_encoder is not None and hasattr(label_encoder, "inverse_transform"):
        raw_pred = label_encoder.inverse_transform([raw_pred])[0]

    mapped_probe = normalize_class_id(raw_pred)
    if mapped_probe is None:
        raise ValueError(
            f"Output prediksi model ({raw_pred!r}) tidak dapat dipetakan ke kelas 0-3 (Aman/Waspada/Siaga/Bahaya)."
        )

    detected_features = _resolve_feature_mapping(scaler if scaler is not None else model, declared_features) or list(FEATURE_COLUMNS)

    raw_classes = list(getattr(model, "classes_", CLASS_IDS))
    if label_encoder is not None and hasattr(label_encoder, "inverse_transform"):
        try:
            raw_classes = list(label_encoder.inverse_transform(raw_classes))
        except Exception:
            pass
    mapped_classes = sorted({c for c in (normalize_class_id(v) for v in raw_classes) if c is not None}) or list(CLASS_IDS)

    meta: Dict[str, Any] = {
        "loaded_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "filename": filename,
        "algorithm": type(model).__name__,
        "has_proba": hasattr(model, "predict_proba"),
        "has_scaler": scaler is not None,
        "has_label_encoder": label_encoder is not None,
        "feature_names": detected_features,
        "classes": mapped_classes,
        "class_names": [ALERT_CLASSES[c].name for c in mapped_classes],
        "evaluation": extra_meta.get("evaluation") or extra_meta.get("metrics") or None,
        "confusion_matrix": extra_meta.get("confusion_matrix") or [],
        "classification_report": extra_meta.get("classification_report") or {},
        "feature_importances": _extract_native_importances(model, detected_features),
    }

    return {
        "model": model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": declared_features,
        "meta": meta,
    }


def _extract_native_importances(model: Any, feature_names: List[str]) -> Dict[str, float]:
    estimator = model
    if hasattr(model, "steps") and model.steps:
        estimator = model.steps[-1][1]
    if hasattr(estimator, "feature_importances_"):
        arr = np.asarray(estimator.feature_importances_, dtype=float)
        total = float(arr.sum())
        if total > 0 and len(arr) == len(feature_names):
            return {name: round(float(val / total), 4) for name, val in zip(feature_names, arr)}
    return {}


def list_available_joblib_files(models_dir: Path = MODELS_DIR) -> List[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    return sorted(models_dir.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)


def _load_sidecar_meta(meta_path: Path = MODEL_META_PATH) -> Dict[str, Any]:
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_sidecar_meta(meta: Dict[str, Any], meta_path: Path = MODEL_META_PATH) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_joblib_from_path(path: Path) -> Dict[str, Any]:
    """Memuat model .joblib dari path lokal dan menggabungkan metadata evaluasi bila tersedia."""
    loaded = joblib.load(path)
    bundle = _extract_loaded_artifact(loaded, path.name)

    sidecar = _load_sidecar_meta()
    if sidecar.get("filename") == path.name:
        for key in ("evaluation", "confusion_matrix", "classification_report", "eval_dataset_name", "eval_rows"):
            if sidecar.get(key) and not bundle["meta"].get(key):
                bundle["meta"][key] = sidecar[key]
    return bundle


def load_active_model(models_dir: Path = MODELS_DIR) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Mencari dan memuat model .joblib aktif dari folder models/ (tanpa membuat model dummy)."""
    candidates: List[Path] = []
    if MODEL_ARTIFACT_PATH.exists():
        candidates.append(MODEL_ARTIFACT_PATH)
    for p in list_available_joblib_files(models_dir):
        if p not in candidates:
            candidates.append(p)

    if not candidates:
        return None, None

    last_err: Optional[str] = None
    for candidate in candidates:
        try:
            return load_joblib_from_path(candidate), None
        except Exception as exc:
            last_err = f"Gagal memuat {candidate.name}: {exc}"
    return None, last_err


def save_uploaded_joblib(file_obj: BinaryIO, original_name: str, save_path: Path = MODEL_ARTIFACT_PATH) -> Dict[str, Any]:
    """Memvalidasi file .joblib unggahan user, menyimpannya ke models/, dan mengaktifkan bundle."""
    raw_bytes = file_obj.read()
    tmp_path = MODELS_DIR / f".tmp_{Path(original_name).name}"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path.write_bytes(raw_bytes)
    try:
        loaded = joblib.load(tmp_path)
        bundle = _extract_loaded_artifact(loaded, Path(original_name).name)
        shutil.move(str(tmp_path), str(save_path))
        bundle["meta"]["stored_path"] = str(save_path)
        _save_sidecar_meta(bundle["meta"])
        return bundle
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def activate_existing_joblib(path: Path, active_path: Path = MODEL_ARTIFACT_PATH) -> Dict[str, Any]:
    """Mengaktifkan salah satu file .joblib yang sudah ada di folder models/."""
    bundle = load_joblib_from_path(path)
    if path.resolve() != active_path.resolve():
        shutil.copy2(str(path), str(active_path))
    bundle["meta"]["stored_path"] = str(active_path)
    _save_sidecar_meta(bundle["meta"])
    return bundle


def predict_sample(
    bundle: Dict[str, Any],
    temperature_c: float,
    humidity_pct: float,
    gas_adc: float,
) -> PredictionResult:
    """Menjalankan inferensi live dari model .joblib milik user."""
    model = bundle["model"]
    scaler = bundle.get("scaler")
    label_encoder = bundle.get("label_encoder")
    declared_features = bundle.get("feature_names")
    meta = bundle.get("meta", {})

    X = _build_input_for_model(
        model,
        temperature_c,
        humidity_pct,
        gas_adc,
        scaler=scaler,
        feature_names=declared_features,
    )

    raw_pred = model.predict(X)[0]
    if label_encoder is not None and hasattr(label_encoder, "inverse_transform"):
        raw_pred = label_encoder.inverse_transform([raw_pred])[0]

    pred_cls = normalize_class_id(raw_pred)
    if pred_cls is None:
        raise ValueError(f"Kelas prediksi tidak dikenal: {raw_pred!r}")

    probabilities: Dict[str, float] = {ALERT_CLASSES[c].name: 0.0 for c in CLASS_IDS}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        raw_classes = list(getattr(model, "classes_", CLASS_IDS))
        if label_encoder is not None and hasattr(label_encoder, "inverse_transform"):
            try:
                raw_classes = list(label_encoder.inverse_transform(raw_classes))
            except Exception:
                pass
        for raw_c, p in zip(raw_classes, probs):
            cid = normalize_class_id(raw_c)
            if cid is not None:
                probabilities[ALERT_CLASSES[cid].name] = round(float(p), 4)
        confidence = float(probabilities.get(ALERT_CLASSES[pred_cls].name, float(np.max(probs))))
    else:
        probabilities[ALERT_CLASSES[pred_cls].name] = 1.0
        confidence = 1.0

    spec = ALERT_CLASSES[pred_cls]
    return PredictionResult(
        class_id=pred_cls,
        label=spec.name,
        confidence=round(confidence, 4),
        probabilities=probabilities,
        pred_command=spec.pred_command,
        algorithm=str(meta.get("algorithm", type(model).__name__)),
        model_filename=str(meta.get("filename", MODEL_ARTIFACT_PATH.name)),
    )


def evaluate_model_on_csv(bundle: Dict[str, Any], df: pd.DataFrame, dataset_name: str = "test.csv") -> Dict[str, Any]:
    """Mengevaluasi model .joblib aktif pada CSV uji (tanpa melatih ulang) untuk metrik Section E."""
    lower_lookup = {col.strip().lower(): col for col in df.columns}
    rename_map: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_lookup:
                rename_map[lower_lookup[alias]] = canonical
                break
    work = df.rename(columns=rename_map)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(
            f"Kolom wajib CSV uji tidak ditemukan: {', '.join(missing)}. "
            "Sediakan kolom temperature_c, humidity_pct, gas_adc, dan label."
        )

    work = work[required].copy()
    for col in FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work[TARGET_COLUMN] = work[TARGET_COLUMN].map(normalize_class_id)
    work = work.dropna(subset=required).reset_index(drop=True)
    if work.empty:
        raise ValueError("Tidak ada baris valid yang dapat dievaluasi dari CSV uji.")

    y_true = work[TARGET_COLUMN].astype(int).tolist()
    y_pred: List[int] = []
    for row in work.itertuples(index=False):
        res = predict_sample(bundle, float(row.temperature_c), float(row.humidity_pct), float(row.gas_adc))
        y_pred.append(res.class_id)

    labels_present = sorted(set(y_true) | set(y_pred))
    labels_present = [c for c in CLASS_IDS if c in labels_present]

    eval_metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels_present).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_present,
        target_names=[ALERT_CLASSES[c].name for c in labels_present],
        output_dict=True,
        zero_division=0,
    )

    bundle["meta"]["evaluation"] = eval_metrics
    bundle["meta"]["confusion_matrix"] = cm
    bundle["meta"]["classification_report"] = report
    bundle["meta"]["class_names"] = [ALERT_CLASSES[c].name for c in labels_present]
    bundle["meta"]["eval_dataset_name"] = dataset_name
    bundle["meta"]["eval_rows"] = int(len(work))
    _save_sidecar_meta(bundle["meta"])
    return bundle
