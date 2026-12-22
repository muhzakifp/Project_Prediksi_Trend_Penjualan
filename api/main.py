"""
REST API Prediksi Tren Penjualan Toko Ritel (FastAPI)
Mata Kuliah: Kecerdasan Buatan (CBL-1) - Kelompok 1
D4 Teknologi Rekayasa Perangkat Lunak - Politeknik Negeri Cilacap

Menyediakan layanan inferensi untuk:
- Regresi: Memprediksi jumlah unit terjual (Units_Sold) & estimasi pendapatan (Revenue).
- Klasifikasi: Memprediksi kelas permintaan (Low, Medium, High) beserta probabilitasnya.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional
import logging

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("prediksi_penjualan_api")

# Resolve direktori models secara dinamis (aman dijalankan dari root maupun folder api/)
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REGRESSION_MODEL_PATH = MODELS_DIR / "model_regresi_penjualan.joblib"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "model_klasifikasi_permintaan.joblib"

# Urutan fitur input wajib sama dengan saat training (Anti Data Leakage: tanpa Revenue & Profit)
FEATURE_COLUMNS = [
    "Month",
    "Day_of_Week",
    "Is_Weekend",
    "Quarter",
    "Unit_Price",
    "Category",
    "Product_Name",
    "Province",
]

models_store: Dict[str, Optional[Any]] = {
    "regression": None,
    "classification": None,
}


def load_models() -> None:
    """Memuat artefak pipeline regresi dan klasifikasi (.joblib) ke memori."""
    if REGRESSION_MODEL_PATH.exists():
        models_store["regression"] = joblib.load(REGRESSION_MODEL_PATH)
        logger.info("Model regresi berhasil dimuat dari %s", REGRESSION_MODEL_PATH)
    else:
        models_store["regression"] = None
        logger.warning(
            "Model regresi tidak ditemukan di %s. Jalankan notebook terlebih dahulu.",
            REGRESSION_MODEL_PATH,
        )

    if CLASSIFICATION_MODEL_PATH.exists():
        models_store["classification"] = joblib.load(CLASSIFICATION_MODEL_PATH)
        logger.info("Model klasifikasi berhasil dimuat dari %s", CLASSIFICATION_MODEL_PATH)
    else:
        models_store["classification"] = None
        logger.warning(
            "Model klasifikasi tidak ditemukan di %s. Jalankan notebook terlebih dahulu.",
            CLASSIFICATION_MODEL_PATH,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    models_store["regression"] = None
    models_store["classification"] = None


app = FastAPI(
    title="API Prediksi Tren Penjualan Toko Ritel",
    description=(
        "Layanan REST API Supervised Learning (Regresi & Klasifikasi) untuk memprediksi "
        "jumlah unit terjual, estimasi pendapatan, dan tingkat permintaan produk ritel.\n\n"
        "**Kelompok 1 — Kecerdasan Buatan (CBL-1) — D4 TRPL Politeknik Negeri Cilacap**"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionInput(BaseModel):
    """Skema input fitur transaksi untuk prediksi regresi maupun klasifikasi."""

    Month: int = Field(..., ge=1, le=12, description="Bulan transaksi (1–12)")
    Day_of_Week: int = Field(
        ..., ge=0, le=6, description="Hari dalam seminggu (0=Senin s.d. 6=Minggu)"
    )
    Is_Weekend: int = Field(
        ..., ge=0, le=1, description="Indikator akhir pekan (0=Hari kerja, 1=Akhir pekan)"
    )
    Quarter: int = Field(..., ge=1, le=4, description="Kuartal dalam setahun (1–4)")
    Unit_Price: float = Field(..., gt=0, description="Harga jual per unit (Rupiah)")
    Category: str = Field(..., min_length=1, description="Kategori produk")
    Product_Name: str = Field(..., min_length=1, description="Nama produk")
    Province: str = Field(..., min_length=1, description="Provinsi lokasi toko")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Month": 12,
                "Day_of_Week": 5,
                "Is_Weekend": 1,
                "Quarter": 4,
                "Unit_Price": 5000,
                "Category": "Snacks",
                "Product_Name": "Nabati Wafer",
                "Province": "Jawa Tengah",
            }
        }
    )


class RegressionResponse(BaseModel):
    predicted_units_sold: int = Field(..., description="Prediksi jumlah unit terjual (dibulatkan)")
    predicted_units_sold_raw: float = Field(..., description="Prediksi mentah jumlah unit terjual")
    estimated_revenue: float = Field(
        ..., description="Estimasi total pendapatan (predicted_units_sold × Unit_Price)"
    )


class ClassificationResponse(BaseModel):
    demand_level: str = Field(..., description="Kelas tingkat permintaan (Low, Medium, High)")
    probabilities: Dict[str, float] = Field(
        ..., description="Probabilitas untuk masing-masing kelas permintaan"
    )


class CombinedPredictionResponse(BaseModel):
    predicted_units_sold: int
    estimated_revenue: float
    demand_level: str
    probabilities: Dict[str, float]


def _to_dataframe(payload: PredictionInput) -> pd.DataFrame:
    """Mengubah payload JSON menjadi DataFrame 1 baris sesuai urutan kolom training."""
    data = {
        "Month": payload.Month,
        "Day_of_Week": payload.Day_of_Week,
        "Is_Weekend": payload.Is_Weekend,
        "Quarter": payload.Quarter,
        "Unit_Price": payload.Unit_Price,
        "Category": payload.Category.strip(),
        "Product_Name": payload.Product_Name.strip(),
        "Province": payload.Province.strip(),
    }
    return pd.DataFrame([data], columns=FEATURE_COLUMNS)


@app.get("/", tags=["Health Check"])
def health_check() -> Dict[str, Any]:
    """Health check untuk memastikan layanan API dan model aktif."""
    return {
        "status": "active",
        "service": "API Prediksi Tren Penjualan Toko Ritel",
        "models_loaded": {
            "regression": models_store["regression"] is not None,
            "classification": models_store["classification"] is not None,
        },
        "endpoints": {
            "docs": "/docs",
            "regression": "POST /predict/regression",
            "classification": "POST /predict/classification",
            "combined": "POST /predict",
        },
    }


@app.post(
    "/predict/regression",
    response_model=RegressionResponse,
    tags=["Prediction"],
    summary="Prediksi Jumlah Unit Terjual & Estimasi Pendapatan",
)
def predict_regression(payload: PredictionInput) -> RegressionResponse:
    """Memprediksi jumlah unit terjual (`Units_Sold`) dan mengestimasi pendapatan (`Revenue`)."""
    model = models_store.get("regression")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model regresi belum tersedia. Jalankan notebook "
                "'notebook/eksperimen_dan_pemodelan.ipynb' terlebih dahulu untuk "
                "menghasilkan 'models/model_regresi_penjualan.joblib'."
            ),
        )

    input_df = _to_dataframe(payload)
    raw_pred = float(model.predict(input_df)[0])
    # Pastikan prediksi unit tidak bernilai negatif
    raw_pred = max(0.0, raw_pred)
    predicted_units = max(1, int(round(raw_pred)))
    estimated_revenue = round(float(predicted_units * payload.Unit_Price), 2)

    return RegressionResponse(
        predicted_units_sold=predicted_units,
        predicted_units_sold_raw=round(raw_pred, 2),
        estimated_revenue=estimated_revenue,
    )


@app.post(
    "/predict/classification",
    response_model=ClassificationResponse,
    tags=["Prediction"],
    summary="Prediksi Kelas Permintaan (Low / Medium / High)",
)
def predict_classification(payload: PredictionInput) -> ClassificationResponse:
    """Memprediksi kelas tingkat permintaan (`Low`, `Medium`, `High`) beserta probabilitasnya."""
    model = models_store.get("classification")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model klasifikasi belum tersedia. Jalankan notebook "
                "'notebook/eksperimen_dan_pemodelan.ipynb' terlebih dahulu untuk "
                "menghasilkan 'models/model_klasifikasi_permintaan.joblib'."
            ),
        )

    input_df = _to_dataframe(payload)
    predicted_class = str(model.predict(input_df)[0])

    probabilities: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        classes = model.classes_
        probabilities = {
            str(cls): round(float(prob), 4) for cls, prob in zip(classes, proba)
        }

    return ClassificationResponse(
        demand_level=predicted_class,
        probabilities=probabilities,
    )


@app.post(
    "/predict",
    response_model=CombinedPredictionResponse,
    tags=["Prediction"],
    summary="Prediksi Gabungan (Regresi + Klasifikasi)",
)
def predict_combined(payload: PredictionInput) -> CombinedPredictionResponse:
    """Menjalankan prediksi regresi dan klasifikasi secara bersamaan dalam satu request."""
    reg_result = predict_regression(payload)
    clf_result = predict_classification(payload)

    return CombinedPredictionResponse(
        predicted_units_sold=reg_result.predicted_units_sold,
        estimated_revenue=reg_result.estimated_revenue,
        demand_level=clf_result.demand_level,
        probabilities=clf_result.probabilities,
    )
