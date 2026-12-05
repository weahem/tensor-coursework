import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile, ZipFile

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from dataset import DEFAULT_DATA, STUDENT_COLUMNS, feature_frame, student_records
from storage import DeleteSelection, StudentStore
from student_schema import Department, RiskZone, Student, StudentFeatures, risk_zone


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000
SemesterFilter = Annotated[Literal["all", "1", "2", "3", "4"] | None, Query()]
DepartmentFilter = Annotated[Department | Literal["all"] | None, Query()]


class RiskScore(BaseModel):
    risk_zone: RiskZone
    risk_percent: float = Field(ge=0, le=100)


class RiskFactor(BaseModel):
    feature: str
    effect_pp: float


class PredictionInput(StudentFeatures):
    Student_ID: str | None = Field(default=None, min_length=1, max_length=100)


class Prediction(RiskScore):
    dropout_probability: float = Field(ge=0, le=1)
    dropout_predicted: bool
    risk_factors: list[RiskFactor]


class ScoredStudent(Student, RiskScore):
    pass


class StudentPage(BaseModel):
    total: int
    students: list[ScoredStudent]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", "artifacts/model_v3.joblib"))
    if not model_path.is_file():
        raise RuntimeError(f"Model missing at {model_path}. Run python train.py first.")
    bundle = joblib.load(model_path)
    app.state.model = bundle["model"]
    app.state.reference = bundle["reference"]
    app.state.students = StudentStore(Path(os.environ.get("STUDENT_DB_PATH", "artifacts/students.sqlite3")))
    app.state.students.initialize(Path(os.environ.get("STUDENT_SEED_PATH", DEFAULT_DATA)))
    yield


app = FastAPI(title="Student Dropout Demo API", version="0.2.0", lifespan=lifespan)

cors_origins = [
    origin.strip() for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict")
def predict_query(student: Annotated[PredictionInput, Query()], request: Request) -> Prediction:
    return predict(student, request)


@app.post("/predict")
def predict(student: PredictionInput, request: Request) -> Prediction:
    state = request.app.state
    observed = feature_frame(pd.DataFrame([student.model_dump(mode="json")]))
    scenarios = [observed.iloc[0].to_dict()]
    for column, reference in state.reference.items():
        scenarios.append({**scenarios[0], column: reference})
    probabilities = state.model.predict_proba(pd.DataFrame(scenarios))[:, 1]
    probability = float(probabilities[0])
    zone = risk_zone(probability)
    factors = sorted(
        [RiskFactor(feature=column, effect_pp=round(100 * (probability - float(alternative)), 3))
         for column, alternative in zip(state.reference, probabilities[1:])],
        key=lambda factor: factor.effect_pp,
        reverse=True,
    )
    return Prediction(
        risk_zone=zone,
        risk_percent=probability * 100,
        dropout_probability=probability,
        dropout_predicted=zone != RiskZone.normal,
        risk_factors=[factor for factor in factors if factor.effect_pp > 0][:3],
    )


def scored_students(request: Request, semester: str | None, department: Department | Literal["all"] | None):
    state = request.app.state
    students = state.students.list_students(
        int(semester) if semester not in (None, "all") else None,
        department if isinstance(department, Department) else None,
    )
    data = pd.DataFrame([student.model_dump(mode="json") for student in students], columns=STUDENT_COLUMNS)
    data["probability"] = state.model.predict_proba(feature_frame(data))[:, 1] if students else []
    data["risk_zone"] = data["probability"].map(risk_zone)
    return data


@app.get("/dashboard")
def dashboard(request: Request, semester: SemesterFilter = None, department: DepartmentFilter = None):
    data = scored_students(request, semester, department)
    counts = data["risk_zone"].value_counts()
    cohorts = [
        {
            "department": name,
            "total": len(group),
            "at_risk": int(group["risk_zone"].ne(RiskZone.normal).sum()),
        }
        for name, group in data.groupby("Department", sort=True)
    ]
    averages = data[
        ["Stress_Index", "Attendance_Rate", "Semester_GPA", "CGPA", "Assignment_Delay_Days",
         "Study_Hours_per_Day", "Part_Time_Job"]
    ].mean()
    return {
        "total_students": len(data),
        "normal_students": int(counts.get(RiskZone.normal, 0)),
        "risk_students": int(counts.get(RiskZone.risk, 0)),
        "critical_students": int(counts.get(RiskZone.critical, 0)),
        "indicators": {
            "average_stress_index": value_or_none(averages["Stress_Index"]),
            "average_attendance_rate": value_or_none(averages["Attendance_Rate"]),
            "average_semester_gpa": value_or_none(averages["Semester_GPA"]),
            "average_cgpa": value_or_none(averages["CGPA"]),
            "average_assignment_delay_days": value_or_none(averages["Assignment_Delay_Days"]),
            "average_study_hours_per_day": value_or_none(averages["Study_Hours_per_Day"]),
            "part_time_job_percent": value_or_none(100 * averages["Part_Time_Job"]),
        },
        "departments": cohorts,
    }


def value_or_none(value) -> float | None:
    return None if pd.isna(value) else round(float(value), 3)


def student_page(data: pd.DataFrame, offset: int, limit: int) -> StudentPage:
    rows = data.sort_values(["probability", "Student_ID"], ascending=[False, True])
    rows = rows.iloc[offset:offset + limit]
    return StudentPage(total=len(data), students=[
        ScoredStudent(
            **{column: None if pd.isna(row[column]) else row[column] for column in STUDENT_COLUMNS},
            risk_zone=row["risk_zone"], risk_percent=100 * row["probability"],
        )
        for row in rows.to_dict("records")
    ])


@app.get("/students")
def students(
    request: Request, semester: SemesterFilter = None, department: DepartmentFilter = None,
    zone: RiskZone | Literal["all"] = "all", offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
) -> StudentPage:
    data = scored_students(request, semester, department)
    if zone != "all":
        data = data[data["risk_zone"].eq(zone)]
    return student_page(data, offset, limit)


@app.get("/risks")
def risks(
    request: Request, semester: SemesterFilter = None, department: DepartmentFilter = None,
    offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
) -> StudentPage:
    data = scored_students(request, semester, department)
    return student_page(data[data["risk_zone"].ne(RiskZone.normal)], offset, limit)


@app.post("/students/delete")
def delete_students(selection: DeleteSelection, request: Request):
    selectors = [
        ("student_id", selection.Student_ID),
        ("department", selection.Department),
        ("semester", selection.Semester),
    ]
    specified = [(column, value) for column, value in selectors if value is not None]
    if len(specified) != 1:
        raise HTTPException(422, "Specify exactly one of Student_ID, Department, Semester.")
    column, value = specified[0]
    return {"deleted": request.app.state.students.delete(column, value)}


@app.post("/datasets/import")
def import_dataset(request: Request, file: Annotated[UploadFile, File()]):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise HTTPException(415, "Upload a .csv or .xlsx file.")
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Maximum upload size is 10 MiB.")
    stream = BytesIO(contents)
    try:
        if suffix == ".xlsx":
            with ZipFile(stream) as archive:
                if sum(member.file_size for member in archive.infolist()) > 60 * 1024 * 1024:
                    raise HTTPException(413, "Workbook is too large when decompressed.")
            frame = pd.read_excel(stream, engine="openpyxl", dtype={"Student_ID": str}, nrows=MAX_ROWS + 1)
        else:
            frame = pd.read_csv(stream, dtype={"Student_ID": str}, nrows=MAX_ROWS + 1)
        if len(frame) > MAX_ROWS:
            raise HTTPException(413, "Maximum import size is 50,000 rows.")
        records = student_records(frame)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (BadZipFile, KeyError, OSError, SyntaxError) as exc:
        raise HTTPException(422, "Could not read the spreadsheet.") from exc
    request.app.state.students.import_students(records)
    return {"imported": len(records)}
