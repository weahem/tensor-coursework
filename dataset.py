import re
from pathlib import Path
from uuid import uuid4

import pandas as pd

from student_schema import BOOLEAN_FEATURES, FEATURES, Student


DEFAULT_DATA = Path("data/student_dropout_dataset_v3.csv")
STUDENT_COLUMNS = tuple(Student.model_fields)


def feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.loc[:, list(FEATURES)].copy()
    frame["Gender"] = frame["Gender"].str.strip().str.lower()
    for column in BOOLEAN_FEATURES:
        normalized = frame[column].astype(str).str.strip().str.lower()
        frame[column] = normalized.map({"yes": 1, "no": 0, "true": 1, "false": 0})
    return frame


def student_records(frame: pd.DataFrame, *, generate_ids: bool = False) -> list[Student]:
    if generate_ids and "Student_ID" not in frame.columns:
        frame = frame.assign(Student_ID=[str(uuid4()) for _ in range(len(frame))])
    missing = sorted(set(STUDENT_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The file contains no student rows.")

    students = []
    seen = set()
    for row_number, raw in enumerate(frame[list(STUDENT_COLUMNS)].to_dict("records"), start=2):
        row = {key: None if pd.isna(value) else value for key, value in raw.items()}
        student_id = row["Student_ID"]
        if student_id is not None:
            if isinstance(student_id, float) and student_id.is_integer():
                student_id = int(student_id)
            row["Student_ID"] = str(student_id).strip()
        if isinstance(row["Semester"], str):
            row["Semester"] = re.sub(r"^year\s+", "", row["Semester"].strip(), flags=re.I)
        if isinstance(row["Gender"], str):
            row["Gender"] = row["Gender"].strip().lower()
        try:
            student = Student.model_validate(row)
        except ValueError as exc:
            fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
            raise ValueError(f"Row {row_number}: invalid fields: {fields}") from exc
        if student.Student_ID in seen:
            raise ValueError(f"Row {row_number}: duplicate Student_ID.")
        seen.add(student.Student_ID)
        students.append(student)
    return students
