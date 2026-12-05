import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from dataset import student_records
from student_schema import Department as DepartmentValue
from student_schema import Student


class DeleteSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Student_ID: str | None = Field(default=None, min_length=1, max_length=100)
    Department: DepartmentValue | None = None
    Semester: int | None = Field(default=None, ge=1, le=4)


class StudentStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self, seed: Path):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY NOT NULL,
                    department TEXT NOT NULL,
                    semester INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS students_group ON students(department, semester)")
            connection.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY NOT NULL)")
            result = connection.execute("INSERT OR IGNORE INTO settings VALUES ('seed_v3')")
            if result.rowcount:
                frame = pd.read_csv(seed, dtype={"Student_ID": str})
                self._upsert(connection, student_records(frame))

    @staticmethod
    def _upsert(connection: sqlite3.Connection, students: list[Student]):
        connection.executemany("""
            INSERT INTO students (student_id, department, semester, payload) VALUES (?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET department=excluded.department,
                semester=excluded.semester, payload=excluded.payload
        """, [(s.Student_ID, s.Department.value, s.Semester, s.model_dump_json()) for s in students])

    def import_students(self, students: list[Student]):
        with self.connect() as connection:
            self._upsert(connection, students)

    def list_students(self, semester: int | None, department: DepartmentValue | None):
        clauses, values = [], []
        if semester is not None:
            clauses.append("semester = ?")
            values.append(semester)
        if department is not None:
            clauses.append("department = ?")
            values.append(department.value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connect() as connection:
            rows = connection.execute("SELECT payload FROM students" + where, values).fetchall()
        return [Student.model_validate_json(payload) for (payload,) in rows]

    def delete(self, column: Literal["student_id", "department", "semester"], value: str | int):
        statements = {
            "student_id": "DELETE FROM students WHERE student_id = ?",
            "department": "DELETE FROM students WHERE department = ?",
            "semester": "DELETE FROM students WHERE semester = ?",
        }
        with self.connect() as connection:
            return connection.execute(statements[column], (value,)).rowcount
