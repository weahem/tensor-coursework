import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from dataset import STUDENT_COLUMNS, student_records
from student_schema import Department as DepartmentValue
from student_schema import Student


STUDENT_FIELDS = {
    name: "course_year" if name == "Semester" else name.lower()
    for name in STUDENT_COLUMNS if name != "Department"
}
STUDENT_SELECT = ", ".join(
    [f's.{column} AS "{field}"' for field, column in STUDENT_FIELDS.items()]
    + ['d.code AS "Department"']
)
STUDENTS_FROM = " FROM students s JOIN departments d ON d.id = s.department_id"
INDICATORS_SELECT = """
    SELECT ROUND(AVG(s.stress_index), 3) AS average_stress_index,
        ROUND(AVG(s.attendance_rate), 3) AS average_attendance_rate,
        ROUND(AVG(s.semester_gpa), 3) AS average_semester_gpa,
        ROUND(AVG(s.cgpa), 3) AS average_cgpa,
        ROUND(AVG(s.assignment_delay_days), 3) AS average_assignment_delay_days,
        ROUND(AVG(s.study_hours_per_day), 3) AS average_study_hours_per_day,
        ROUND(100 * AVG(s.part_time_job), 3) AS part_time_job_percent
"""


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
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self, seed: Path):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY NOT NULL)")
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(students)")}
            upgrade_grades = connection.execute(
                "INSERT OR IGNORE INTO settings VALUES ('grades_up_to_5')"
            ).rowcount and columns and "payload" not in columns
            if "payload" in columns:
                connection.execute("ALTER TABLE students RENAME TO students_legacy")
            elif upgrade_grades:
                connection.execute("ALTER TABLE students RENAME TO students_grade_legacy")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS departments (
                    id INTEGER PRIMARY KEY,
                    code TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL
                )
            """)
            connection.executemany("INSERT OR IGNORE INTO departments (code, name) VALUES (?, ?)", [
                (department.value, "Computer Science" if department == DepartmentValue.cs else department.value)
                for department in DepartmentValue
            ])
            connection.execute("""
                CREATE TABLE IF NOT EXISTS dataset_imports (
                    id INTEGER PRIMARY KEY,
                    filename TEXT NOT NULL,
                    imported_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    rows_total INTEGER NOT NULL CHECK (rows_total >= 0),
                    rows_inserted INTEGER NOT NULL CHECK (rows_inserted >= 0),
                    rows_updated INTEGER NOT NULL CHECK (rows_updated >= 0),
                    CHECK (rows_total = rows_inserted + rows_updated)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY NOT NULL,
                    department_id INTEGER NOT NULL REFERENCES departments(id),
                    course_year INTEGER NOT NULL CHECK (course_year BETWEEN 1 AND 4),
                    age REAL NOT NULL CHECK (age BETWEEN 0 AND 120),
                    gender TEXT NOT NULL CHECK (gender IN ('male', 'female')),
                    internet_access INTEGER NOT NULL CHECK (internet_access IN (0, 1)),
                    study_hours_per_day REAL CHECK (study_hours_per_day BETWEEN 0 AND 24),
                    attendance_rate REAL NOT NULL CHECK (attendance_rate BETWEEN 0 AND 100),
                    assignment_delay_days INTEGER NOT NULL CHECK (assignment_delay_days >= 0),
                    travel_time_minutes REAL NOT NULL CHECK (travel_time_minutes >= 0),
                    part_time_job INTEGER NOT NULL CHECK (part_time_job IN (0, 1)),
                    scholarship INTEGER NOT NULL CHECK (scholarship IN (0, 1)),
                    stress_index REAL CHECK (stress_index BETWEEN 1 AND 10),
                    semester_gpa REAL NOT NULL CHECK (semester_gpa BETWEEN 0 AND 5),
                    cgpa REAL NOT NULL CHECK (cgpa BETWEEN 0 AND 5),
                    last_import_id INTEGER REFERENCES dataset_imports(id)
                )
            """)
            if upgrade_grades:
                fields = ", ".join((*STUDENT_FIELDS.values(), "department_id", "last_import_id"))
                connection.execute(
                    f"INSERT INTO students ({fields}) SELECT {fields} FROM students_grade_legacy"
                )
                connection.execute("DROP TABLE students_grade_legacy")
            connection.execute("""
                CREATE INDEX IF NOT EXISTS students_department_course
                ON students(department_id, course_year)
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS students_course ON students(course_year)")
            if "payload" in columns:
                previous = connection.execute("SELECT payload FROM students_legacy")
                self._upsert(connection, [Student.model_validate_json(row["payload"]) for row in previous], None)
                connection.execute("DROP TABLE students_legacy")
                connection.execute("INSERT OR IGNORE INTO settings VALUES ('seed_v3')")
            elif connection.execute("INSERT OR IGNORE INTO settings VALUES ('seed_v3')").rowcount:
                frame = pd.read_csv(seed, dtype={"Student_ID": str})
                self._record_import(connection, seed.name, student_records(frame))

    @staticmethod
    def _upsert(connection: sqlite3.Connection, students: list[Student], import_id: int | None):
        departments = {row["code"]: row["id"] for row in connection.execute("SELECT id, code FROM departments")}
        columns = (*STUDENT_FIELDS.values(), "department_id", "last_import_id")
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(f"{column}=excluded.{column}" for column in columns if column != "student_id")
        rows = []
        for student in students:
            values = student.model_dump(mode="json")
            rows.append((*[values[field] for field in STUDENT_FIELDS], departments[student.Department.value], import_id))
        connection.executemany(
            f"INSERT INTO students ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(student_id) DO UPDATE SET {updates}", rows,
        )

    def _record_import(self, connection: sqlite3.Connection, filename: str, students: list[Student]):
        before = connection.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        result = connection.execute("""
            INSERT INTO dataset_imports (filename, rows_total, rows_inserted, rows_updated)
            VALUES (?, 0, 0, 0)
        """, (filename,))
        self._upsert(connection, students, result.lastrowid)
        inserted = connection.execute("SELECT COUNT(*) FROM students").fetchone()[0] - before
        connection.execute("""
            UPDATE dataset_imports SET rows_total = ?, rows_inserted = ?, rows_updated = ? WHERE id = ?
        """, (len(students), inserted, len(students) - inserted, result.lastrowid))

    def import_students(self, filename: str, students: list[Student]):
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._record_import(connection, filename, students)

    def list_imports(self, offset: int, limit: int):
        with self.connect() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT COUNT(*) FROM dataset_imports").fetchone()[0]
            rows = connection.execute("""
                SELECT id, filename, imported_at, rows_total, rows_inserted, rows_updated
                FROM dataset_imports ORDER BY id DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return {"total": total, "imports": [dict(row) for row in rows]}

    @staticmethod
    def _student_filters(semester: int | None, department: DepartmentValue | None):
        clauses, values = [], []
        if semester is not None:
            clauses.append("s.course_year = ?")
            values.append(semester)
        if department is not None:
            clauses.append("d.code = ?")
            values.append(department.value)
        return STUDENTS_FROM + (" WHERE " + " AND ".join(clauses) if clauses else ""), values

    def list_students(self, semester: int | None, department: DepartmentValue | None):
        source, values = self._student_filters(semester, department)
        with self.connect() as connection:
            rows = connection.execute(f"SELECT {STUDENT_SELECT}{source}", values).fetchall()
        return [Student.model_validate(dict(row)) for row in rows]

    def dashboard_data(self, semester: int | None, department: DepartmentValue | None):
        source, values = self._student_filters(semester, department)
        with self.connect() as connection:
            connection.execute("BEGIN")
            indicators = connection.execute(INDICATORS_SELECT + source, values).fetchone()
            rows = connection.execute(f"SELECT {STUDENT_SELECT}{source}", values).fetchall()
        return [Student.model_validate(dict(row)) for row in rows], dict(indicators)

    def delete(self, column: Literal["student_id", "department", "semester"], value: str | int):
        statements = {
            "student_id": "DELETE FROM students WHERE student_id = ?",
            "department": "DELETE FROM students WHERE department_id = (SELECT id FROM departments WHERE code = ?)",
            "semester": "DELETE FROM students WHERE course_year = ?",
        }
        with self.connect() as connection:
            return connection.execute(statements[column], (value,)).rowcount
