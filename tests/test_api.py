import csv
import os
import sqlite3
import tempfile
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import Workbook

from app import app
from storage import StudentStore
from student_schema import Department, RiskZone, Student, risk_zone


EXAMPLE = {
    "Student_ID": "0001-test",
    "Age": 22,
    "Gender": "male",
    "Internet_Access": True,
    "Study_Hours_per_Day": 3.36,
    "Attendance_Rate": 86.1,
    "Assignment_Delay_Days": 2,
    "Travel_Time_Minutes": 20.4,
    "Part_Time_Job": True,
    "Scholarship": True,
    "Stress_Index": 6,
    "Semester_GPA": 0.96,
    "CGPA": 0.9,
}


class APIIntegrationTest(unittest.TestCase):
    def assert_ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_risk_boundaries(self):
        self.assertEqual(risk_zone(0.5), RiskZone.normal)
        self.assertEqual(risk_zone(0.50001), RiskZone.risk)
        self.assertEqual(risk_zone(0.75), RiskZone.risk)
        self.assertEqual(risk_zone(0.75001), RiskZone.critical)

    def test_migrate_existing_database_without_reseeding(self):
        student = Student(**EXAMPLE, Department="Science", Semester=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite3"
            store = StudentStore(path)
            with store.connect() as connection:
                connection.execute("""CREATE TABLE students (
                    student_id TEXT PRIMARY KEY NOT NULL, department TEXT NOT NULL,
                    semester INTEGER NOT NULL, payload TEXT NOT NULL)""")
                connection.execute("CREATE INDEX students_group ON students(department, semester)")
                connection.execute("CREATE TABLE settings (key TEXT PRIMARY KEY NOT NULL)")
                connection.execute("INSERT INTO settings VALUES ('seed_v3')")
                connection.execute("INSERT INTO students VALUES (?, ?, ?, ?)",
                                   (student.Student_ID, "Science", 2, student.model_dump_json()))
            seed = Path(directory) / "missing.csv"
            store.initialize(seed)
            store.initialize(seed)
            self.assertEqual(store.list_students(2, Department.science), [student])
            self.assertEqual(store.list_imports(0, 100), {"total": 0, "imports": []})
            with store.connect() as connection:
                self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertIsNone(connection.execute("SELECT last_import_id FROM students").fetchone()[0])
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute("UPDATE students SET department_id = -1")
            self.assertEqual(store.delete("student_id", student.Student_ID), 1)
            store.initialize(seed)
            self.assertEqual(store.list_students(None, None), [])

    def test_prediction_filters_import_deletion_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "students.sqlite3"
            with patch.dict(os.environ, {"STUDENT_DB_PATH": str(path)}):
                with TestClient(app) as client:
                    self.check_prediction(client)
                    self.check_filters(client)
                    remaining = self.check_import_and_deletion(client)
                with TestClient(app) as client:
                    dashboard = self.assert_ok(client.get("/dashboard"))
                    self.assertEqual(dashboard["total_students"], remaining)
                    self.assertEqual(self.assert_ok(client.get("/datasets/imports"))["total"], 5)

    def check_prediction(self, client):
        self.assertEqual(self.assert_ok(client.get("/health")), {"status": "ok"})
        prediction = self.assert_ok(client.post("/predict", json=EXAMPLE))
        query = {key: value for key, value in EXAMPLE.items() if key != "Student_ID"}
        self.assertEqual(prediction, self.assert_ok(client.get("/predict", params=query)))
        higher_grade = self.assert_ok(client.get("/predict", params={**query, "Semester_GPA": 4}))
        self.assertLess(higher_grade["dropout_probability"], prediction["dropout_probability"])
        self.assertEqual(prediction, self.assert_ok(client.get("/predict", params={**query, "CGPA": 4})))
        self.assertEqual(client.get("/predict", params=EXAMPLE).status_code, 422)
        self.assertEqual(client.get("/predict", params={**query, "Attendance_Rate": 155}).status_code, 422)
        self.assert_ok(client.get("/predict", params={**query, "Semester_GPA": 5, "CGPA": 5}))
        self.assertEqual(client.get("/predict", params={**query, "CGPA": 5.01}).status_code, 422)
        self.assert_ok(client.post("/predict", json={**EXAMPLE, "Stress_Index": None}))

    def check_filters(self, client):
        dashboard = self.assert_ok(client.get("/dashboard"))
        self.assertEqual(dashboard["total_students"], 10_000)
        zones = ("normal_students", "risk_students", "critical_students")
        self.assertEqual(sum(dashboard[zone] for zone in zones), 10_000)
        self.assertEqual(len(dashboard["departments"]), 5)
        cohort = {"department": "Science", "semester": 2}
        group = self.assert_ok(client.get("/dashboard", params=cohort))
        page = self.assert_ok(client.get("/students", params={**cohort, "limit": 5}))
        self.assertEqual(page["total"], group["total_students"])
        self.assertEqual(len(page["students"]), 5)
        self.assertTrue(all(row["Department"] == "Science" and row["Semester"] == 2 for row in page["students"]))
        risks = self.assert_ok(client.get("/risks", params=cohort))
        self.assertEqual(risks["total"], group["risk_students"] + group["critical_students"])
        self.assertTrue(all(row["risk_zone"] in ("risk", "critical") for row in risks["students"]))
        critical = self.assert_ok(client.get("/students", params={**cohort, "zone": "critical"}))
        self.assertEqual(critical["total"], group["critical_students"])

    def check_import_and_deletion(self, client):
        row = {**EXAMPLE, "Department": "Science", "Semester": "Year 2"}

        def upload(rows, columns=None):
            stream = StringIO()
            writer = csv.DictWriter(stream, columns or row.keys())
            writer.writeheader()
            writer.writerows(rows)
            return client.post("/datasets/import", files={"file": ("students.csv", stream.getvalue())})

        invalid = {**row, "Student_ID": "invalid", "Attendance_Rate": 500}
        self.assertEqual(upload([row, invalid]).status_code, 422)
        self.assertEqual(self.assert_ok(client.get("/dashboard"))["total_students"], 10_000)
        self.assertEqual(self.assert_ok(client.get("/datasets/imports"))["total"], 1)
        self.assertEqual(self.assert_ok(upload([row])), {"imported": 1})
        self.assertEqual(self.assert_ok(upload([{**row, "Attendance_Rate": 80}])), {"imported": 1})
        self.assertEqual(self.assert_ok(client.get("/dashboard"))["total_students"], 10_001)
        history = self.assert_ok(client.get("/datasets/imports", params={"limit": 2}))
        self.assertEqual(history["total"], 3)
        self.assertEqual(
            [(entry["rows_inserted"], entry["rows_updated"]) for entry in history["imports"]],
            [(0, 1), (1, 0)],
        )

        workbook = Workbook()
        workbook.active.append(list(row))
        workbook.active.append(list({**row, "Student_ID": "xlsx-1"}.values()))
        stream = BytesIO()
        workbook.save(stream)
        response = client.post("/datasets/import", files={"file": ("students.xlsx", stream.getvalue())})
        self.assertEqual(self.assert_ok(response), {"imported": 1})

        anonymous = {key: value for key, value in row.items() if key != "Student_ID"}
        anonymous.update(Department="Arts", Semester=4, Semester_GPA=5, CGPA=5)
        self.assertEqual(self.assert_ok(upload([anonymous, anonymous], list(anonymous))), {"imported": 2})
        page = self.assert_ok(client.get("/students", params={"semester": 4, "department": "Arts", "limit": 1000}))
        ids = {student["Student_ID"] for student in page["students"] if student["CGPA"] == 5}
        self.assertEqual(len(ids), 2)

        self.assertEqual(client.post("/students/delete", json={}).status_code, 422)
        self.assertEqual(client.post("/students/delete", json={"Semester": 1, "Department": "CS"}).status_code, 422)
        self.assertEqual(self.assert_ok(client.post("/students/delete", json={"Student_ID": "0001-test"})),
                         {"deleted": 1})
        self.assertEqual(client.post("/students/delete", json={"Student_ID": "0001-test"}).status_code, 404)
        self.assertGreater(self.assert_ok(client.post("/students/delete", json={"Department": "Science"}))["deleted"], 0)
        self.assertGreater(self.assert_ok(client.post("/students/delete", json={"Semester": 2}))["deleted"], 0)
        empty = self.assert_ok(client.get("/dashboard", params={"department": "Science"}))
        self.assertEqual(empty["total_students"], 0)
        self.assertIsNone(empty["indicators"]["average_stress_index"])
        self.assertEqual(self.assert_ok(client.get("/students", params={"department": "Science"})),
                         {"total": 0, "students": []})
        return self.assert_ok(client.get("/dashboard"))["total_students"]
