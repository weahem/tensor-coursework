import csv
import os
import tempfile
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import Workbook

from app import app
from student_schema import RiskZone, risk_zone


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

    def check_prediction(self, client):
        self.assertEqual(self.assert_ok(client.get("/health")), {"status": "ok"})
        prediction = self.assert_ok(client.post("/predict", json=EXAMPLE))
        self.assertEqual(prediction, self.assert_ok(client.get("/predict", params=EXAMPLE)))
        self.assertEqual(client.get("/predict", params={**EXAMPLE, "Attendance_Rate": 155}).status_code, 422)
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

        def upload(rows):
            stream = StringIO()
            writer = csv.DictWriter(stream, row.keys())
            writer.writeheader()
            writer.writerows(rows)
            return client.post("/datasets/import", files={"file": ("students.csv", stream.getvalue())})

        invalid = {**row, "Student_ID": "invalid", "Attendance_Rate": 500}
        self.assertEqual(upload([row, invalid]).status_code, 422)
        self.assertEqual(self.assert_ok(client.get("/dashboard"))["total_students"], 10_000)
        self.assertEqual(self.assert_ok(upload([row])), {"imported": 1})
        self.assertEqual(self.assert_ok(upload([{**row, "Attendance_Rate": 80}])), {"imported": 1})
        self.assertEqual(self.assert_ok(client.get("/dashboard"))["total_students"], 10_001)

        workbook = Workbook()
        workbook.active.append(list(row))
        workbook.active.append(list({**row, "Student_ID": "xlsx-1"}.values()))
        stream = BytesIO()
        workbook.save(stream)
        response = client.post("/datasets/import", files={"file": ("students.xlsx", stream.getvalue())})
        self.assertEqual(self.assert_ok(response), {"imported": 1})

        self.assertEqual(client.post("/students/delete", json={}).status_code, 422)
        self.assertEqual(client.post("/students/delete", json={"Semester": 1, "Department": "CS"}).status_code, 422)
        self.assertEqual(self.assert_ok(client.post("/students/delete", json={"Student_ID": "0001-test"})),
                         {"deleted": 1})
        self.assertGreater(self.assert_ok(client.post("/students/delete", json={"Department": "Science"}))["deleted"], 0)
        self.assertGreater(self.assert_ok(client.post("/students/delete", json={"Semester": 2}))["deleted"], 0)
        empty = self.assert_ok(client.get("/dashboard", params={"department": "Science"}))
        self.assertEqual(empty["total_students"], 0)
        self.assertIsNone(empty["indicators"]["average_stress_index"])
        self.assertEqual(self.assert_ok(client.get("/students", params={"department": "Science"})),
                         {"total": 0, "students": []})
        return self.assert_ok(client.get("/dashboard"))["total_students"]
