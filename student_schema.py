from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Gender(str, Enum):
    male = "male"
    female = "female"


class Department(str, Enum):
    science = "Science"
    arts = "Arts"
    business = "Business"
    cs = "CS"
    engineering = "Engineering"


class RiskZone(str, Enum):
    normal = "normal"
    risk = "risk"
    critical = "critical"


class StudentFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Age: float = Field(ge=0, le=120)
    Gender: Gender
    Internet_Access: bool
    Study_Hours_per_Day: float | None = Field(default=None, ge=0, le=24)
    Attendance_Rate: float = Field(ge=0, le=100)
    Assignment_Delay_Days: int = Field(ge=0)
    Travel_Time_Minutes: float = Field(ge=0)
    Part_Time_Job: bool
    Scholarship: bool
    Stress_Index: float | None = Field(default=None, ge=1, le=10)
    Semester_GPA: float = Field(ge=0, le=4)
    CGPA: float = Field(ge=0, le=4)


class Student(StudentFeatures):
    Student_ID: str = Field(min_length=1, max_length=100)
    Semester: int = Field(ge=1, le=4)
    Department: Department


FEATURES = tuple(StudentFeatures.model_fields)
CATEGORICAL_FEATURES = ("Gender",)
NUMERICAL_FEATURES = tuple(column for column in FEATURES if column not in CATEGORICAL_FEATURES)
BOOLEAN_FEATURES = ("Internet_Access", "Part_Time_Job", "Scholarship")
RISK_THRESHOLD = 0.5
CRITICAL_THRESHOLD = 0.75


def risk_zone(probability: float) -> RiskZone:
    if probability > CRITICAL_THRESHOLD:
        return RiskZone.critical
    if probability > RISK_THRESHOLD:
        return RiskZone.risk
    return RiskZone.normal
