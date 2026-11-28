from pydantic import BaseModel, ConfigDict, Field


class StudentFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    high_school_gpa: float = Field(ge=0, le=4)
    admission_score: int = Field(ge=0, le=100)
    attendance_pct: float = Field(ge=0, le=100)
    study_hours_week: float = Field(ge=0, le=168)
    part_time_job_hours: int = Field(ge=0, le=168)
    lms_logins_week: float = Field(ge=0)
    sem1_gpa: float = Field(ge=0, le=4)
    sem1_credits_passed_pct: float = Field(ge=0, le=100)


FEATURES = tuple(StudentFeatures.model_fields)
THRESHOLD = 0.5
