from datetime import datetime

from sqlalchemy import Column, String, Integer, DateTime, JSON, Text, ForeignKey

from ..database import Base


class GenerationJob(Base):
    __tablename__ = "generation_jobs"

    id = Column(String, primary_key=True)
    run_id = Column(String, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    status = Column(String, default="queued")  # queued | running | finished | failed
    sampler_cfg = Column(JSON, default=dict)
    n_samples = Column(Integer, default=64)
    artifact_id = Column(Integer, ForeignKey("artifacts.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)
    error = Column(Text, nullable=True)
