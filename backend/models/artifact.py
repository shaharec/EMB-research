from datetime import datetime

from sqlalchemy import Column, Integer, String, DateTime, JSON, ForeignKey
from sqlalchemy.orm import relationship

from ..database import Base


class Artifact(Base):
    __tablename__ = "artifacts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String, nullable=False)
    category = Column(String, nullable=False)  # checkpoint | image_grid | csv | energy_surface
    path = Column(String, nullable=False)      # relative to ARTIFACTS_ROOT
    size_bytes = Column(Integer, default=0)
    step = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    meta = Column(JSON, default=dict)

    run = relationship("Run", back_populates="artifacts")
