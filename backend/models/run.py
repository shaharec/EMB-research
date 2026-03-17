from datetime import datetime

from sqlalchemy import Column, String, Text, JSON, DateTime
from sqlalchemy.orm import relationship

from ..database import Base


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    description = Column(Text, default="")
    tags = Column(JSON, default=list)
    status = Column(String, default="running")  # running | finished | failed | killed
    created_at = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)
    config = Column(JSON, default=dict)

    metrics = relationship("Metric", back_populates="run", cascade="all, delete-orphan")
    artifacts = relationship("Artifact", back_populates="run", cascade="all, delete-orphan")
