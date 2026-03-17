import time

from sqlalchemy import Column, Integer, String, Float, ForeignKey, Index
from sqlalchemy.orm import relationship

from ..database import Base


class Metric(Base):
    __tablename__ = "metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)
    key = Column(String, nullable=False)
    step = Column(Integer, nullable=False)
    epoch = Column(Integer, nullable=True)
    value = Column(Float, nullable=False)
    wall_time = Column(Float, default=time.time)

    run = relationship("Run", back_populates="metrics")

    __table_args__ = (Index("ix_metric_run_key", "run_id", "key"),)
