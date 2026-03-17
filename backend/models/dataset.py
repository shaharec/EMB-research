from datetime import datetime

from sqlalchemy import Column, String, Integer, DateTime, JSON

from ..database import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    root_path = Column(String, nullable=False)
    num_samples = Column(Integer, default=0)
    num_classes = Column(Integer, nullable=True)
    image_shape = Column(JSON, nullable=True)   # [C, H, W]
    stats = Column(JSON, default=dict)          # per-channel mean/std
    registered_at = Column(DateTime, default=datetime.utcnow)
    meta = Column(JSON, default=dict)
