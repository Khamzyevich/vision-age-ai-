from datetime import datetime, timezone
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from .config import DB_URL

def utc(): return datetime.now(timezone.utc)
class Base(DeclarativeBase): pass
engine=create_engine(DB_URL, pool_pre_ping=True, connect_args={'check_same_thread':False} if DB_URL.startswith('sqlite') else {})
if DB_URL.startswith('sqlite'):
    @event.listens_for(engine,'connect')
    def sqlite_setup(conn,_):
        conn.execute('PRAGMA foreign_keys=ON'); conn.execute('PRAGMA journal_mode=WAL')
Session=sessionmaker(engine,expire_on_commit=False)

class User(Base):
    __tablename__='users'
    id:Mapped[int]=mapped_column(primary_key=True)
    username:Mapped[str]=mapped_column(String(80),unique=True)
    password_hash:Mapped[str]=mapped_column(String(180))
    role:Mapped[str]=mapped_column(String(20),default='admin')
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)

class AuthSession(Base):
    __tablename__='auth_sessions'
    token_hash:Mapped[str]=mapped_column(String(64),primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey('users.id',ondelete='CASCADE'),index=True)
    expires:Mapped[datetime]=mapped_column(DateTime(timezone=True),index=True)

class Model(Base):
    __tablename__='models'
    id:Mapped[int]=mapped_column(primary_key=True)
    name:Mapped[str]=mapped_column(String(100))
    model_type:Mapped[str]=mapped_column(String(12),index=True)
    version:Mapped[str]=mapped_column(String(60))
    file_path:Mapped[str]=mapped_column(Text,unique=True)
    metrics:Mapped[dict]=mapped_column(JSON,default=dict)
    source:Mapped[str]=mapped_column(Text,default='')
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)

class Dataset(Base):
    __tablename__='datasets'
    id:Mapped[int]=mapped_column(primary_key=True)
    name:Mapped[str]=mapped_column(String(100))
    dataset_type:Mapped[str]=mapped_column(String(12),index=True)
    path:Mapped[str]=mapped_column(Text,unique=True)
    source:Mapped[str]=mapped_column(Text)
    license:Mapped[str]=mapped_column(String(200))
    image_count:Mapped[int]=mapped_column(Integer)
    status:Mapped[str]=mapped_column(String(30))
    details:Mapped[dict]=mapped_column(JSON,default=dict)
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)

class TrainingJob(Base):
    __tablename__='training_jobs'
    id:Mapped[int]=mapped_column(primary_key=True)
    model_id:Mapped[int|None]=mapped_column(ForeignKey('models.id'),nullable=True)
    dataset_id:Mapped[int|None]=mapped_column(ForeignKey('datasets.id'),nullable=True)
    configuration:Mapped[dict]=mapped_column(JSON)
    status:Mapped[str]=mapped_column(String(24),index=True,default='queued')
    progress:Mapped[float]=mapped_column(Float,default=0)
    metrics:Mapped[dict]=mapped_column(JSON,default=dict)
    logs:Mapped[str]=mapped_column(Text,default='')
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)

class DetectionSession(Base):
    __tablename__='detection_sessions'
    id:Mapped[int]=mapped_column(primary_key=True)
    owner_id:Mapped[int]=mapped_column(ForeignKey('users.id'),index=True)
    started_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)
    ended_at:Mapped[datetime|None]=mapped_column(DateTime(timezone=True))
    total_person_detections:Mapped[int]=mapped_column(Integer,default=0)
    total_face_detections:Mapped[int]=mapped_column(Integer,default=0)
    summary:Mapped[dict]=mapped_column(JSON,default=dict)

class DetectionEvent(Base):
    __tablename__='detection_events'
    id:Mapped[int]=mapped_column(primary_key=True)
    session_id:Mapped[int]=mapped_column(ForeignKey('detection_sessions.id',ondelete='CASCADE'),index=True)
    tracking_id:Mapped[int]=mapped_column(Integer)
    yolo_confidence:Mapped[float]=mapped_column(Float)
    face_detection_status:Mapped[str]=mapped_column(String(40))
    age_range:Mapped[str|None]=mapped_column(String(20))
    age_confidence:Mapped[float|None]=mapped_column(Float)
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=utc)
