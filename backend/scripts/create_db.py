import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import engine
from app.models.models import Base

print("Подключение к БД и создание таблиц...")
Base.metadata.create_all(bind=engine)
print("Готово! Таблицы успешно созданы в PostgreSQL.")