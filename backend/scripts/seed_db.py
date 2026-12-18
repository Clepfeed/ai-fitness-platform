import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal
from app.models.models import DifficultyLevelWord, Injury, SystemSettings

def seed_settings():
    db = SessionLocal()
    try:
        # 1. Слова сложности
        words = {
            'one arm': 1.0, 'one leg': 1.0, 'weighted': 0.5, 'decline': 1.0, 
            'incline': 0.3, 'side to side': 0.6, 'alternating': 0.4, 'plyo': 1.0,
            'explosive': 1.0, 'clapping': 1.5, 'behind the neck': 0.8, 'wide grip': 0.2
        }
        for word, mod in words.items():
            if not db.query(DifficultyLevelWord).filter_by(word=word).first():
                db.add(DifficultyLevelWord(word=word, difficulty_mod=mod))

        # 2. Травмы
        injuries = {
            'Knee (Колени)': 'Knee_Load',
            'Spine (Позвоночник)': 'Spine_Load',
            'Shoulder (Плечи)': 'Overhead_Mvmt'
        }
        for name, word in injuries.items():
            if not db.query(Injury).filter_by(name=name).first():
                db.add(Injury(name=name, word=word))

        # 3. Базовые настройки алгоритма
        if not db.query(SystemSettings).first():
            db.add(SystemSettings(
                name="Стандартные веса",
                weight_body=0.6, weight_equip=0.3, weight_level=0.4,
                is_active=True
            ))

        db.commit()
        print("✅ Старые настройки успешно загружены в базу данных!")
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    seed_settings()