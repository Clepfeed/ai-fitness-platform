import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.endpoints import workouts, admin, users, exercises
from app.core.config import settings
from app.services.movement_classifier import init_classifier

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель и пороги загружаются один раз при старте приложения.
    try:
        classifier = init_classifier()
        app.state.movement_classifier = classifier
        logger.info(
            "Movement pattern model loaded: %s (%s labels)",
            classifier.model_version,
            len(classifier.labels),
        )
    except Exception as exc:  # noqa: BLE001
        # Приложение остаётся доступным; классификация попробует
        # инициализироваться лениво и вернёт понятную ошибку.
        logger.exception("Failed to load movement pattern model: %s", exc)
        app.state.movement_classifier = None
    yield


app = FastAPI(
    title="AI Fitness Trainer API",
    version="1.0.0",
    lifespan=lifespan,
)

# Настройка CORS: список origin задается через переменную окружения CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Range"]
)

# Подключаем наш API
app.include_router(workouts.router, prefix="/api/workouts", tags=["Workouts"])
app.include_router(exercises.router, prefix="/api/exercises", tags=["Exercises"])
app.include_router(admin.router, prefix="/api/admin", tags=["Admin"])
app.include_router(users.router, prefix="/api/users", tags=["Users & Auth"])


@app.get("/")
def root():
    return {"message": "API is running. Go to /docs to see the interface."}
