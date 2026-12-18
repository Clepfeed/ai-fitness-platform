import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal
from app.core.security import get_password_hash
from app.models.models import User


def main():
    parser = argparse.ArgumentParser(
        description="Создать администратора или выдать роль admin существующему пользователю"
    )
    parser.add_argument("--email", required=True, help="Email пользователя")
    parser.add_argument("--password", help="Пароль (нужен, если пользователь еще не создан)")
    parser.add_argument("--name", default="Administrator", help="Имя нового пользователя")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == args.email).first()
        if user:
            user.role = "admin"
            if args.password:
                user.password_hash = get_password_hash(args.password)
            db.commit()
            print(f"Пользователь {args.email} назначен администратором.")
            return

        if not args.password:
            print("Пользователь не найден. Укажите --password, чтобы создать нового.")
            sys.exit(1)

        db.add(User(
            name=args.name,
            email=args.email,
            password_hash=get_password_hash(args.password),
            role="admin",
        ))
        db.commit()
        print(f"Администратор {args.email} создан.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
