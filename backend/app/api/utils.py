import json
from typing import Any, Iterable, Optional

from fastapi import Response
from sqlalchemy import String, asc, desc, or_
from sqlalchemy.orm import Query, Session


def set_pagination_headers(
    response: Response,
    total_count: int,
    skip: int,
    limit: int,
    resource_name: str = "items",
) -> None:
    end = skip + limit - 1
    if end >= total_count:
        end = total_count - 1 if total_count > 0 else 0

    response.headers["Content-Range"] = f"{resource_name} {skip}-{end}/{total_count}"
    response.headers["Access-Control-Expose-Headers"] = "Content-Range"


def _parse_range(range_value: Optional[str]) -> tuple[int, int]:
    """Разбирает range=[start,end] из react-admin."""
    if not range_value:
        return 0, 50
    try:
        start, end = json.loads(range_value)
        start = max(0, int(start))
        end = max(start, int(end))
        return start, end - start + 1
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0, 50


def _parse_sort(sort_value: Optional[str], model: Any) -> tuple[str, str]:
    """Разбирает sort=["field","ASC"] и проверяет поле по колонкам модели."""
    if not sort_value:
        return "id", "asc"
    try:
        field, order = json.loads(sort_value)
        if field in model.__table__.columns:
            return field, "desc" if str(order).lower() == "desc" else "asc"
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    return "id", "asc"


def _parse_filter(filter_value: Optional[str]) -> dict:
    """Разбирает filter={"field":"value"} из react-admin."""
    if not filter_value:
        return {}
    try:
        data = json.loads(filter_value)
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError, json.JSONDecodeError):
        return {}


def apply_filters(
    query: Query,
    model: Any,
    filters: dict,
    search_fields: Optional[Iterable[str]] = None,
) -> Query:
    for key, value in filters.items():
        if value is None or value == "" or value == []:
            continue

        if key == "q" and search_fields:
            conditions = [getattr(model, field).ilike(f"%{value}%") for field in search_fields]
            query = query.filter(or_(*conditions))
            continue

        if key not in model.__table__.columns:
            continue

        column = getattr(model, key)
        if isinstance(value, list):
            query = query.filter(column.in_(value))
        elif isinstance(value, str) and isinstance(column.type, String):
            query = query.filter(column.ilike(f"%{value}%"))
        else:
            query = query.filter(column == value)

    return query


def paginate_query(
    db: Session,
    model: Any,
    response: Response,
    range_value: Optional[str] = None,
    sort_value: Optional[str] = None,
    filter_value: Optional[str] = None,
    resource_name: str = "items",
    search_fields: Optional[Iterable[str]] = None,
    query: Optional[Query] = None,
    loader_options: Optional[Iterable[Any]] = None,
):
    """Применяет range/sort/filter react-admin и возвращает страницу записей."""
    skip, limit = _parse_range(range_value)
    sort_field, sort_order = _parse_sort(sort_value, model)
    filters = _parse_filter(filter_value)

    query = query if query is not None else db.query(model)
    if loader_options:
        query = query.options(*loader_options)
    query = apply_filters(query, model, filters, search_fields)
    total = query.count()

    order_column = getattr(model, sort_field)
    query = query.order_by(asc(order_column) if sort_order == "asc" else desc(order_column))

    items = query.offset(skip).limit(limit).all()
    set_pagination_headers(response, total, skip, limit, resource_name)
    return items
