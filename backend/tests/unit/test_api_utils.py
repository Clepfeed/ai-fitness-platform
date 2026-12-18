import pytest
from fastapi import Response

from app.api.utils import (
    _parse_filter,
    _parse_range,
    _parse_sort,
    set_pagination_headers,
)
from app.models.models import Exercise

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[0,24]", (0, 25)),
        ("[5,9]", (5, 5)),
        ("[10,10]", (10, 1)),
        ("[-5,9]", (0, 10)),
        ("[20,10]", (20, 1)),
        (None, (0, 50)),
        ("", (0, 50)),
        ("bad", (0, 50)),
        ('{"a": 1}', (0, 50)),
    ],
)
def test_parse_range(raw, expected):
    assert _parse_range(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('["id","DESC"]', ("id", "desc")),
        ('["title","ASC"]', ("title", "asc")),
        ('["title","desc"]', ("title", "desc")),
        ('["not_a_column","ASC"]', ("id", "asc")),
        ("bad", ("id", "asc")),
        (None, ("id", "asc")),
    ],
)
def test_parse_sort(raw, expected):
    assert _parse_sort(raw, Exercise) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"title":"press"}', {"title": "press"}),
        ('{"pattern":"knee_dominant"}', {"pattern": "knee_dominant"}),
        ("[]", {}),
        ("null", {}),
        ("bad", {}),
        (None, {}),
    ],
)
def test_parse_filter(raw, expected):
    assert _parse_filter(raw) == expected


def test_pagination_headers_full_page():
    response = Response()
    set_pagination_headers(response, total_count=100, skip=0, limit=25, resource_name="exercises")
    assert response.headers["Content-Range"] == "exercises 0-24/100"
    assert response.headers["Access-Control-Expose-Headers"] == "Content-Range"


def test_pagination_headers_last_page_is_clamped():
    response = Response()
    set_pagination_headers(response, total_count=10, skip=8, limit=25, resource_name="users")
    assert response.headers["Content-Range"] == "users 8-9/10"


def test_pagination_headers_empty_result():
    response = Response()
    set_pagination_headers(response, total_count=0, skip=0, limit=25, resource_name="items")
    assert response.headers["Content-Range"] == "items 0-0/0"
