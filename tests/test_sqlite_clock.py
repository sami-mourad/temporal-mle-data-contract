import sqlite3
from datetime import datetime

import pytest

from temporal_mle.feast_point_in_time_materializer import _SQLiteClock


def test_clock_restores_on_failure_and_handles_nested_readers(monkeypatch):
    def iso_only(raw):
        return datetime.fromisoformat(raw.decode())

    monkeypatch.setitem(sqlite3.converters, "TIMESTAMP", iso_only)
    clock = _SQLiteClock()
    with pytest.raises(ValueError, match="invalid"), clock.reading():
        with clock.reading():
            converter = sqlite3.converters["TIMESTAMP"]
            assert converter(b"1735776000").timestamp() == 1735776000
            assert (
                converter(b"2025-01-02 00:00:00").isoformat() == "2025-01-02T00:00:00"
            )
        assert sqlite3.converters["TIMESTAMP"] is converter
        raise ValueError("invalid")
    assert sqlite3.converters["TIMESTAMP"] is iso_only
