"""Storage separation: the app role cannot touch the domain schema and vice versa."""
import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError


def test_app_role_cannot_read_domain(app_engine, domain_engine):
    with pytest.raises(ProgrammingError, match="permission denied"):
        with app_engine.connect() as c:
            c.execute(text("SELECT * FROM domain.accounts"))


def test_domain_role_cannot_read_app(app_engine, domain_engine):
    with pytest.raises(ProgrammingError, match="permission denied"):
        with domain_engine.connect() as c:
            c.execute(text("SELECT * FROM app.documents"))


def test_vector_extension_present(app_engine):
    with app_engine.connect() as c:
        version = c.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")).scalar()
        assert version is not None
        # the app role can actually use the type
        assert c.execute(text("SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector")).scalar() >= 0
