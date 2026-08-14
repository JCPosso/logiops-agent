from logiops.config import get_settings
from logiops.data.generate_synthetic import generate_dataset
from logiops.db.loader import get_engine, init_schema, load_dataset


def main() -> None:
    settings = get_settings()
    engine = get_engine(settings.database_url)
    init_schema(engine)
    load_dataset(engine, generate_dataset())
    print("Seeded database with synthetic data.")


if __name__ == "__main__":
    main()
