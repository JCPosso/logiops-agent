from logiops.config import get_settings
from logiops.tools.rag_tool import RagTool


def main() -> None:
    settings = get_settings()
    tool = RagTool(persist_dir=settings.chroma_persist_dir)
    count = tool.ingest_directory()
    print(f"Ingested {count} chunks into {settings.chroma_persist_dir}.")


if __name__ == "__main__":
    main()
