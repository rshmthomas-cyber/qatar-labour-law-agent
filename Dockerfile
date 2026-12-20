# Qatar Labour Law MCP server (streamable HTTP on port 8000, endpoint /mcp)
#   docker build -t qatar-labour-law-mcp .
#   docker run --rm -p 8000:8000 qatar-labour-law-mcp
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MCP_TRANSPORT=streamable-http \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8000

WORKDIR /app

COPY requirements-mcp.txt .
RUN pip install --no-cache-dir -r requirements-mcp.txt

COPY law_retrieval.py mcp_server.py ./
COPY Qatar_Labor_Law_As_of_2024_1728321402.pdf law_text_2024.txt ./

RUN useradd --create-home appuser
USER appuser

# Download the embedding model and build the indexes at build time, so the
# container starts fast and fails the build if the embedding model can't load.
RUN python -c "import law_retrieval as L; m = L.warm_up(); assert m != 'bm25', 'embedding model failed to load'; print('search:', m)"

EXPOSE 8000
CMD ["python", "mcp_server.py"]
