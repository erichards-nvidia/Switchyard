FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"

# Copy project files
COPY . .

# Install Python dependencies
RUN uv sync --frozen

# Set up entry point
ENV PYTHONUNBUFFERED=1
EXPOSE 4000

# Default recipe: passthrough
ENV SWITCHYARD_RECIPE=${SWITCHYARD_RECIPE:-passthrough}
ENV HOST=0.0.0.0
ENV PORT=4000

# Run the Switchyard V2 server
CMD ["uv", "run", "nemo-switchyard", "${SWITCHYARD_RECIPE}", "--host", "${HOST}", "--port", "${PORT}"]
