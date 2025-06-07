FROM python:3.11-slim

# Install build tools for packages that need compilation
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# Install dependencies and the package (CPU-only version of torch)
RUN pip install --upgrade pip
RUN pip install .[cpu]

CMD ["python3"]
