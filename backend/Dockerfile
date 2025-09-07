# 軽量で高速なベースイメージを使用（Alpine Linux）
FROM python:3.11-alpine

# Set working directory
WORKDIR /app

# 最小限の依存関係のみインストール（約30秒に短縮）
RUN apk add --no-cache gcc musl-dev

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run server with reload for development
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
