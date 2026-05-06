FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .

# Three-step install for stability on China networks:
# 1. Upgrade pip from Tsinghua mirror (faster, more stable than pypi.org direct)
# 2. Install CPU-only torch from PyTorch's CPU index (~150MB vs 779MB GPU wheel)
# 3. Install remaining deps from Tsinghua mirror; --no-cache-dir to keep image lean
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
        -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install --no-cache-dir torch==2.3.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu \
        --timeout 180 --retries 5 && \
    pip install --no-cache-dir -r requirements.txt \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --timeout 180 --retries 5

COPY server.py .
EXPOSE 8002
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8002"]
