FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy environment code
COPY medical_triage_env.py .
COPY openenv.yaml .
COPY baseline_inference.py .
COPY app.py .
COPY data/ ./data/

# Expose port for Gradio
EXPOSE 7860

# Run the app
CMD ["python", "app.py"]
