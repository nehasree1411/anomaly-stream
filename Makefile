# Convenience targets (on Windows without make, run the underlying commands from the README).
PY ?= python

data:        ; $(PY) scripts/download_smd.py
train:       ; $(PY) -m src.models.train
offline:     ; $(PY) -m src.eval.offline_eval
test:        ; $(PY) -m pytest tests -q
up:          ; docker compose up -d --build
replay:      ; docker compose run --rm producer --speed 60
replay-fast: ; docker compose run --rm producer --speed 0
logs:        ; docker compose logs -f streaming
reset:       ; docker compose --profile replay down -v        # wipes Kafka, PostgreSQL and Spark checkpoints
eval-stream: ; $(PY) -m src.eval.stream_eval detection && $(PY) -m src.eval.stream_eval parity && $(PY) -m src.eval.stream_eval latency
