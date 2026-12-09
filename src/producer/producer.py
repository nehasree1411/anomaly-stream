"""Timestamp-based replay producer: SMD rows -> Kafka topic `events.raw` (key = machine_id).

Row i of every machine gets event time SYNTH_START + i minutes (one shared event-time axis, so Spark's global
watermark treats all machines consistently). The producer sleeps so that event-time gaps are reproduced at
`--speed`x (60 => one event-minute per wall-clock second per machine; 0 => as fast as possible).

This is SIMULATED real time: events are replayed from a file, not produced by live systems.

    python -m src.producer.producer --speed 60                   # replay the test partition of $MACHINES
    python -m src.producer.producer --speed 0 --max-events 5000
    python -m src.producer.producer --speed 60 --drop 0.01 --dup 0.01 --corrupt 0.01 --late 0.01
"""
import argparse
import json
import random
import time

import numpy as np

from src.common import config as C
from src.common.data import load_split


def event_stream(machines, split="test", drop=0.0, dup=0.0, corrupt=0.0, late=0.0, late_after=20, seed=7,
                 clock=time.time):
    """Yield (event_ms, key, value_bytes). Faults are injected per event; `late` events are delivered
    `late_after` events later (out of order)."""
    rnd = random.Random(seed)
    data = {m: load_split(m, split) for m in machines}
    n_max = max(len(X) for X, _ in data.values())
    delayed, emitted = [], 0   # (release_at, event_ms, key, value)

    def release():
        nonlocal delayed
        due = [d for d in delayed if d[0] <= emitted]
        delayed = [d for d in delayed if d[0] > emitted]
        return due

    for i in range(n_max):
        event_ms = C.SYNTH_START_MS + i * 60_000
        for m in machines:
            X, y = data[m]
            if i >= len(X):
                continue
            for d in release():
                yield d[1], d[2], d[3]
            if rnd.random() < drop:
                continue
            msg = dict(machine_id=m, event_ms=event_ms, seq=i, produced_ms=int(clock() * 1000),
                       label=int(y[i]), x=X[i].tolist())
            if rnd.random() < corrupt:
                if rnd.random() < 0.5:
                    msg["x"][rnd.randrange(C.N_METRICS)] = None      # null metric  -> DLQ
                    value = json.dumps(msg)
                else:
                    value = "corrupted-record-" + str(i)               # not JSON     -> DLQ
            else:
                value = json.dumps(msg, allow_nan=False)
            item = (event_ms, m, value.encode())
            if rnd.random() < late:
                delayed.append((emitted + late_after, *item))
                continue
            yield item
            emitted += 1
            if rnd.random() < dup:
                yield item


def main():
    from confluent_kafka import Producer

    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", default=",".join(C.MACHINES))
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--speed", type=float, default=60.0, help="replay speed-up; 0 = unthrottled")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--dup", type=float, default=0.0)
    ap.add_argument("--corrupt", type=float, default=0.0)
    ap.add_argument("--late", type=float, default=0.0)
    ap.add_argument("--bootstrap", default=C.KAFKA_BOOTSTRAP)
    args = ap.parse_args()
    machines = C.ALL_MACHINES if args.machines == "all" else args.machines.split(",")

    errors = {"n": 0}

    def on_delivery(err, _msg):
        if err is not None:
            errors["n"] += 1

    prod = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 5, "compression.type": "lz4"})
    t0, n, first_ms = time.time(), 0, None
    for event_ms, key, value in event_stream(machines, args.split, args.drop, args.dup, args.corrupt, args.late):
        first_ms = event_ms if first_ms is None else first_ms
        if args.speed > 0:                                   # drift-free pacing against the wall clock
            wait = t0 + (event_ms - first_ms) / 1000.0 / args.speed - time.time()
            if wait > 0:
                time.sleep(wait)
        prod.produce(C.TOPIC_RAW, key=key, value=value, on_delivery=on_delivery)
        prod.poll(0)
        n += 1
        if n % 2000 == 0:
            print(f"sent {n} events in {time.time() - t0:.1f}s ({n / (time.time() - t0):.0f} ev/s)", flush=True)
        if args.max_events and n >= args.max_events:
            break
    prod.flush()
    dt = time.time() - t0
    print(f"done: {n} events in {dt:.1f}s ({n / max(dt, 1e-9):.0f} ev/s), delivery errors: {errors['n']}")


if __name__ == "__main__":
    main()
