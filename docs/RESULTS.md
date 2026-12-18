# Results

One run on a rented **NVIDIA L40S** (RunPod, 2026-12-18), using `scripts/runpod/run_all.sh`.
The pod was removed before the results were pushed, so the raw JSON is gone. Only the figures
below were copied from the terminal output.

## Throughput (measured)

| Setup | Streams | Aggregate FPS | Per-stream FPS | p50 latency | p95 latency | Dropped frames |
|---|---|---|---|---|---|---|
| Fine-tuned YOLOv8s, TensorRT FP16, 640 px, VLM off, file sources at max throughput | 4 | **534.08** | ~133.5 | 18.2 ms | 21.6 ms | 0 |

This is the detection stage only (`omniguard bench --max-throughput`, the same clip looped on 4 inputs
as fast as they can be read). It is an upper bound for that stage. It is not the real-time RTSP figure
(live 30 FPS cameras cap each stream at 30 FPS), and it does not include VLM verification or Nemotron.

## Not measured

- **Baseline vs fine-tuned recall** (image-level and event-level): the run produced it, but the output was lost.
- **Effect of VLM verification** on recall and precision: lost the same way.
- **RTSP benchmark** with 4 live streams, with and without VLM + Nemotron: lost the same way.
- **Omniverse**: not used. RunPod can't run Isaac Sim.

To measure these, rerun `scripts/runpod/run_all.sh` ([RUNPOD.md](RUNPOD.md)) and keep the
`outputs/` folder before removing the pod.
