# Measurement records

The three JSON documents contain measurements only.

- [Validation](validation.json) records reported results from the frozen Czech validation split. Model selection used this data. D40 has 29 instances in 23 positive frames. There are 402 negative frames for this class.
- [Laptop](laptop.json) records median and p95 latency on the same reference image, repeated 10 times on CPU and 30 times on GPU, after warm-up. The host measures preparation, model execution and postprocessing.
- [iPhone](iphone.json) retains all 224 frame timings from one Quito session. Its summarized rate was measured between displayed results. The source omitted frame timestamps, so the rate cannot be independently rebuilt from the durations. It excluded no startup samples from the latency distributions. We removed the private device metadata and frame details.

Use the root command below to recompute the summary.

```sh
python tools/summarize.py
```

The p95 calculation uses the nearest rank, ceil(0.95 × n). The difference between display time and model time includes browser capture, JPEG compression, transport, server work outside the timed model call and display scheduling. It cannot be interpreted as isolated network time.
