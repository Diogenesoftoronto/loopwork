"""Short-lived, authenticated Modal RPC for timing live Inkling calls. Stops on exit.

This is a measurement harness, with no public URL. Use the Hopper 1.3.0 cache
prepared by the training jobs. GPU time is billed while the service is running.
"""

import argparse
import json
import time
from pathlib import Path

import modal
from modal_controls import ROOT, image

CHECKPOINTS = {
    "base": "",
    "elastic": "e2-mini-elastic-lora/checkpoint-300",
    "fixed": "e2-mini-ctrl-fixedk3/checkpoint-300",
    "sampled": "e2-mini-ctrl-sampled-no-teacher/checkpoint-300",
    "decision": "20261210-0736-e9-decision-lora-lr0.0003/e2e.pt",
}
app = modal.App("loopwork-live-inkling")
for src in (
    "scripts/game_graphs.py",
    "scripts/time_inkling.py",
    "scripts/inkling_service.py",
    "src/loopwork/clm/early_exit.py",
):
    image = image.add_local_file(ROOT / src, remote_path="/opt/eval/" + src)


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": modal.Volume.from_name("halo-runs")},
    cpu=4,
    memory=98304,
    max_containers=1,
    scaledown_window=20,
    startup_timeout=600,
    timeout=90,
    retries=0,
    serialized=True,
    include_source=False,
)
class Service:
    checkpoint: str = modal.parameter()
    graphs: bool = modal.parameter()

    @modal.enter()
    def start(self):
        import sys

        sys.path.insert(0, "/opt/eval/scripts")
        from inkling_service import Worker

        self.worker = Worker(Path("/mnt/halo/checkpoints"), self.checkpoint, graphs=self.graphs)

    @modal.method()
    def info(self):
        return self.worker.metadata()

    @modal.method()
    def choose(self, request):
        return self.worker.choose(request)


def save(path: Path, meta: dict, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as stream:
        json.dump({"meta": meta, "rows": rows}, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(f"Saved {path}", flush=True)


def run(args):
    for arm in args.arms:
        paths = {task: args.out / f"{task}-{arm}.json" for task in args.tasks}
        if any(path.exists() for path in paths.values()):
            raise FileExistsError(f"Refusing to overwrite {paths}")
        print("initialize", arm, flush=True)
        # Modal builds the constructor from the two modal.parameter fields.
        server = Service(checkpoint=CHECKPOINTS[arm], graphs=args.graphs)  # ty: ignore[unknown-argument]
        start = time.perf_counter_ns()
        meta = server.info.remote()
        meta.update(arm=arm, transport="modal", start_ms=(time.perf_counter_ns() - start) / 1e6)
        print(meta, flush=True)
        rpc = server.choose.remote
        for task, path in paths.items():
            print("measuring", task, arm, flush=True)
            if task == "ping":
                for _ in range(4):
                    start = time.perf_counter_ns()
                    result = rpc({"ping": True})
                    print("ping", result, (time.perf_counter_ns() - start) / 1e6, flush=True)
                continue
            if task == "code":
                from live_client import bench_code

                rows = bench_code(rpc, args.data, policies=(3,) if arm == "base" else (2, 3, "2-3"))
            elif task == "bench":
                from live_client import bench_e7

                rows = bench_e7(rpc, args.data, graph=args.graphs)
            else:
                from live_games import experiment

                if task.startswith("lag-"):
                    rows = experiment(rpc, task.removeprefix("lag-"), arm, graph=args.graphs, policies=("ping",))
                else:
                    rows = experiment(rpc, task, arm, graph=args.graphs)
            save(path, meta, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/decisions/e9")
    parser.add_argument("--out", type=Path, default=ROOT / "build/serving")
    parser.add_argument("--arms", nargs="+", choices=list(CHECKPOINTS), required=True)
    parser.add_argument(
        "--tasks", nargs="+", choices=["code", "bench", "doom", "quake", "ping", "lag-doom", "lag-quake"], required=True
    )
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    with modal.enable_output(), app.run():
        run(args)
