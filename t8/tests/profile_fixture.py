"""Drive the upstream suite planner with synthetic measurements on a CPU-only test host."""

from copy import copy
from types import SimpleNamespace
from time import monotonic, sleep


def install(engine):
    from acemusic.profile import runner, selection
    from acemusic.profile.device import Unavailable

    def detect(_):
        return dict(
            gpu={"name": "AMF CPU fixture", "runtime": "fixture"},
            unified_memory=False,
            arch="fixture",
            ar_environment={"packages": {"torch": "fixture"}},
        )

    def configuration(args, device, backend, bits):
        if backend != "pytorch" or bits not in (8, 16):
            raise Unavailable("Fixture supports INT8 and BF16 only")
        return SimpleNamespace(lm_backend="fixture"), {}, {}

    selection.detect = runner.detect = detect
    selection.configuration = runner.configuration = configuration

    class TestBenchmark(runner.Benchmark):
        def measure_precision(self, directory, rows):
            for row in rows:
                if self.cancel.marker.exists():
                    return
                self.update(row, status="running")
                cases = self.suite["samples"]
                self.progress(row, "generate", [cases[0]["id"]])
                if self.args.full:
                    # Hold a single group for explicit cancellation from another request.
                    end = monotonic() + 60
                    while not self.cancel.marker.exists() and monotonic() < end:
                        sleep(0.03)
                    if not self.cancel.marker.exists():
                        raise RuntimeError("Expected test cancellation")
                    return
                samples = []
                for case in cases:
                    stage = dict(
                        tokens=20, seconds=1.0, tok_s=20.0, spans=[dict(start=1.0, first_output_seconds=0.125)]
                    )
                    samples.append(
                        dict(
                            id=case["id"],
                            status="ok",
                            audio_seconds=12.0,
                            generation_seconds=6.0,
                            first_pcm_seconds=1.5,
                            stages={name: stage.copy() for name in ("plan", "abc", "music")},
                            windows=[dict(event="dit", seconds=2.0), dict(event="decoder", seconds=0.25)],
                        )
                    )
                self.update(
                    row,
                    status="ok",
                    samples=samples,
                    memory=dict(device_peak_increase_mib=64, series=[1, 2, 3]),
                    summary=dict(
                        succeeded=len(samples),
                        realtime=2.0,
                        median_seconds=6.0,
                        first_pcm_median=1.5,
                        stages={stage: dict(tok_s=20.0) for stage in ("plan", "abc", "music")},
                    ),
                )

    def measure(self, run_id, full=False, selection=None):
        folder = self.root.parent / "profiles" / run_id
        marker = folder / "cancel"
        self.profile_cancel = marker
        args = copy(self.launch_args)
        args.full = full
        args.selection = selection

        def send(event, data):
            self.publish(dict(version=engine.PROTOCOL, kind="profile", id=run_id, event=event, data=data))

        try:
            return TestBenchmark(args, SimpleNamespace(marker=marker), send).run(folder)
        finally:
            self.profile_cancel = None

    engine.Executor.measure_profile = measure
