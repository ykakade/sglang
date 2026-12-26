"""A GPU P2P probe that hangs in the driver must not hang or outlive the server."""

import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.device_communicators import custom_all_reduce_utils as caru
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HUNG_PROBE = "import time; time.sleep(600)"

# Spawned workers re-import this script, so they get the hung runtime as well.
_PROBE_WITH_HUNG_WORKERS = """
import os
import time
from pathlib import Path

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils


class HungCudaRTLibrary:
    def __init__(self):
        Path(os.environ["PID_DIR"], str(os.getpid())).touch()
        time.sleep(600)


custom_all_reduce_utils.CudaRTLibrary = HungCudaRTLibrary

if __name__ == "__main__":
    custom_all_reduce_utils._probe_main()
"""


def _wait_until(predicate, timeout):
    deadline = time.monotonic() + timeout
    while not (done := predicate()) and time.monotonic() < deadline:
        time.sleep(0.05)
    return done


def _is_running(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _check_with_hung_probe(rank, tmp):
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(os.path.join(tmp, "store"), 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )

    def all_gather_object(obj):
        objs = [None] * 2
        dist.all_gather_object(objs, obj)
        return objs

    world = SimpleNamespace(local_rank=rank, all_gather_object=all_gather_object)
    with (
        patch.object(caru, "__file__", os.path.join(tmp, "probe.py")),
        patch.object(caru, "_gpu_p2p_access_cache", None),
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(parallel_state, "get_world_group", return_value=world),
        envs.SGLANG_CACHE_DIR.override(tmp),
        envs.SGLANG_P2P_CHECK_TIMEOUT.override(1.0),
    ):
        assert not caru.can_p2p(rank=rank, world_size=2)
    dist.destroy_process_group()


class TestP2pAccessProbe(CustomTestCase):
    def test_hung_probe_disables_p2p_on_every_rank_without_caching_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "probe.py").write_text(_HUNG_PROBE)
            fork_ranks(_check_with_hung_probe, args=(tmp,), nprocs=2)
            self.assertEqual(list(Path(tmp).glob("gpu_p2p_access_cache_for_*")), [])

    def test_hung_workers_die_with_the_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "probe.py")
            script.write_text(_PROBE_WITH_HUNG_WORKERS)
            pid_dir = Path(tmp, "pids")
            pid_dir.mkdir()
            probe = subprocess.Popen(
                [sys.executable, str(script)],
                stdin=subprocess.PIPE,
                env={**os.environ, "PID_DIR": str(pid_dir)},
            )
            workers = []
            try:
                probe.stdin.write(pickle.dumps(((0,), (1,), os.path.join(tmp, "out"))))
                probe.stdin.close()
                _wait_until(lambda: len(os.listdir(pid_dir)) == 2, timeout=120)
                workers = [int(pid) for pid in os.listdir(pid_dir)]
                self.assertEqual(len(workers), 2)

                probe.kill()
                probe.wait()
                self.assertTrue(
                    _wait_until(
                        lambda: not any(_is_running(pid) for pid in workers), timeout=10
                    )
                )
            finally:
                probe.kill()
                probe.wait()
                for pid in filter(_is_running, workers):
                    os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
