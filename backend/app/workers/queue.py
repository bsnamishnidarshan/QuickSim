from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections.abc import AsyncIterator

import redis.asyncio as aioredis

from app.config import get_settings
from app.db.session import init_db
from app.sim_core.engine_numba import warmup_numba
from app.sim_core.topology import build_default_topology
from app.workers.tasks import PROGRESS_CHANNEL_PREFIX, execute_simulation_run, local_event_bus

logger = logging.getLogger("quicksim.queue")

STREAM_NAME = "quicksim:sim_jobs"
GROUP_NAME = "quicksim_workers"


class SimulationQueueManager:
    """Manages Redis Streams job dispatch with transparent local asyncio fallback."""

    def __init__(self) -> None:
        self._redis: aioredis.Redis | None = None
        self._redis_available: bool = False
        self._local_queue: asyncio.Queue[str] = asyncio.Queue()
        self._local_worker_task: asyncio.Task[None] | None = None

    async def start(self, start_local_worker: bool = True) -> None:
        settings = get_settings()
        self._local_queue = asyncio.Queue()
        try:
            client = aioredis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=2.0,
            )
            await client.ping()
            self._redis = client
            self._redis_available = True
            logger.info("Connected to Redis at %s", settings.redis_url)
        except Exception as exc:
            self._redis = None
            self._redis_available = False
            logger.info("Redis unavailable (%s); using local asyncio worker fallback", exc)

        if (
            start_local_worker
            and not self._redis_available
            and settings.use_local_worker_fallback
            and self._local_worker_task is None
        ):
            self._local_worker_task = asyncio.create_task(self._run_local_loop())

    async def stop(self) -> None:
        if self._local_worker_task is not None:
            self._local_worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._local_worker_task
            self._local_worker_task = None
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._redis_available = False

    @property
    def redis_available(self) -> bool:
        return self._redis_available

    @property
    def redis_client(self) -> aioredis.Redis | None:
        return self._redis if self._redis_available else None

    async def check_ready(self) -> str:
        if self._redis is not None and self._redis_available:
            try:
                await self._redis.ping()
                return "redis"
            except Exception:
                self._redis_available = False
        return "local_asyncio"

    async def enqueue(self, run_id: str) -> str:
        """Enqueue a simulation job to Redis Streams or local asyncio queue."""
        if self._redis is not None and self._redis_available:
            try:
                await self._redis.xadd(STREAM_NAME, {"run_id": run_id})
                return "redis_stream"
            except Exception as exc:
                logger.warning("Redis XADD failed (%s); falling back to local queue", exc)
                self._redis_available = False
                if self._local_worker_task is None:
                    self._local_worker_task = asyncio.create_task(self._run_local_loop())

        await self._local_queue.put(run_id)
        return "local_asyncio"

    async def _run_local_loop(self) -> None:
        logger.info("Local asyncio simulation worker loop started")
        while True:
            run_id = await self._local_queue.get()
            try:
                await execute_simulation_run(run_id, redis_client=self._redis)
            except Exception:
                logger.exception("Unhandled error in local simulation worker")
            finally:
                self._local_queue.task_done()

    async def subscribe_progress(self, run_id: str) -> AsyncIterator[str | None]:
        """Yield JSON progress messages (or None heartbeat on 1s timeout) for `run_id`."""
        if self._redis is not None and self._redis_available:
            pubsub = self._redis.pubsub()
            channel = f"{PROGRESS_CHANNEL_PREFIX}{run_id}"
            await pubsub.subscribe(channel)
            try:
                while True:
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg is not None and msg.get("data"):
                        yield str(msg["data"])
                    else:
                        yield None
                    await asyncio.sleep(0.05)
            finally:
                with contextlib.suppress(Exception):
                    await pubsub.unsubscribe(channel)
                    await pubsub.aclose()
        else:
            q = local_event_bus.subscribe(run_id)
            try:
                while True:
                    try:
                        payload = await asyncio.wait_for(q.get(), timeout=1.0)
                        yield payload
                    except TimeoutError:
                        yield None
            finally:
                local_event_bus.unsubscribe(run_id, q)


queue_manager = SimulationQueueManager()


async def run_standalone_worker() -> None:
    """Dedicated Redis Streams consumer entrypoint for the `worker` service container."""
    logging.basicConfig(level=logging.INFO)
    await init_db()
    await asyncio.to_thread(warmup_numba, build_default_topology())

    settings = get_settings()
    redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
    consumer_name = f"worker-{socket.gethostname()}"

    try:
        await redis_client.xgroup_create(STREAM_NAME, GROUP_NAME, id="0", mkstream=True)
    except Exception as exc:
        if "BUSYGROUP" not in str(exc):
            raise

    logger.info("Standalone Redis Streams worker '%s' listening on %s", consumer_name, STREAM_NAME)
    try:
        while True:
            entries = await redis_client.xreadgroup(
                groupname=GROUP_NAME,
                consumername=consumer_name,
                streams={STREAM_NAME: ">"},
                count=1,
                block=5000,
            )
            if not entries:
                continue
            for _stream, messages in entries:
                for msg_id, fields in messages:
                    run_id = fields.get("run_id")
                    if run_id:
                        await execute_simulation_run(run_id, redis_client=redis_client)
                    await redis_client.xack(STREAM_NAME, GROUP_NAME, msg_id)
    finally:
        await redis_client.aclose()


if __name__ == "__main__":
    asyncio.run(run_standalone_worker())
