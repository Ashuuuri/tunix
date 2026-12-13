"""Return read-only tool results while their TVCache inserts finish."""

import asyncio

from tvclient import TvcacheToolExecutor


class ParallelInsertExecutor(TvcacheToolExecutor):
    """A per-rollout executor with a background insert for read-only results."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_insert: asyncio.Task[None] | None = None
        wire_lock = asyncio.Lock()
        send_request = self.client._send_request

        async def serialized_send_request(request):
            # The protocol matches responses to requests by order on the socket.
            async with wire_lock:
                try:
                    return await send_request(request)
                except asyncio.CancelledError:
                    # A response might still be in flight after cancellation.
                    await self.client.close()
                    raise

        self.client._send_request = serialized_send_request

    async def lookup_or_execute(self, tool_commands):
        if self._pending_insert is not None:
            # Preserve read-after-write within this rollout, even in a tool batch.
            await asyncio.shield(self._pending_insert)
        return await super().lookup_or_execute(tool_commands)

    async def _update_tvcache_with_execution(
        self, tool_call, environment, path, depth, value, runtime_seconds
    ):
        update_cache = super()._update_tvcache_with_execution
        if tool_call.will_mutate_state():
            # The base executor may snapshot the live sandbox at this point.
            await update_cache(tool_call, environment, path, depth, value, runtime_seconds)
            return

        # TVClient executes at most one read-only call per lookup, after any replay.
        async def insert_result():
            try:
                await update_cache(tool_call, environment, path, depth, value, runtime_seconds)
            except Exception:
                self.logger.warning('Background cache insert failed', exc_info=True)

        self._pending_insert = asyncio.create_task(insert_result())

    async def close(self):
        try:
            if self._pending_insert is not None:
                await self._pending_insert
        finally:
            self._pending_insert = None
            await super().close()
