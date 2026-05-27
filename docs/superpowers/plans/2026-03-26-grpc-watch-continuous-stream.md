# gRPC Health Watch 持续流实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `SGLangHealthServicer.Watch()` 和 `VllmHealthServicer.Watch()` 从单次 yield 改为符合 gRPC Health Checking Protocol 的持续流。

**Architecture:** 新增 `HealthWatchMixin` 提供 Watch 循环骨架 (while-loop, yield-on-change, shutdown/cancel 退出, poll/event 等待)。两个 servicer 各自实现 `_compute_watch_status()` 和 `_is_shutting_down()`。TDD: 先写测试 (红)，再实现 (绿)。

**Tech Stack:** Python 3.10+, grpcio, grpcio-health-checking, asyncio, pytest, pytest-asyncio

**Spec:** `docs/superpowers/specs/2026-03-26-grpc-watch-continuous-stream-design.md`

**Repo:** `~/NVIDIA/smg` (lightseekorg/smg)

**Testing environments:**
- 单元测试 (mock-based): 本地 macOS
- E2E 测试 (GPU/x86): `kubectl --kubeconfig ~/NebiusKubeconfig -n honglin exec -it honglin-grpc-dev -- bash`

---

## 文件结构

| 操作 | 文件路径 | 职责 |
|------|----------|------|
| 新增 | `grpc_servicer/tests/__init__.py` | 测试包标记 |
| 新增 | `grpc_servicer/tests/conftest.py` | 共享 fixtures (grpc_context, request_msg) |
| 新增 | `grpc_servicer/tests/test_sglang_health_watch.py` | SGLang Watch 7 个测试 |
| 新增 | `grpc_servicer/tests/test_vllm_health_watch.py` | vLLM Watch 7 个测试 |
| 新增 | `grpc_servicer/smg_grpc_servicer/health_watch.py` | HealthWatchMixin (~70 行) |
| 修改 | `grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py` | 集成 mixin, 删 Watch, 加 _compute_watch_status |
| 修改 | `grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py` | 集成 mixin, 删 Watch, 加 _compute_watch_status |
| 修改 | `grpc_servicer/pyproject.toml` | 添加 test 依赖, 版本号升级 |

---

## Task 1: 项目准备

**Files:**
- Modify: `grpc_servicer/pyproject.toml`
- Create: `grpc_servicer/tests/__init__.py`
- Create: `grpc_servicer/tests/conftest.py`

- [ ] **Step 1: 从 fork 创建 feature 分支 (确保 main 最新)**

```bash
cd ~/NVIDIA/smg
git fetch origin
git checkout main && git reset --hard origin/main
git checkout -b feat/grpc-watch-continuous-stream
```

注意: 提交推送到 fork (`myfork` -> `V2arK/smg`)，PR 从 fork 提到 upstream。

- [ ] **Step 2: 添加 test 依赖到 pyproject.toml**

在 `grpc_servicer/pyproject.toml` 的 `[project.optional-dependencies]` 段落中添加:

```toml
test = ["pytest>=7.0", "pytest-asyncio>=0.21", "pytest-timeout>=2.0"]
```

添加在现有 `sglang = [...]` 行之后。

- [ ] **Step 3: 创建测试目录和共享 fixtures**

创建 `grpc_servicer/tests/__init__.py` (空文件)。

创建 `grpc_servicer/tests/conftest.py`:

```python
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock

import pytest
from grpc_health.v1 import health_pb2

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN


@pytest.fixture
def grpc_context():
    return MagicMock(spec=["set_code", "set_details", "cancelled", "done"])


@pytest.fixture
def request_msg():
    msg = MagicMock()
    msg.service = ""
    return msg
```

- [ ] **Step 4: 验证测试基础设施**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pip install -e ".[test]"
pytest tests/ -v
```

预期: 0 tests collected, 无报错。

- [ ] **Step 5: 提交**

```bash
git add grpc_servicer/pyproject.toml grpc_servicer/tests/
git commit -s -m "chore(grpc): add test infrastructure for grpc_servicer"
```

---

## Task 2: SGLang Watch 测试 (红)

**Files:**
- Create: `grpc_servicer/tests/test_sglang_health_watch.py`

- [ ] **Step 1: 编写 SGLang Watch 全部 7 个测试**

创建 `grpc_servicer/tests/test_sglang_health_watch.py`:

```python
# SPDX-License-Identifier: Apache-2.0
"""Tests for SGLangHealthServicer Watch() continuous streaming."""

import asyncio
from unittest.mock import MagicMock

import pytest
from grpc_health.v1 import health_pb2

from smg_grpc_servicer.sglang.health_servicer import SGLangHealthServicer

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN


@pytest.fixture
def request_manager():
    mgr = MagicMock()
    mgr.gracefully_exit = False
    # float("inf") ensures scheduler-responsiveness timeout (30s) never triggers
    mgr.last_receive_tstamp = float("inf")
    mgr.rid_to_state = {}
    return mgr


@pytest.fixture
def servicer(request_manager):
    return SGLangHealthServicer(
        request_manager=request_manager,
        scheduler_info={"model_path": "test"},
    )


@pytest.mark.asyncio
async def test_watch_sends_initial_status(servicer, request_msg, grpc_context):
    """Watch must immediately send the current status."""
    servicer.set_serving()
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)
        if len(received) == 1:
            servicer.set_not_serving()

    assert received[0] == SERVING


@pytest.mark.asyncio
async def test_watch_yields_on_status_change(
    servicer, request_msg, grpc_context, request_manager
):
    """Watch must send a new response when status changes."""
    servicer.set_serving()
    request_msg.service = ""

    received = []

    async def trigger_shutdown():
        await asyncio.sleep(0.1)
        servicer.set_not_serving()

    task = asyncio.create_task(trigger_shutdown())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert received == [SERVING, NOT_SERVING]


@pytest.mark.asyncio
async def test_watch_exits_on_shutdown(servicer, request_msg, grpc_context):
    """set_not_serving() must cause Watch to end the stream."""
    servicer.set_serving()
    request_msg.service = ""

    async def trigger_shutdown():
        await asyncio.sleep(0.05)
        servicer.set_not_serving()

    task = asyncio.create_task(trigger_shutdown())

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert len(received) >= 1
    assert received[-1] == NOT_SERVING


@pytest.mark.asyncio
async def test_watch_handles_client_cancel(servicer, request_msg, grpc_context):
    """Client disconnection must not raise unhandled exceptions."""
    servicer.set_serving()
    request_msg.service = ""

    async def consume_with_cancel():
        gen = servicer.Watch(request_msg, grpc_context)
        await gen.__anext__()
        await gen.aclose()

    await consume_with_cancel()


@pytest.mark.asyncio
async def test_watch_unknown_service(servicer, request_msg, grpc_context):
    """Unknown service: single SERVICE_UNKNOWN, no context.set_code()."""
    servicer.set_serving()
    request_msg.service = "nonexistent.Service"

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [SERVICE_UNKNOWN]
    grpc_context.set_code.assert_not_called()


@pytest.mark.asyncio
async def test_watch_no_duplicate_on_stable_status(
    servicer, request_msg, grpc_context
):
    """Stable status must not yield duplicate responses."""
    servicer.set_serving()
    request_msg.service = ""

    original_interval = servicer.WATCH_POLL_INTERVAL_S
    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []

    async def stop_after_polls():
        await asyncio.sleep(0.2)
        servicer.set_not_serving()

    task = asyncio.create_task(stop_after_polls())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    servicer.WATCH_POLL_INTERVAL_S = original_interval

    assert received == [SERVING, NOT_SERVING]


@pytest.mark.asyncio
async def test_watch_detects_graceful_exit_via_poll(
    servicer, request_msg, grpc_context, request_manager
):
    """Watch must detect request_manager.gracefully_exit on next poll cycle,
    even without _notify_shutdown() (simulates external shutdown signal)."""
    servicer.set_serving()
    request_msg.service = ""

    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []

    async def trigger_graceful_exit():
        await asyncio.sleep(0.1)
        request_manager.gracefully_exit = True

    task = asyncio.create_task(trigger_graceful_exit())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert received[0] == SERVING
    assert received[-1] == NOT_SERVING
```

- [ ] **Step 2: 运行测试验证全部失败 (红)**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pytest tests/test_sglang_health_watch.py -v --timeout=10
```

预期: 大部分测试失败 (当前 Watch 只 yield 一次，不支持持续流)。
- `test_watch_sends_initial_status` 可能通过 (单次 yield 恰好够)
- `test_watch_yields_on_status_change` 失败 (只收到 1 个 response)
- `test_watch_unknown_service` 失败 (`context.set_code` 被调用了)
- 其他超时或断言失败

- [ ] **Step 3: 提交**

```bash
git add grpc_servicer/tests/test_sglang_health_watch.py
git commit -s -m "test(grpc): add SGLang Watch continuous stream tests (red)"
```

---

## Task 3: vLLM Watch 测试 (红)

**Files:**
- Create: `grpc_servicer/tests/test_vllm_health_watch.py`

- [ ] **Step 1: 编写 vLLM Watch 全部 7 个测试**

创建 `grpc_servicer/tests/test_vllm_health_watch.py`:

```python
# SPDX-License-Identifier: Apache-2.0
"""Tests for VllmHealthServicer Watch() continuous streaming."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from grpc_health.v1 import health_pb2

from smg_grpc_servicer.vllm.health_servicer import VllmHealthServicer

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN


@pytest.fixture
def async_llm():
    mock = MagicMock()
    mock.check_health = AsyncMock()
    return mock


@pytest.fixture
def servicer(async_llm):
    return VllmHealthServicer(async_llm)


@pytest.mark.asyncio
async def test_watch_sends_initial_serving(servicer, request_msg, grpc_context):
    """Watch must immediately send SERVING when engine is healthy."""
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)
        if len(received) == 1:
            servicer.set_not_serving()

    assert received[0] == SERVING


@pytest.mark.asyncio
async def test_watch_yields_on_engine_failure(
    servicer, request_msg, grpc_context, async_llm
):
    """Watch must send NOT_SERVING when check_health() starts failing."""
    request_msg.service = ""
    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []
    poll_count = 0

    original_check = async_llm.check_health

    async def check_health_with_failure():
        nonlocal poll_count
        poll_count += 1
        if poll_count >= 3:
            raise Exception("engine dead")
        await original_check()

    async_llm.check_health = AsyncMock(side_effect=check_health_with_failure)

    async def stop_eventually():
        await asyncio.sleep(0.5)
        servicer.set_not_serving()

    task = asyncio.create_task(stop_eventually())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert SERVING in received
    assert NOT_SERVING in received
    serving_idx = received.index(SERVING)
    not_serving_idx = received.index(NOT_SERVING)
    assert serving_idx < not_serving_idx


@pytest.mark.asyncio
async def test_watch_exits_on_shutdown(servicer, request_msg, grpc_context):
    """set_not_serving() must wake Watch and end the stream."""
    request_msg.service = ""

    async def trigger_shutdown():
        await asyncio.sleep(0.05)
        servicer.set_not_serving()

    task = asyncio.create_task(trigger_shutdown())

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert len(received) >= 1
    assert received[-1] == NOT_SERVING


@pytest.mark.asyncio
async def test_watch_handles_client_cancel(servicer, request_msg, grpc_context):
    """Client disconnection must not raise."""
    request_msg.service = ""

    async def consume_with_cancel():
        gen = servicer.Watch(request_msg, grpc_context)
        await gen.__anext__()
        await gen.aclose()

    await consume_with_cancel()


@pytest.mark.asyncio
async def test_watch_unknown_service(servicer, request_msg, grpc_context):
    """Unknown service: single SERVICE_UNKNOWN, no context.set_code()."""
    request_msg.service = "fake.Service"

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [SERVICE_UNKNOWN]
    grpc_context.set_code.assert_not_called()


@pytest.mark.asyncio
async def test_watch_no_duplicate_on_stable_status(
    servicer, request_msg, grpc_context
):
    """Stable SERVING must not yield duplicates across poll cycles."""
    request_msg.service = ""
    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []

    async def stop_after_polls():
        await asyncio.sleep(0.2)
        servicer.set_not_serving()

    task = asyncio.create_task(stop_after_polls())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert received == [SERVING, NOT_SERVING]


@pytest.mark.asyncio
async def test_watch_shutdown_overrides_healthy(
    servicer, request_msg, grpc_context, async_llm
):
    """After set_not_serving(), Watch returns NOT_SERVING even if
    check_health() would succeed."""
    servicer.set_not_serving()
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [NOT_SERVING]
    async_llm.check_health.assert_not_awaited()
```

- [ ] **Step 2: 运行测试验证失败 (红)**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pytest tests/test_vllm_health_watch.py -v --timeout=10
```

预期: 大部分测试失败 (同 SGLang)。

- [ ] **Step 3: 提交**

```bash
git add grpc_servicer/tests/test_vllm_health_watch.py
git commit -s -m "test(grpc): add vLLM Watch continuous stream tests (red)"
```

---

## Task 4: 实现 HealthWatchMixin

**Files:**
- Create: `grpc_servicer/smg_grpc_servicer/health_watch.py`

- [ ] **Step 1: 创建 health_watch.py**

创建 `grpc_servicer/smg_grpc_servicer/health_watch.py`:

```python
# SPDX-License-Identifier: Apache-2.0
"""Shared Watch() continuous streaming for gRPC health servicers."""

import asyncio
import logging
from collections.abc import AsyncIterator

import grpc
from grpc_health.v1 import health_pb2

logger = logging.getLogger(__name__)


class HealthWatchMixin:
    """Continuous Watch() streaming for gRPC health servicers.

    Implements the gRPC Health Checking Protocol Watch RPC as a long-lived
    server-streaming response that sends updates on status change.

    Subclasses must:
    1. Call self._init_watch() in __init__
    2. Implement _compute_watch_status(service_name) -> ServingStatus
    3. Implement _is_shutting_down() -> bool
    4. Call self._notify_shutdown() in set_not_serving()
    """

    WATCH_POLL_INTERVAL_S = 5.0

    def _init_watch(self) -> None:
        """Initialize Watch state. Must be called in subclass __init__.

        Note: on Python 3.10-3.11, asyncio.Event() captures the running
        event loop at construction time. Both SGLang and vLLM construct
        their servicers within the async server context (verified against
        smg sglang/server.py and vllm grpc_server.py), so this is safe.
        Python 3.12+ removed the loop binding entirely.
        """
        self._watch_shutdown_event = asyncio.Event()

    def _notify_shutdown(self) -> None:
        """Wake all Watch streams to detect shutdown immediately.
        Must be called in subclass set_not_serving()."""
        self._watch_shutdown_event.set()

    def _compute_watch_status(self, service_name: str) -> int:
        """Compute current health status for the given service.

        Must not call context.set_code() -- that would pollute the
        streaming response. Return a ServingStatus enum value instead.

        May be overridden as async def for servicers that need I/O
        (e.g., VllmHealthServicer calls await async_llm.check_health()).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _compute_watch_status()"
        )

    def _is_shutting_down(self) -> bool:
        """Return True if the server is shutting down."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _is_shutting_down()"
        )

    async def _resolve_watch_status(self, service_name: str) -> int:
        """Call _compute_watch_status, handling both sync and async impls."""
        result = self._compute_watch_status(service_name)
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def Watch(
        self,
        request: health_pb2.HealthCheckRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[health_pb2.HealthCheckResponse]:
        """gRPC Health Watch -- continuous streaming implementation.

        Behavior per gRPC Health Checking Protocol:
        - Immediately sends the current serving status
        - Sends a new message whenever status changes
        - Stream ends on server shutdown or client cancellation

        Deviation from spec: for unknown services, the stream sends
        SERVICE_UNKNOWN once then exits. The spec says to keep the stream
        open for dynamic service registration, but smg services are
        statically defined and never registered at runtime.
        """
        service_name = request.service
        logger.debug("Health watch request for service: '%s'", service_name)

        last_status = None
        try:
            while True:
                status = await self._resolve_watch_status(service_name)

                if status != last_status:
                    yield health_pb2.HealthCheckResponse(status=status)
                    last_status = status

                if self._is_shutting_down():
                    return

                if status == health_pb2.HealthCheckResponse.SERVICE_UNKNOWN:
                    return

                try:
                    await asyncio.wait_for(
                        self._watch_shutdown_event.wait(),
                        timeout=self.WATCH_POLL_INTERVAL_S,
                    )
                except asyncio.TimeoutError:
                    pass

        except asyncio.CancelledError:
            logger.debug(
                "Health watch cancelled by client for service: '%s'",
                service_name,
            )
```

- [ ] **Step 2: ruff 检查**

```bash
cd ~/NVIDIA/smg
ruff check grpc_servicer/smg_grpc_servicer/health_watch.py
ruff format grpc_servicer/smg_grpc_servicer/health_watch.py
```

预期: 无 lint 错误。

- [ ] **Step 3: 提交**

```bash
git add grpc_servicer/smg_grpc_servicer/health_watch.py
git commit -s -m "feat(grpc): add HealthWatchMixin for continuous Watch streaming"
```

---

## Task 5: 集成 SGLangHealthServicer

**Files:**
- Modify: `grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py`

- [ ] **Step 1: 修改 sglang/health_servicer.py**

对 `grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py` 做以下修改:

**a) 添加 import 和模块级常量** (文件顶部 imports 后):

```python
from smg_grpc_servicer.health_watch import HealthWatchMixin

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN
```

**b) 修改类声明** (第 18 行):

```python
# 从:
class SGLangHealthServicer(health_pb2_grpc.HealthServicer):
# 改为:
class SGLangHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer):
```

**c) 在 `__init__` 末尾添加** (第 52 行 `logger.info(...)` 之前):

```python
        self._init_watch()
```

**d) 在 `set_not_serving()` 中添加** (第 63 行之后，`logger.info(...)` 之前):

```python
        self._notify_shutdown()
```

**e) 删除整个 `Watch()` 方法** (第 142-168 行)

**f) 添加两个新方法** (在 `Check()` 方法之后):

```python
    def _is_shutting_down(self) -> bool:
        return self.request_manager.gracefully_exit

    def _compute_watch_status(self, service_name: str) -> int:
        """Sync status computation -- no I/O needed."""
        if self.request_manager.gracefully_exit:
            return NOT_SERVING

        if service_name == self.OVERALL_SERVER:
            return self._serving_status.get(self.OVERALL_SERVER, NOT_SERVING)

        if service_name == self.SGLANG_SERVICE:
            base_status = self._serving_status.get(
                self.SGLANG_SERVICE, NOT_SERVING
            )
            if base_status != SERVING:
                return base_status
            time_since = (
                time.time() - self.request_manager.last_receive_tstamp
            )
            if (
                time_since > 30
                and len(self.request_manager.rid_to_state) > 0
            ):
                logger.warning(
                    "Scheduler not responsive (%.1fs, %d pending)",
                    time_since,
                    len(self.request_manager.rid_to_state),
                )
                return NOT_SERVING
            return SERVING

        return SERVICE_UNKNOWN
```

- [ ] **Step 2: ruff 检查**

```bash
cd ~/NVIDIA/smg
ruff check grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py
ruff format grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py
```

- [ ] **Step 3: 运行 SGLang 测试 (绿)**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pytest tests/test_sglang_health_watch.py -xvs --timeout=30
```

预期: 7/7 通过。

- [ ] **Step 4: 提交**

```bash
git add grpc_servicer/smg_grpc_servicer/sglang/health_servicer.py
git commit -s -m "feat(grpc): integrate HealthWatchMixin into SGLangHealthServicer"
```

---

## Task 6: 集成 VllmHealthServicer

**Files:**
- Modify: `grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py`

- [ ] **Step 1: 修改 vllm/health_servicer.py**

对 `grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py` 做以下修改:

**a) 添加 import 和模块级常量** (现有 imports 后，`logger = ...` 之前):

```python
from smg_grpc_servicer.health_watch import HealthWatchMixin

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN
```

**b) 修改类声明** (第 21 行):

```python
# 从:
class VllmHealthServicer(health_pb2_grpc.HealthServicer):
# 改为:
class VllmHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer):
```

**c) 在 `__init__` 末尾添加** (第 47 行 `logger.info(...)` 之前):

```python
        self._init_watch()
```

**d) 在 `set_not_serving()` 中添加** (第 51 行之后，`logger.info(...)` 之前):

```python
        self._notify_shutdown()
```

**e) 删除整个 `Watch()` 方法** (第 92-131 行)

**f) 添加两个新方法** (在 `Check()` 方法之后):

```python
    def _is_shutting_down(self) -> bool:
        return self._shutting_down

    async def _compute_watch_status(
        self, service_name: str
    ) -> int:
        """Async status computation -- delegates to check_health()."""
        if self._shutting_down:
            return NOT_SERVING

        if service_name in (self.OVERALL_SERVER, self.VLLM_SERVICE):
            try:
                await self.async_llm.check_health()
                return SERVING
            except Exception:
                logger.debug(
                    "Health watch check failed for '%s'",
                    service_name,
                    exc_info=True,
                )
                return NOT_SERVING

        return SERVICE_UNKNOWN
```

- [ ] **Step 2: ruff 检查**

```bash
cd ~/NVIDIA/smg
ruff check grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py
ruff format grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py
```

- [ ] **Step 3: 运行全部测试 (绿)**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pytest tests/ -xvs --timeout=30
```

预期: 14/14 通过 (SGLang 7 + vLLM 7)。

- [ ] **Step 4: 提交**

```bash
git add grpc_servicer/smg_grpc_servicer/vllm/health_servicer.py
git commit -s -m "feat(grpc): integrate HealthWatchMixin into VllmHealthServicer"
```

---

## Task 7: Lint, 版本号, 最终验证

**Files:**
- Modify: `grpc_servicer/pyproject.toml` (version bump)

- [ ] **Step 1: 全量 ruff 检查**

```bash
cd ~/NVIDIA/smg
ruff check grpc_servicer/
ruff format --check grpc_servicer/
```

预期: 无错误。如果有，修复后重新运行。

- [ ] **Step 2: 版本号升级**

在 `grpc_servicer/pyproject.toml` 中将 `version = "0.5.1"` 改为 `version = "0.6.0"`
(minor bump: 新功能，向后兼容)。

- [ ] **Step 3: 全量测试**

```bash
cd ~/NVIDIA/smg/grpc_servicer
pytest tests/ -xvs --timeout=30
```

预期: 14/14 通过。

- [ ] **Step 4: 验证 Check() 无回归**

手动确认: 从 `vllm` 仓库运行现有 Check 测试。

注意: `test_grpc_health.py` 由 vllm PR #38016 引入，当前 main 上不存在。
如果 PR #38016 尚未合并，跳过此步骤 (Check() 未修改，仅类继承链变了，
通过 SGLang/vLLM Watch 测试即可验证无回归)。

```bash
cd ~/NVIDIA/vllm
# 仅在 vllm PR #38016 已合并后执行:
pytest tests/entrypoints/test_grpc_health.py -xvs -k "check" --timeout=30
```

预期: 所有 Check 相关测试通过 (8 个)。

- [ ] **Step 5: 提交版本号变更**

```bash
git add grpc_servicer/pyproject.toml
git commit -s -m "chore(grpc): bump smg-grpc-servicer to 0.6.0"
```

---

## Task 8: E2E 验证 (Nebius pod)

**环境:** `kubectl --kubeconfig ~/NebiusKubeconfig -n honglin exec -it honglin-grpc-dev -- bash`

- [ ] **Step 1: 在 pod 中安装**

```bash
# 在 pod 中
cd /workspace
git clone https://github.com/V2arK/smg.git --branch feat/grpc-watch-continuous-stream
cd smg
pip install -e crates/grpc_client/python/
pip install -e grpc_servicer/[test]
```

- [ ] **Step 2: 运行单元测试 (x86 验证)**

```bash
cd /workspace/smg/grpc_servicer
pytest tests/ -xvs --timeout=30
```

预期: 14/14 通过。

- [ ] **Step 3: E2E -- vLLM gRPC server Watch 测试**

```bash
# 终端 1: 启动 vLLM gRPC server
pip install vllm
python -m vllm.entrypoints.grpc_server \
    --model facebook/opt-125m \
    --port 50051 \
    --enforce-eager \
    --gpu-memory-utilization 0.3 \
    --max-model-len 512

# 终端 2: Watch 测试
# Watch 应该持续流 (不会在 1 个 response 后断开)
timeout 10 grpcurl -plaintext localhost:50051 grpc.health.v1.Health/Watch
# 预期: 收到 {"status":"SERVING"}，流保持打开直到 timeout

# Check 测试 (无回归)
grpcurl -plaintext localhost:50051 grpc.health.v1.Health/Check
# 预期: {"status":"SERVING"}

# SIGTERM shutdown 测试
kill -TERM $(pgrep -f "grpc_server.*opt-125m")
# 在 Watch 流中应该看到 NOT_SERVING 然后流结束
```

- [ ] **Step 4: 记录 E2E 结果**

将结果填入 PR description 的 Test Plan 表格中。

---

## Task 9: 推送并创建 PR

- [ ] **Step 1: 推送到 fork**

```bash
cd ~/NVIDIA/smg
git push -u myfork feat/grpc-watch-continuous-stream
```

- [ ] **Step 2: 从 fork 创建 PR 到 upstream**

使用 smg 的 PR 模板 (Problem, Solution, Changes, Test Plan):

```bash
gh pr create \
    --repo lightseekorg/smg \
    --head V2arK:feat/grpc-watch-continuous-stream \
    --title "feat(grpc): implement continuous Watch streaming for health servicers" \
    --body "$(cat <<'EOF'
## Description

### Problem

`SGLangHealthServicer.Watch()` and `VllmHealthServicer.Watch()` yield once
and close the stream, violating the gRPC Health Checking Protocol which
requires Watch to be a long-lived stream sending updates on status change.

Follow-up from #885 (merged) and vllm-project/vllm#38016.

### Solution

Add `HealthWatchMixin` providing the Watch loop skeleton (while-loop,
yield-on-change, shutdown/cancel exit, poll/event wait). Both servicers
implement `_compute_watch_status()` and `_is_shutting_down()`.

Also fixes SGLang Watch `context.set_code()` / `context.set_details()`
pollution bug on streaming responses.

## Changes

- New: `smg_grpc_servicer/health_watch.py` (HealthWatchMixin)
- Modified: `sglang/health_servicer.py` (integrate mixin, delete old Watch)
- Modified: `vllm/health_servicer.py` (integrate mixin, delete old Watch)
- New: `grpc_servicer/tests/` (14 unit tests, TDD)
- Modified: `pyproject.toml` (test deps, version bump to 0.6.0)

## Test Plan

Unit tests: `cd grpc_servicer && pytest tests/ -xvs`

| # | Test | Result |
|---|------|--------|
| ... | ... | ... |

E2E verified on Nebius H200 MIG pod with facebook/opt-125m.
EOF
)"
```

- [ ] **Step 3: 等待 CI**

```bash
gh pr checks --repo lightseekorg/smg
```

检查: `pre-commit`, `python-lint`, `grpc-proto-build-check`, `dco-check`
