# 设计: gRPC Health Watch 持续流

**日期**: 2026-03-26
**作者**: Honglin (V2arK)
**状态**: Draft
**仓库**: lightseekorg/smg (主), vllm-project/vllm (延后)

## 背景

### 来源

此任务源于两个关联 PR 的代码审查反馈:

- **smg PR #885** (已合并): 在 `smg-grpc-servicer` 中新增 `VllmHealthServicer`。
审查者 (gemini-code-assist, coderabbitai) 指出 `Watch()` 只 yield 一次就关闭
流，违反 gRPC Health Checking Protocol。
- **vllm PR #38016** (待合并): 在 vllm 的 `grpc_server.py` 中导入 `VllmHealthServicer`。

CatherineSue 批准 smg PR #885 并要求 follow-up PR 实现持续 Watch 流。
Honglin 同意承接。

### 问题

`smg-grpc-servicer` 中的 `SGLangHealthServicer.Watch()` 和
`VllmHealthServicer.Watch()` 都只 yield 一次 response 就关闭流。
[gRPC Health Checking Protocol](https://github.com/grpc/grpc/blob/master/doc/health-checking.md)
要求 Watch 是长生命周期的 server-streaming RPC:

> The server will immediately send back a message indicating the current serving
> status. It will then subsequently send a new message whenever the service's
> serving status changes.

### 影响

- **Kubernetes**: 不受影响。K8s 探针只用 `Check`，不用 `Watch`。
- **监控客户端**: 使用 `Watch` 做持续健康监控的客户端会在第一次 response 后断开，
需要不断重连。
- **协议合规**: 不符合 gRPC health checking spec。

## 范围

### 包含

- smg-grpc-servicer 中的 `SGLangHealthServicer` 和 `VllmHealthServicer`
- 新增 `HealthWatchMixin` 提供共享的 Watch 循环
- Watch 行为的单元测试 (TDD -- 先写测试再实现)
- 修复 SGLang Watch 的 `context.set_code()`/`context.set_details()` 污染 bug

### 不包含

- sglang 仓库中的 `EncoderHealthServicer` (独立关注点，独立 PR)
- vllm 测试更新 (延后到 PR #38016 合并后)
- `Check()` 方法变更 (无需改动)

## 架构

### 方案: HealthWatchMixin

Mixin 类提供 Watch 循环骨架。每个 servicer 实现两个方法:
`_compute_watch_status()` 计算状态，`_is_shutting_down()` 检测 shutdown。

这是 smg-grpc-servicer 包中的第一个 mixin。引入新模式是有意为之:
随着项目增长 (目前两个 health servicer，未来可能更多)，Watch 循环逻辑
(while-loop、yield-on-change、shutdown 退出、cancel 处理、poll/event 等待)
应该只写一次，而不是在每个 servicer 中重复。

### 文件布局

```
smg_grpc_servicer/
  health_watch.py              # 新增: HealthWatchMixin (~70 行)
  sglang/
    health_servicer.py         # 修改: 加 mixin, 提取 _compute_watch_status
  vllm/
    health_servicer.py         # 修改: 加 mixin, 提取 _compute_watch_status
```

不需要新的 `__init__.py` 导出。mixin 是内部实现细节，
仅被两个 health servicer 模块导入。

### 类层次结构

```
HealthWatchMixin           health_pb2_grpc.HealthServicer
        \                       /
         \                     /
  SGLangHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer)
  VllmHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer)
```

MRO 保证 `HealthWatchMixin.Watch()` 优先于 proto 基类的空 `Watch()`。

## 详细设计

### HealthWatchMixin

```python
# smg_grpc_servicer/health_watch.py

import asyncio
import logging
from collections.abc import AsyncIterator

import grpc
from grpc_health.v1 import health_pb2

logger = logging.getLogger(__name__)


class HealthWatchMixin:
    """gRPC health servicer 的持续 Watch() 流实现。

    将 gRPC Health Checking Protocol Watch RPC 实现为长生命周期的
    server-streaming response，在状态变化时发送更新。

    子类必须:
    1. 在 __init__ 中调用 self._init_watch()
    2. 实现 _compute_watch_status(service_name) -> ServingStatus
    3. 实现 _is_shutting_down() -> bool
    4. 在 set_not_serving() 中调用 self._notify_shutdown()
    """

    WATCH_POLL_INTERVAL_S = 5.0

    def _init_watch(self) -> None:
        """初始化 Watch 状态。子类必须在 __init__ 中调用。

        注意: Python 3.10-3.11 中，asyncio.Event() 在构造时会捕获当前
        运行的 event loop。SGLang 和 vLLM 都在 async server 上下文中
        构造 servicer (已对照 smg sglang/server.py 和 vllm grpc_server.py
        验证)，因此是安全的。Python 3.12+ 已移除 loop 绑定。
        """
        self._watch_shutdown_event = asyncio.Event()

    def _notify_shutdown(self) -> None:
        """唤醒所有 Watch 流，使其立即检测到 shutdown。
        子类必须在 set_not_serving() 中调用。"""
        self._watch_shutdown_event.set()

    def _compute_watch_status(self, service_name: str) -> int:
        """计算指定 service 的当前健康状态。

        不得调用 context.set_code() -- 这会污染 streaming response。
        应返回 ServingStatus enum 值。

        可被子类覆盖为 async def，用于需要 I/O 的 servicer
        (如 VllmHealthServicer 需要 await async_llm.check_health())。
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _compute_watch_status()"
        )

    def _is_shutting_down(self) -> bool:
        """返回服务是否正在关闭。"""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _is_shutting_down()"
        )

    async def _resolve_watch_status(self, service_name: str) -> int:
        """调用 _compute_watch_status，自动处理 sync 和 async 两种实现。"""
        result = self._compute_watch_status(service_name)
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def Watch(
        self,
        request: health_pb2.HealthCheckRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[health_pb2.HealthCheckResponse]:
        """gRPC Health Watch -- 持续流实现。

        符合 gRPC Health Checking Protocol 的行为:
        - 立即发送当前服务状态
        - 状态变化时发送新消息
        - 服务端 shutdown 或客户端取消时结束流

        与规范的偏离: 对 unknown service，流发送一次 SERVICE_UNKNOWN
        后退出。规范要求为动态服务注册保持流打开，但 smg 的 service
        是静态定义的，不会在运行时注册。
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

#### 设计决策

`**_resolve_watch_status` 桥接方法**: `_compute_watch_status` 的基础签名是同步的
(`def`，返回 `int`)，匹配 SGLang 的同步状态查询。vLLM 可以覆盖为 `async def`
(返回协程) 因为 `check_health()` 是异步的。桥接方法自动检测并在需要时 await。
这避免了强迫 SGLang 写一个不必要的 `async def` 空壳。

`**asyncio.Event` 用于 shutdown 信号**: Level-triggered (一旦 set，永久保持)。
所有当前和未来的 `wait()` 调用都会立即返回。这对 shutdown 信号是正确的:
即使 Watch 流在 shutdown 信号之后才启动，也能看到它。
`asyncio.Condition` 是错误的选择，因为后来的协程会错过 `notify_all()`。

`**asyncio.wait_for` + timeout**: 在一个 await 中组合两个关注点:
要么 shutdown event 触发 (立即唤醒)，要么轮询间隔到期 (重新检查状态)。
shutdown event 触发后，下一轮循环检测 `_is_shutting_down()` 并退出。

**Unknown service 退出流**: gRPC 规范要求对 unknown service 保持流打开
(用于动态注册)。smg 的 service 是静态定义的，
因此这是一个有意的偏离，在 docstring 中已记录。

`**WATCH_POLL_INTERVAL_S` 作为类常量**: 5 秒。运行时不可配置。
匹配现有 servicer 中类级别常量的模式 (`OVERALL_SERVER`, `VLLM_SERVICE`)。

### SGLangHealthServicer 变更

```python
# sglang/health_servicer.py -- 仅变更部分

from smg_grpc_servicer.health_watch import HealthWatchMixin

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN


class SGLangHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer):

    def __init__(self, request_manager, scheduler_info: dict):
        # ... 现有 init 代码 ...
        self._init_watch()  # 新增

    def set_not_serving(self):
        self._serving_status[self.OVERALL_SERVER] = NOT_SERVING
        self._serving_status[self.SGLANG_SERVICE] = NOT_SERVING
        self._notify_shutdown()  # 新增
        logger.info("Health service status set to NOT_SERVING")

    # Check() -- 无变更

    # Watch() -- 删除 (从 HealthWatchMixin 继承)

    def _is_shutting_down(self) -> bool:  # 新增
        return self.request_manager.gracefully_exit

    def _compute_watch_status(self, service_name: str) -> int:  # 新增
        """同步状态计算 -- 无需 I/O。"""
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

**附带 bug 修复**: 旧的 `Watch()` 调用 `self.Check()`，对 unknown service 会触发
`context.set_code(NOT_FOUND)` 和 `context.set_details()`，污染 streaming context。
新的 `_compute_watch_status()` 返回 `SERVICE_UNKNOWN` 而不接触 `context`，
与 `VllmHealthServicer` 已有的做法一致。

### VllmHealthServicer 变更

```python
# vllm/health_servicer.py -- 仅变更部分

from smg_grpc_servicer.health_watch import HealthWatchMixin

SERVING = health_pb2.HealthCheckResponse.SERVING
NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN


class VllmHealthServicer(HealthWatchMixin, health_pb2_grpc.HealthServicer):

    def __init__(self, async_llm: "AsyncLLM"):
        self.async_llm = async_llm
        self._shutting_down = False
        self._init_watch()  # 新增
        logger.info("Standard gRPC health service initialized")

    def set_not_serving(self):
        self._shutting_down = True
        self._notify_shutdown()  # 新增
        logger.info("Health service status set to NOT_SERVING")

    # Check() -- 无变更

    # Watch() -- 删除 (从 HealthWatchMixin 继承)

    def _is_shutting_down(self) -> bool:  # 新增
        return self._shutting_down

    async def _compute_watch_status(  # 新增 (async -- 需要 await)
        self, service_name: str
    ) -> int:
        """异步状态计算 -- 委托给 check_health()。"""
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

## 测试设计 (TDD)

测试先于实现编写。所有测试必须在新代码下通过，在当前代码下失败。

### 测试位置: smg 仓库

`grpc_servicer` 包目前没有单元测试。此 PR 在包旁新增测试目录:

```
grpc_servicer/
  pyproject.toml             # 新增: [project.optional-dependencies] test
  smg_grpc_servicer/
    ...
  tests/                     # 新目录
    __init__.py
    conftest.py              # 共享 fixtures
    test_sglang_health_watch.py
    test_vllm_health_watch.py
```

**pyproject.toml 新增**:

```toml
[project.optional-dependencies]
vllm = ["vllm>=0.16.0"]
sglang = ["sglang>=0.5.9"]
test = ["pytest>=7.0", "pytest-asyncio>=0.21"]
```

**运行命令**: `cd grpc_servicer && pytest tests/ -xvs`

### 共享 fixtures (conftest.py)

```python
# grpc_servicer/tests/conftest.py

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

### SGLang Watch 测试

```python
# grpc_servicer/tests/test_sglang_health_watch.py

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
    # float("inf") 确保 scheduler 响应时间超时 (30s) 不会触发
    mgr.last_receive_tstamp = float("inf")
    mgr.rid_to_state = {}
    return mgr


@pytest.fixture
def servicer(request_manager):
    return SGLangHealthServicer(
        request_manager=request_manager,
        scheduler_info={"model_path": "test"},
    )


# -- 测试 1: 立即发送初始状态 --

@pytest.mark.asyncio
async def test_watch_sends_initial_status(servicer, request_msg, grpc_context):
    """Watch 必须立即发送当前状态。"""
    servicer.set_serving()
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)
        if len(received) == 1:
            servicer.set_not_serving()

    assert received[0] == SERVING


# -- 测试 2: 状态变化时 yield 新 response --

@pytest.mark.asyncio
async def test_watch_yields_on_status_change(
    servicer, request_msg, grpc_context, request_manager
):
    """Watch 必须在状态变化时发送新 response。"""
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


# -- 测试 3: shutdown 退出流 --

@pytest.mark.asyncio
async def test_watch_exits_on_shutdown(
    servicer, request_msg, grpc_context
):
    """set_not_serving() 必须导致 Watch 结束流。"""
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


# -- 测试 4: 客户端取消干净退出 --

@pytest.mark.asyncio
async def test_watch_handles_client_cancel(
    servicer, request_msg, grpc_context
):
    """客户端断开连接时不得抛出未处理异常。"""
    servicer.set_serving()
    request_msg.service = ""

    async def consume_with_cancel():
        gen = servicer.Watch(request_msg, grpc_context)
        await gen.__anext__()  # 获取第一个 response
        # 模拟客户端取消
        await gen.aclose()

    await consume_with_cancel()  # 不得抛异常


# -- 测试 5: unknown service 发送 SERVICE_UNKNOWN 后退出 --

@pytest.mark.asyncio
async def test_watch_unknown_service(servicer, request_msg, grpc_context):
    """Unknown service: 单次 SERVICE_UNKNOWN，不调 context.set_code()。"""
    servicer.set_serving()
    request_msg.service = "nonexistent.Service"

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [SERVICE_UNKNOWN]
    grpc_context.set_code.assert_not_called()


# -- 测试 6: 状态稳定时不重复发送 --

@pytest.mark.asyncio
async def test_watch_no_duplicate_on_stable_status(
    servicer, request_msg, grpc_context
):
    """状态稳定时不应 yield 重复 response。"""
    servicer.set_serving()
    request_msg.service = ""

    # 缩短轮询间隔以加速测试
    original_interval = servicer.WATCH_POLL_INTERVAL_S
    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []

    async def stop_after_polls():
        await asyncio.sleep(0.2)  # ~4 个轮询周期
        servicer.set_not_serving()

    task = asyncio.create_task(stop_after_polls())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    servicer.WATCH_POLL_INTERVAL_S = original_interval

    # 只有 SERVING (初始) 和 NOT_SERVING (shutdown) -- 无重复
    assert received == [SERVING, NOT_SERVING]


# -- 测试 7: 通过轮询检测 gracefully_exit --

@pytest.mark.asyncio
async def test_watch_detects_graceful_exit_via_poll(
    servicer, request_msg, grpc_context, request_manager
):
    """Watch 必须在下一个轮询周期检测到 request_manager.gracefully_exit，
    即使没有调用 _notify_shutdown() (模拟外部 shutdown 信号)。"""
    servicer.set_serving()
    request_msg.service = ""

    # 缩短轮询间隔
    servicer.WATCH_POLL_INTERVAL_S = 0.05

    received = []

    async def trigger_graceful_exit():
        await asyncio.sleep(0.1)
        # 不调 set_not_serving()，直接设 gracefully_exit --
        # 模拟绕过 servicer 生命周期方法的外部 shutdown 信号。
        request_manager.gracefully_exit = True

    task = asyncio.create_task(trigger_graceful_exit())

    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    await task
    assert received[0] == SERVING
    assert received[-1] == NOT_SERVING
```

### vLLM Watch 测试

```python
# grpc_servicer/tests/test_vllm_health_watch.py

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


# -- 测试 1: 立即发送初始状态 --

@pytest.mark.asyncio
async def test_watch_sends_initial_serving(
    servicer, request_msg, grpc_context
):
    """Watch 必须在引擎健康时立即发送 SERVING。"""
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)
        if len(received) == 1:
            servicer.set_not_serving()

    assert received[0] == SERVING


# -- 测试 2: 引擎故障改变状态 --

@pytest.mark.asyncio
async def test_watch_yields_on_engine_failure(
    servicer, request_msg, grpc_context, async_llm
):
    """Watch 必须在 check_health() 开始失败时发送 NOT_SERVING。"""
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


# -- 测试 3: shutdown 立即退出流 --

@pytest.mark.asyncio
async def test_watch_exits_on_shutdown(
    servicer, request_msg, grpc_context
):
    """set_not_serving() 必须唤醒 Watch 并结束流。"""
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


# -- 测试 4: 客户端取消干净退出 --

@pytest.mark.asyncio
async def test_watch_handles_client_cancel(
    servicer, request_msg, grpc_context
):
    """客户端断开连接时不得抛异常。"""
    request_msg.service = ""

    async def consume_with_cancel():
        gen = servicer.Watch(request_msg, grpc_context)
        await gen.__anext__()
        await gen.aclose()

    await consume_with_cancel()


# -- 测试 5: unknown service --

@pytest.mark.asyncio
async def test_watch_unknown_service(servicer, request_msg, grpc_context):
    """Unknown service: 单次 SERVICE_UNKNOWN，不调 context.set_code()。"""
    request_msg.service = "fake.Service"

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [SERVICE_UNKNOWN]
    grpc_context.set_code.assert_not_called()


# -- 测试 6: 不重复发送 --

@pytest.mark.asyncio
async def test_watch_no_duplicate_on_stable_status(
    servicer, request_msg, grpc_context
):
    """状态稳定的 SERVING 在多个轮询周期中不应重复 yield。"""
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


# -- 测试 7: shutdown 覆盖健康引擎 --

@pytest.mark.asyncio
async def test_watch_shutdown_overrides_healthy(
    servicer, request_msg, grpc_context, async_llm
):
    """set_not_serving() 后，Watch 返回 NOT_SERVING，
    即使 check_health() 会成功。"""
    servicer.set_not_serving()
    request_msg.service = ""

    received = []
    async for response in servicer.Watch(request_msg, grpc_context):
        received.append(response.status)

    assert received == [NOT_SERVING]
    async_llm.check_health.assert_not_awaited()
```

### 测试矩阵


| #   | 测试                                    | SGLang                 | vLLM              | 验证内容                         |
| --- | ------------------------------------- | ---------------------- | ----------------- | ---------------------------- |
| 1   | 立即发送初始状态                              | Y                      | Y                 | 第一次 yield 是当前状态              |
| 2   | 状态变化时 yield 新 response                | Y                      | Y                 | SERVING -> NOT_SERVING 转换    |
| 3   | Shutdown 退出流                          | Y                      | Y                 | set_not_serving() 结束 Watch   |
| 4   | 客户端取消干净退出                             | Y                      | Y                 | 无未处理 CancelledError          |
| 5   | Unknown service 发 SERVICE_UNKNOWN 后退出 | Y                      | Y                 | 单次 yield，不调 context.set_code |
| 6   | 状态稳定不重复发送                             | Y                      | Y                 | 多个轮询周期，一次 yield              |
| 7   | Shutdown 特定边界情况                       | Y (graceful_exit 轮询检测) | Y (shutdown 覆盖健康) | 各 servicer 特有的 shutdown 语义   |


## PR 策略

### PR 1: smg 仓库 (主)

**分支**: `feat/grpc-watch-continuous-stream`
**标题**: `feat(grpc): implement continuous Watch streaming for health servicers`

**变更**:

- 新增: `smg_grpc_servicer/health_watch.py`
- 修改: `smg_grpc_servicer/sglang/health_servicer.py`
- 修改: `smg_grpc_servicer/vllm/health_servicer.py`
- 新增: `grpc_servicer/tests/` (conftest + 2 个测试文件)
- 修改: `grpc_servicer/pyproject.toml` (添加测试依赖)
- 版本号升级: `pyproject.toml`

**测试计划**:

```bash
cd grpc_servicer
pip install -e ".[test]"
pytest tests/ -xvs

# 验证 Check() 行为不变 (无回归)
# Check() 未修改，但类层次结构变了 (加了 mixin)。
# 手动验证: 用更新后的 servicer 运行现有 vllm Check 测试。
```

**提交格式**: `feat(grpc): implement continuous Watch streaming for health servicers`
加 `Signed-off-by:`。不加 `Co-Authored-By: Claude`。

### PR 2: vllm 仓库 (延后)

等 vllm PR #38016 合并且 smg 发布包含 Watch 改动的版本后:

- 更新 `tests/entrypoints/test_grpc_health.py` 中的 Watch 测试
- 升级 smg-grpc-servicer 版本要求

## 实现顺序 (TDD)

1. 编写所有测试文件 (红 -- 测试失败，因为 Watch 仍只 yield 一次)
2. 实现 `health_watch.py` (HealthWatchMixin)
3. 更新 `sglang/health_servicer.py` (集成 mixin)
4. 运行 SGLang 测试 (绿)
5. 更新 `vllm/health_servicer.py` (集成 mixin)
6. 运行所有测试 (绿)
7. 运行 ruff lint + format
8. 验证 `Check()` 行为不变 (已有 Check 测试或手动验证)

## 风险与缓解


| 风险                             | 可能性 | 缓解措施                                                                                       |
| ------------------------------ | --- | ------------------------------------------------------------------------------------------ |
| Watch 循环在未处理异常时泄漏              | 低   | CancelledError 已捕获，所有路径都显式 return                                                          |
| Shutdown event 未触发 (消费者 bug)   | 低   | Watch 仍通过轮询退出: 每 5s 检查 _is_shutting_down()                                                 |
| asyncio.Event 在 event loop 外创建 | 低   | 已验证两个消费者仓库在 async 上下文中构造 servicer。Python 3.12+ 已移除 loop 绑定。已在 _init_watch() docstring 中记录。 |
| 测试因时序问题不稳定                     | 中   | 使用短轮询间隔 (0.05s) 和充裕的 sleep 时间                                                              |
| MRO 与未来基类变更冲突                  | 低   | 标准 Python mixin 模式，广泛理解                                                                    |


