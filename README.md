# 纸纤维近红外解混

清屿再生纸原料实验线的纯后端工作流。采集五个非负波段反射率，识别混合原料的谱形变化和难分离试样。把谱基、每个包料的成分权重和待复扫袋号交给原料质检。

## 本机启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18235/healthz
curl --fail http://127.0.0.1:18235/api/workflow
```

直接访问 API 使用端口 19235，通过网关使用 18235，PostgreSQL 映射至 17735。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `recovered-fiber-m04.csv` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-fiber-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/fiber-spectra` 定位 `recovered-fiber-m04.csv`。自有批次通过 `POST /api/fiber-spectra` 以名称和 JSON 行导入。CSV 文件通过 `POST /api/fiber-spectra/csv?name=<文件名>` 上传，请求类型为 `text/csv`。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。通过 `GET /api/runs/{id}/triage` 分页取得待复核项。
5. 审核员检查 非负矩阵分解 NMF 指标 `relative_error`。门槛为 ≤ 0.08，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18235/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-fiber-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 班次复扫排班（方向分组与名额）

每个班次对同批料包的复扫名额有限。成功解混结果的每条记录现在带五个波段的**有符号残差** `residual_vector`（`观测 − 重构`，与 `residual_magnitude` 幅度）。排班规则在 `backend/src/domain/rescan.py`：

1. **方向分组**：残差向量归一化为带符号方向（保留各波段正负号）；两袋方向夹角 ≤ `angle_tolerance_degrees`（默认 15°）即连边，阈值图的连通分量即为一组，允许夹角关系链式传递。零残差袋没有方向，不进组、不计覆盖，也不会被新选入。
2. **名额择优**：在 `quota` 内先让被覆盖的组数最多；覆盖组数相同时，让入选袋的残差幅度之和最大（每组先取最强代表，余位按幅度全局补选，并列按袋号确定性排序）。
3. **换新解混结果重算**：对同一 `shift_id` 用新的成功 `run_id` 再提交 `POST /api/shift-rescans/plans` 即生成下一版本安排；旧版本置为 `superseded`、其未开扫派单置为 `revoked`。已确认开扫的袋作为 `carried` 派单带入新版本，继续做、照扣名额；覆盖一律按新分组计算。
4. **改派与开扫并发**：重算/撤销与开扫按班次行锁串行化。先提交的开扫保留（其台账行与开扫时的原分组快照挂在新版本的 carried 派单上）；已撤/已取代安排上的开扫返回 `409 arrangement_withdrawn`，不写台账、不扣名额；同一 `Idempotency-Key`、同一 assignment 或同一袋的重试返回原开扫记录（响应 `reused=true`，首次为 201、重放为 200），数据库另有 `(shift_id, bag_id)` 与 `(shift_id, idempotency_key)` 唯一约束兜底。
5. **工位回读**：`GET /api/shift-rescans/plans/current?shift_id=` 回读当班最新安排，每个已开扫袋内嵌 `original_group`（开扫时刻的分组快照）；`GET /api/shift-rescans/plans/{plan_id}` 回读任一版本的完整分组，`GET /api/shift-rescans/scan-starts/{start_id}` 回读单次开扫及其原分组。

```bash
# 分析员依据某次成功 run 生成/重算当班安排（同一 shift_id 每次提交产生新版本）
curl --fail http://127.0.0.1:18235/api/shift-rescans/plans \
  -H "Authorization: Bearer <analyst-token>" -H 'Content-Type: application/json' \
  -d '{"shift_id":"2026-12-01-day","run_id":"<run-uuid>","quota":12,"angle_tolerance_degrees":15}'

# 工位回读当班安排（含已开扫袋的开扫时原分组）
curl --fail "http://127.0.0.1:18235/api/shift-rescans/plans/current?shift_id=2026-12-01-day" \
  -H "Authorization: Bearer <token>"

# 确认开扫；重试携带同一 Idempotency-Key 不会重复扣名额
curl --fail -X POST \
  "http://127.0.0.1:18235/api/shift-rescans/assignments/<assignment-uuid>/start" \
  -H "Authorization: Bearer <analyst-token>" -H 'Idempotency-Key: scan-20261201-001' \
  -H 'Content-Type: application/json' -d '{}'

# 撤销当前安排（已开扫的袋继续保留）；回读班次名额与开扫记录
curl --fail -X POST "http://127.0.0.1:18235/api/shift-rescans/plans/<plan-uuid>/revoke" \
  -H "Authorization: Bearer <analyst-token>"
curl --fail "http://127.0.0.1:18235/api/shift-rescans/shifts/2026-12-01-day" -H "Authorization: Bearer <token>"
```

排班写操作需要 analyst 角色，读接口任意已登录角色。表结构见 `backend/migrations/003_shift_rescans.sql`，事务与锁顺序见 `backend/src/services/shift_rescans.py`。规则与并发测试在 `backend/tests/test_rescan_domain.py`（纯 numpy）和 `backend/tests/test_rescan_flow.py`（真实 PostgreSQL，不可达时自动跳过）；在 `backend/` 下安装 `requirements.txt` 后执行 `python -m pytest tests -q` 即可运行。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `nir_940` | 0–100 |
| `nir_1050` | 0–100 |
| `nir_1200` | 0–100 |
| `nir_1450` | 0–100 |
| `nir_1650` | 0–100 |

调优字段为 `components`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本；`rescan.py` 实现残差方向分组与名额择优。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询；班次复扫对应 `shift_rescans` 同名四件套与 `migrations/003_shift_rescans.sql`。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发可在宿主机运行 Python 3.11。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
