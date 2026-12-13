# BTC ETF + SOPR 量化策略与 Telegram 机器人 (Strategy-etf)

基于美国现货比特币 ETF 每日净流入/流出数据与价格成本基准比 (`sopr_28ma`) 的量化交易策略，以及自动化 Telegram 监控推送系统。

## 架构概览

项目采用**回测与实盘共用同一套策略引擎**的模块化结构：

```text
Strategy-etf/
├── bot.py                          # 每日主入口（支持 --dry-run / --weekly）
├── src/
│   ├── config.py                   # StrategyConfig 统一参数与环境变量加载
│   ├── data/
│   │   ├── binance.py              # BTC 日线直连抓取（不走代理）
│   │   ├── farside.py              # Farside ETF 精准表头解析、异常值剔除、缓存合并与滞后检测
│   │   ├── hyperliquid.py          # Hyperliquid 真实持仓 + 资金费率/OI 实时上下文（直连）
│   │   └── sentiment.py            # Alternative.me 恐惧贪婪指数（直连）
│   ├── strategy/
│   │   ├── indicators.py           # 统一指标计算 (fillna(0.0))、AHR999、ETF 连续流向统计
│   │   ├── signals.py              # SignalType 枚举与信号决策引擎（含滞后熔断 & 费率预警）
│   │   └── risk.py                 # 开仓 SL/TP 锁定、跨日插针检查 (T-1 + T)、Hyperliquid 故障保护
│   ├── execution/
│   │   ├── state.py                # trade_state.json 状态持久化
│   │   └── ledger.py               # data/ledger.csv 每日台账与周报图表生成
│   └── notify/
│       └── telegram.py             # Telegram HTML 渲染、纯文本自动重试与图片推送
├── scripts/
│   └── backtest_compare.py         # Phase 2 全样本 / 样本内 / 真实样本外回测与参数高原审计
├── docs/
│   ├── phase2_backtest_report.md   # Phase 2 回测审计报告
│   └── phase2_backtest_compare.png # 净值对比图
└── tests/                          # 单元测试套件 (unittest)
```

## Phase 1 关键修复

1. **锁定止损/止盈与跨日插针防护**：开仓时锁定 `locked_sl` / `locked_tp` 与 `entry_date`，不再随当日 ATR 漂移；同时检查昨日完整 K 线与今日实时 K 线，消除 UTC 00:30 运行造成的 23.5 小时止损盲区。
2. **修复 `ZERO FLOW` 判定错配与 `ffill()` 假信号**：统一使用 `SignalType.ZERO_FLOW` 枚举，并将非交易日 ETF 流量改为 `fillna(0.0)`，避免周末/休市无限重复周五信号。
3. **Farside 解析加固与历史缓存保护**：仅匹配包含 `Total` 列与多家 BTC ETF 代码的数据表，禁止缺失时回退到 `cols[-2]`；过滤 `|flow| > $5000M` 异常值（消除误解析累计值）；短表回退抓取时与本地缓存合并而非覆盖；新增数据滞后检测与熔断。
4. **Hyperliquid 故障保护与衍生品上下文**：API 请求失败时显式告警并中止，不再回退读取陈旧本地 `trade_state.json`；免费接入 Hyperliquid 实时年化资金费率与未平仓量 (OI)。
5. **代理隔离与 Telegram HTML 稳定性**：移除全局 `HTTP_PROXY`/`HTTPS_PROXY`，仅向 Farside 传入 `FARSIDE_PROXY`；Telegram 切换为 `HTML` 模式并支持 400 自动降级纯文本重试，失败显式报错。

## Phase 2 样本外回测与策略升级 (`2025-01-01` ~ `2026-12-13`)

在扣除单边 `10 bps`（`0.05%` 手续费 + `0.05%` 滑点）且不计入虚假免费资金费率补贴的严格条件下，实盘与回测对比如下（完整数据见 [phase2_backtest_report.md](docs/phase2_backtest_report.md)）：

| 策略变体 | 全区间收益 | 全区间最大回撤 | 全区间 Sharpe | 样本外 (2026-10~12) 收益 | 样本外 Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BTC_BuyHold` | `-49.40%` | `-65.44%` | `-0.54` | `-43.61%` | `-4.49` |
| `V1_OldLiveBugs` (旧版 Bug 复现) | `-5.71%` | `-25.19%` | `-0.04` | `+3.86%` | `0.89` |
| `V1_Baseline` (修复后基线) | `+16.71%` | `-22.15%` | `0.48` | `+2.64%` | `0.65` |
| **`V2_RevOnly_30M_1.8_3.0` (已采用)** | **`+33.04%`** | **`-17.82%`** | **`0.75`** | **`+10.91%`** | **`1.84`** |

**上线升级参数 (`V2_RevOnly_30M_1.8_3.0`)**：
- 过滤 `< $30M` 的 ETF 日内噪音 (`etf_flow_min_abs_m = 30.0`)
- 止损 `1.8x ATR`、止盈 `3.0x ATR`，围绕中心 `3×3` 参数邻域 **9/9 (100%) 稳定盈利**
- 明确反转信号允许平旧开新 (`exit_on_reversal = True`)，分歧信号保持现有锁定止损不强平 (`exit_on_conflict = False`)

## 本地运行与测试

```bash
# 运行单元测试
python -m unittest discover -s tests -v

# 干跑演练（不修改状态/台账，不发送真实 Telegram 消息）
python bot.py --dry-run

# 预览周报图表生成
python bot.py --dry-run --weekly

# 运行 Phase 2 多窗口回测对比
python scripts/backtest_compare.py
```

## GitHub Actions Secret 配置

在 **Settings -> Secrets and variables -> Actions** 中配置：
1. `TG_BOT_TOKEN`: Telegram Bot Token (来自 @BotFather)
2. `TG_CHAT_ID`: Telegram Chat ID (来自 @userinfobot)
3. `HYPERLIQUID_WALLET` *(可选)*: Hyperliquid 链上钱包地址 (`0x...`)

工作流由外部稳定 Cron 服务通过 `repository_dispatch` (`trigger-daily-bot`) 或手动 `workflow_dispatch` 触发；每日运行结果自动记录至 `data/ledger.csv`，每周日自动附带发送 45 日走势与 ETF 资金流图表。
