# FreshAI

面向社区生鲜零售的动态定价辅助系统。基于 FreshRetailNet-LT 真实生鲜零售数据训练一次需求模型（生产端），之后只把进价、保质期、库存等作为**输入参数**做定价与仿真（消费端），换参数不重新训练模型，并提供本地定价工作台。

## 主要功能

- **需求模型**：LightGBMRegressor，根据价格倍数与商品、门店、日历、天气、活动等上下文预测销量。
- **动态定价**：在允许的价格范围内按 0.01 元（分）枚举候选价，按计划期预计价值选择当日建议价格；批次库存按先到期先卖处理，到期未售部分计为过期损失。
- **对照仿真**：固定原价 vs 动态定价，在相同固定模型、库存规则和成本会计下比较收入、过期、毛利润等指标，支持用命令行临时覆盖输入参数。
- **本地桌面定价工作台**：Tkinter 桌面窗口应用，可打包为独立应用目录（`dist/FreshAI/FreshAI.exe`，依赖在同目录 `_internal` 中）；选择商品与日期、填写价格和库存条件后给出建议售价、预计销量和候选价格对比；右上角“设置 → 模型”显示固定模型信息。
- **可复现工程**：配置文件、分层代码、37 个单元测试和数据校验脚本。

## 目录结构

```text
.github/workflows/release.yml  GitHub Actions 自动打包与 Release 发布
configs/
  train.json              生产端训练配置
  pricing.json            消费端定价与仿真配置（含工作台默认输入）
data/                     下载的原始数据（不入库）
  raw/                    FreshRetailNet-LT 原始 Parquet
resources/                固定模型与测试上下文（随仓库提交，供应用与自动打包直接使用）
  model/                  model.joblib、metadata.json、feature_importance.csv
  test_context.parquet    测试期上下文
src/
  data.py                 下载校验、读取、序列选择、时间切分
  features.py             特征构建（训练与推理共用）
  models/train.py         生产端：训练一次并保存需求模型
  models/demand.py        消费端：只加载固定模型做预测
  pricing/
    config.py             定价输入参数与候选价生成
    inventory.py          批次库存（先到期先卖、每日过期）
    optimizer.py          候选价枚举与计划期价值决策
    simulation.py         固定价 vs 动态价对照仿真
    experiment.py         实验入口逻辑、结果落盘
  utils.py                路径、JSON 读写与可复现性元数据
app/
  service.py              工作台业务逻辑
  gui.py                  本地桌面界面（Tkinter）
run_app.py                桌面应用入口（支持 --check 自检）
scripts/
  download.py             下载并校验数据
  train.py                生产端训练
  simulate.py             消费端对照仿真
  build_exe.py            用 PyInstaller 打包为 FreshAI 应用目录
tests/                    单元测试
artifacts/                模型与实验输出（不入库）
build/、dist/             打包中间文件与生成的 exe（不入库）
```

## 运行环境与安装

Python 3.11（开发时使用 conda 环境 `freshai`），依赖见 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
```

主要依赖：pandas、NumPy、LightGBM、scikit-learn、joblib、PyArrow、requests；桌面界面使用 Python 标准库自带的 Tkinter，不需要浏览器、Node.js 或外部 CDN。打包 exe 另需 PyInstaller，见 `requirements-build.txt`：

```bash
python -m pip install -r requirements-build.txt
```

## 数据来源

- 数据集：FreshRetailNet-LT（Dingdong-Inc 公开的真实生鲜零售数据）
  - 项目主页：<https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT>
  - 许可：CC BY 4.0
  - 论文：<https://arxiv.org/abs/2505.16319>
- 已校验文件（保存在 `data/raw/`，不纳入 Git）：

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `train.parquet` | 315,398,578 | `e744c537ed16a8254c50f8456de7c5614866d4d8b6787e3cc3b67be02ea2f1e3` |
| `eval.parquet` | 2,009,424 | `370ca7f995d2a059744e1659eb681e60db694bec2f80a84252426afdd2b6d626` |

- 训练集共 7,869,549 行、770 天（2023-06-05 至 2025-07-13）、22,939 条门店—商品序列，涉及 1057 家门店、576 个生鲜商品。
- 字段：门店与商品层级、日期、日销量（做过全局缩放，不是原始件数）、折扣（1.0 为原价）、6–22 点断货小时数、节假日、活动、降水、温度、湿度、风力。
- **数据里没有**绝对价格、进价、保质期天数、真实库存量。进价占比、保质期、库存、持有成本等全部作为输入参数，在 `configs/pricing.json` 中显式给出，可随时修改。

## 使用流程

### 1. 下载并校验数据

```bash
python scripts/download.py
# 或只下载单个划分 / 强制重下
python scripts/download.py --splits train
python scripts/download.py --force
```

下载后校验字节数与 SHA-256，保存在 `data/raw/`。

### 2. 生产端：训练一次需求模型

```bash
python scripts/train.py --config configs/train.json
```

- 固定选取 120 条门店—商品序列（按行数从多到少、至少 400 行）。
- 时间切分：Train 至 2025-06-01、Valid 2025-06-02 至 2025-06-15、Test 2025-06-16 至 2025-07-13。
- 仅保留不断货记录（`stock_hour6_22_cnt == 0`），避免把断货造成的低销量当成真实需求不足；剔除断货后训练/验证/测试分别为 52,140 / 723 / 1,551 行。
- 20 个输入特征：城市、门店、管理组、三级品类、商品等 7 个类别特征，以及折扣、对数折扣、节假日、活动、降水、温度、湿度、风力、星期、日、月、周序号、是否周末 13 个数值特征。
- 目标为 `log1p(销量)`，验证集早停得到 122 棵树，再用 Train+Valid 重训固定模型。

输出到 `resources/`（会更新仓库中跟踪的固定模型与测试上下文，供应用和 GitHub Actions 直接使用）：

- `resources/model/model.joblib`：固定下来的 LightGBM 需求模型
- `resources/model/metadata.json`：特征定义、类别取值、训练配置、测试指标、数据校验信息
- `resources/model/feature_importance.csv`
- `resources/test_context.parquet`：测试期完整上下文

需求模型在测试集（仅不断货记录，1,551 行）上的指标：

| 模型 | MAE | RMSE | WMAPE |
| --- | ---: | ---: | ---: |
| LightGBM 需求模型 | 0.610 | 0.915 | 32.5% |
| 训练期序列均值基线 | 0.662 | 0.887 | 35.3% |

模型在 MAE / WMAPE 上优于序列均值基线，RMSE 略差；测试集仅 120 条序列、1,551 行，指标只用于验证流程可用性，不代表广泛泛化能力。

### 3. 消费端：按输入参数运行定价仿真

```bash
python scripts/simulate.py --config configs/pricing.json
# 临时覆盖输入参数，结果写到单独目录（仍不重新训练模型）
python scripts/simulate.py --override inputs.shelf_life_days=4 \
  --override output_dir=artifacts/scenario_c
```

消费端只加载 `model.joblib` 与元数据做预测；`FreshRetailDemandModel` 没有 `fit/train` 方法。修改成本、保质期、库存、折扣上限等输入参数只重跑仿真，不会重新训练模型。

可修改的输入参数：

- `inputs.cost_ratio`：进价占常规售价的比例
- `inputs.shelf_life_days`：到货后还能卖几天
- `inputs.lead_time_days` / `review_period_days` / `safety_stock_days`
- `inputs.initial_inventory_days`：期初库存覆盖天数
- `inputs.regular_price`：常规售价
- `pricing.min_gross_margin_rate`：最低毛利率
- `pricing.price_rules`：价格范围（相对原价的倍数）与货币调价步长（`price_step`，默认 0.01 元，即按分枚举）
- `pricing.planning_horizon_days`：价格决策向前看的天数（默认 7 天）
- `pricing.holding_cost_rate_per_day`：每日持有成本（占常规售价比例）
- `pricing.max_daily_multiplier_change`：可选单日调价幅度上限

输出到 `artifacts/experiment/`：

- `decisions.csv`：逐日逐商品的定价与销售明细
- `summary.csv`：逐商品汇总
- `by_strategy.csv`：固定原价 vs 动态定价的汇总对比
- `metadata.json`：配置快照与可复现性信息

### 4. 本地桌面应用与 exe 打包

从源码启动桌面窗口：

```bash
python run_app.py
```

打包为独立应用目录（推荐，默认方式）：

```bash
python scripts/build_exe.py
# 输出：dist/FreshAI/FreshAI.exe 与同目录下的 _internal/ 文件夹
```

- 目录版启动时不需要解压到临时目录，双击 `dist/FreshAI/FreshAI.exe` 即可运行；分发时需要把整个 `dist/FreshAI` 文件夹一起发送（不能只拷贝 exe）。
- 固定需求模型、测试上下文与 `configs/pricing.json` 都在该目录的 `_internal` 内，运行时不需要浏览器、Python 环境、Node.js 或网络。
- 如需单文件版可用 `python scripts/build_exe.py --onefile`（输出 `dist/FreshAI.exe`），但单文件版运行时必须解压到系统临时目录，个别机器的临时目录受限时会启动失败，因此默认使用目录版。
- 输入区：选择测试期的商品与日期（天气、节假日、历史折扣自动带出），填写原价、进价占比、最低毛利率、现有库存、剩余可售天数、持有成本与计划期。
- 结果区：显示建议售价、价格倍数、今日预计销量、计划期预计价值，以及预计价值靠前的候选价格对比（候选价按分枚举）。
- 右上角“设置 → 模型”：只显示固定模型的基本信息（模型类型、树数、测试 MAE、测试 WMAPE）。
- 后台只加载固定模型、没有训练入口。
- 自检命令：`python run_app.py --check`（或 `FreshAI.exe --check --check-output result.json`），只检查模型与数据能否加载并完成一次定价；`--gui-check` 会短暂创建窗口并计算一次后关闭。

说明：修改源码后需要重新执行 `python scripts/build_exe.py` 生成新的应用目录；修改 `configs/pricing.json` 的输入参数不需要重新训练模型，重新打包或在源码运行时即生效。若 Windows 提示“无法识别的应用”，是未签名的新程序被 SmartScreen 提醒，点击“更多信息 → 仍要运行”即可。

### 5. GitHub Actions 自动打包发布

仓库已配置 [.github/workflows/release.yml](.github/workflows/release.yml)，在 `windows-latest`
上自动安装依赖、校验模型、打包目录版应用、对打包后的 exe 做模型自检，并把整个
`dist/FreshAI` 目录压缩成 `FreshAI-Windows-x64.zip`。

- **手动运行**：GitHub 仓库 → Actions → `Build Windows Release` → Run workflow；
  构建完成后在本次运行的 Artifacts 中下载 `FreshAI-Windows-x64`。
- **发布版本**：推送一个版本标签即可自动生成 GitHub Release 并附加 zip：

  ```bash
  git tag v1.0.0
  git push origin v1.0.0
  ```

- 下载 zip 后解压整个 `FreshAI` 文件夹，双击其中的 `FreshAI.exe`（必须保留同目录的
  `_internal`）。由于未做代码签名，从 GitHub 下载后 Windows 可能提示 SmartScreen，
  点击“更多信息 → 仍要运行”即可。
- 打包只需要仓库里的 `resources/`（固定模型与测试上下文，约 400 KB），不需要下载
  315 MB 原始数据，也不会在 Actions 里重新训练模型。

## 定价决策规则

每个商品每天在允许的价格范围内按货币步长（默认 0.01 元，即按分）枚举候选价（默认范围为原价的 0.5～1.0 倍，单次最多 5,000 个候选价）：

1. 用固定需求模型预测今天在该价格下的需求，以及计划期内（默认 7 天）按原价的需求；
2. 用“先到期先卖”的批次库存模型扣减库存、处理每日过期；
3. 计算目标值：

   ```text
   预计价值 = 售出收入 − 过期报废损失(按进价计) − 持有成本 + 期末剩余库存价值(按进价计)
   ```

4. 取预计价值最大的价格；价值并列时优先选择更接近原价的选项。

约束：

- 最低毛利率：`售价 ≥ 进价 / (1 − 最低毛利率)`，候选价从满足该下限的最小价格开始向上按步长枚举；
- 价格带与步长：由 `price_rules`（`min_multiplier`、`max_multiplier`、`price_step`）限定；
- 候选价必须是 `price_step` 的整数倍，例如按分时价格为 0.01 元的整数倍；
- 可选单日调价幅度上限 `max_daily_multiplier_change`。

仿真时固定价策略始终按原价出售，动态价策略每天调用上面的决策器；两者使用相同的补货规则（到货等待 1 天、每天检查、按覆盖周期预测需求 + 安全库存补货）、相同的期初库存假设与相同的成本会计：

```text
revenue      = Σ 售价 × 销量
cogs         = 进价 × 销量
waste_cost   = 进价 × 过期数量
gross_profit = revenue − cogs − waste_cost − holding_cost
```

期末库存与在途库存单独报告，不计入上述毛利润。

## 默认实验结果

默认输入参数：进价为原价的 70%、最低毛利率 10%、保质期 3 天、期初库存 3 天、到货等待 1 天、每天检查、安全库存 1 天、计划期 7 天、持有成本 0；仿真窗口为 2025-06-16 起 14 天、120 条序列。结果在 `artifacts/experiment/`（不入库）：

| 策略 | 收入 | 过期数量 | 过期成本 | 毛利润 | 平均价格倍数 | 折扣天数占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定原价 | 2832.63 | 361.10 | 252.77 | 597.02 | 1.0000 | 0% |
| 动态定价 | 3033.91 | 171.33 | 119.93 | 685.48 | 0.9350 | 83.7% |

在这个输入假设下，动态定价使过期数量减少约 52.5%、毛利润提高约 14.8%。

### 输入参数敏感性（仅改输入，不重新训练模型）

用同一模型、只改输入参数各跑了 30 条序列的 14 天对照：

| 情景（保质期 / 期初库存 / 检查周期 / 安全库存） | 固定价毛利润 | 动态价毛利润 | 说明 |
| --- | ---: | ---: | --- |
| 2 天 / 4 天 / 2 天 / 2 天 | −477.57 | −442.61 | 高过期风险，动态减少损失 |
| 3 天 / 4 天 / 2 天 / 1.5 天 | −14.68 | +18.03 | 高库存压力，动态由亏转盈 |
| 3 天 / 3 天 / 1 天 / 1 天（默认） | 139.57 | 157.23 | 中等过期风险，动态提高利润 |
| 4 天 / 3 天 / 1 天 / 1 天 | 204.26 | 205.69 | 过期风险较低时，动态仅略增利润 |

因此结论应表述为“在给定输入假设下”，不能把默认情形的收益当成现实门店的实测结论。可用命令行覆盖输入参数复现情景：

```bash
python scripts/simulate.py --override inputs.shelf_life_days=4 \
  --override output_dir=artifacts/scenario_c
```

## 测试

```bash
python -B -m unittest discover -s tests -v
```

共 37 个单元测试，覆盖：

- `PriceRules` / 候选价按分枚举、毛利下限、单日调价限制、候选数量上限；
- 批次库存的先到期先卖、每日过期与副本隔离；
- 定价决策器的约束、并列优先原价、解释明细与调用方库存不变；
- 特征构建、未知类别处理、预测顺序；
- 仿真库存守恒、确定性、不调用训练；配置覆盖与消费端模型无 `fit/train` 方法。

## 已知局限

- 数据里的销量做过全局缩放，没有绝对金额；模块里的价格以“原价倍数”表示，成本用“原价占比”输入，利润也只是同一套相对单位下的结果。
- 进价、保质期、库存、持有成本都是输入假设，不是数据中的真实值。
- 仿真中的需求由同一个固定需求模型在不同价格下预测得到，属于模型内部的反事实推演；没有外部真实价格实验来验证价格响应。
- 需求模型是 LightGBM（决策树集成），不是深度神经网络；也不包含竞品价格、会员行为、天气预测等更多因素。
- 训练和测试仅使用 120 条门店—商品序列，测试集 1,551 条未断货记录，样本有限；模型 RMSE 略差于简单基线。
- 固定价策略的补货也使用同一需求模型，因此两种策略的差异主要来自价格决策本身。
- 工作台是本地单机应用，仅使用测试期的商品与日期，没有登录、权限、实时数据接入与真实用户测试。

## 约束

- **生产端**可以训练/更新模型；**消费端**改参数只改变输入，绝不重新训练模型。
- 需求模型产物里的特征列与类别定义（`metadata.json`）不可在消费端随意改动。
- 数据文件与模型产物体积较大，不纳入 Git（见 `.gitignore`）。
