# 固定模型与测试上下文

本目录下的文件随 Git 仓库提交，应用运行与 GitHub Actions 打包直接使用这里的内容，
不需要重新训练模型，也不需要下载 315 MB 原始数据。

- `model/model.joblib`：在 FreshRetailNet-LT 训练集上训练一次得到的 LightGBMRegressor 需求模型
- `model/metadata.json`：模型特征、类别定义、训练配置、测试集指标
- `model/feature_importance.csv`：特征重要性
- `test_context.parquet`：测试期（2025-06-16 起）的商品—日期上下文，供定价工作台与仿真默认使用

由 `python scripts/train.py --config configs/train.json` 生成（生产端只运行一次）；
消费端和 exe 只加载这些文件做预测，修改定价输入参数不会重新训练模型。

数据来源：FreshRetailNet-LT（Dingdong-Inc，HuggingFace），许可 CC BY 4.0，
<https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT>。
