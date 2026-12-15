# 一键运行全部流程（在项目根目录执行）
# 用法: powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
# 如果你已经激活了正确的 conda/venv 环境，用 "python" 也可以。

$Python = "D:\02-APP\29-anaconda\02-app\envs\ws\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

Write-Host "1/5 预处理数据 ..."
& $Python scripts/prepare_data.py --config config/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "2/5 训练 PointNet ..."
& $Python scripts/train.py --config config/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "3/5 验证集评估 ..."
& $Python scripts/evaluate.py --config config/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "4/5 生成 submission.csv ..."
& $Python scripts/predict.py --config config/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "5/5 生成报告插图 ..."
& $Python scripts/make_figures.py --config config/default.yaml

Write-Host "全部完成。提交文件: outputs/predictions/submission.csv"
