# rc5 安装和验收

按根 README 在仓库外新建虚拟环境，断网安装 dist/humanoiddojo-0.1.0rc5-py3-none-any.whl。轻量 CLI 无模型包依赖；CPU 转换依赖另行按固定 URL 下载，仅在临时容器中安装。

```bash
python -I -B tools/check_candidate.py
python -I -B tools/test_dataset_v4.py
python -I -B tests/test_methods_cli.py
python -I -B tests/test_conversion_boundaries.py
```

转换语义回归 tests/test_conversion_semantics.py 需要转换环境的三份依赖，应在同样的隔离容器内执行；不要求宿主安装它们。真实转换操作见 PSI0-QUICKSTART.md。CPU 边界测试不等同于 GPU、训练或全任务验证。
