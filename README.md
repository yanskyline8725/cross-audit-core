# Cross-Audit Core

An evidence review pipeline for comparing independent opinions, recording a ruling and exporting a decision package.

两份意见都说可以上线，依据却互相矛盾。要采信哪一条？本项目把材料、意见、对比、裁决和导出分开保存，让复核人能沿着主张找到原始依据。

## 离线演示

需要 Linux 或 WSL Ubuntu、Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。首次安装依赖需要网络。文件锁使用 fcntl，原生 Windows 请切换到 WSL。

```bash
uv sync --locked --extra dev
uv run --no-sync python -m examples.offline
uv run --no-sync python -m pytest -q
```

[示例](examples/offline.py)使用一份[发布标准](examples/policy.md)和两份人工编写的意见。100 次请求中有 7 次失败，超过 5% 的限制。程序使用固定的对比结果，先打印 READY_FOR_REVIEW，再由模拟复核者确认，最后打印生成的 decision_package.json 路径。无需模型密钥或外部知识库。真实决策请由有权限的人复核。

## 自己导入两份意见

在仓库根目录执行，保留同一个 Bash 会话。

```bash
run=$(uv run --no-sync python -m cross_audit init --files examples/policy.md --question "Should we pause?" --slug trial --no-pcl-premises)
uv run --no-sync python -m cross_audit import-opinions --run "$run" --opinion a=examples/a.md --opinion b=examples/b.md
uv run --no-sync python -m cross_audit --help
```

导入完成后检查运行目录中的材料和意见。对比逻辑见 [stage2_compare.py](cross_audit/stage2_compare.py)，裁决状态见 [stage3_ruling.py](cross_audit/stage3_ruling.py)，导出格式见 [decision_package.py](cross_audit/decision_package.py)。导出要求通过审批。数据结构有效无法保证结论正确。

## 数据与限制

- 公开包只含程序、测试和合成材料。运行目录可能含原始文件、路径与意见，请勿直接分享。
- 可选 CLI 适配器可能把材料发给外部服务，使用前检查命令、数据授权与费用。只用可信输入，在隔离环境运行。离线测试未验证第三方在线服务。
- 项目处于原型阶段。开发与测试使用了 AI 工具。采用 [MIT](LICENSE)。
