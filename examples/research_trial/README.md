# 科研试用工作流

安装本仓库wheel后，从任意工作目录运行：

```bash
python /path/to/examples/research_trial/run_workflows.py --case all --output /tmp/acoustics-workflows
```

三个流程：2D小场声场与TL、解析直达路径、Kraken闭波导模态与声场。输出NPZ、输入/provenance JSON、PNG和逐项验证记录。无需导入tests或报告脚本。

这里的Kraken案例是两端压力释放的有损闭波导，使用显式closed_depth_modes与Hankel合成，并与独立镜像格林函数比较。它不是开放Pekeris半空间验证，也不关闭完整开放谱或连续谱要求。两个2D流程仅覆盖既有100/200m直达点。

实际验收与限制见[本轮执行报告](../../docs/development/current_status.md)。原失败与缺失独立参考单独登记。
