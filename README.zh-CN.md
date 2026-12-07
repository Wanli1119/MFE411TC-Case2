# Case 2 中文运行说明

这项实验问的是：如果只能复查 128 条记录，知道磨盘用了多少次，能不能多找到一些表里标为 1 的记录？每条记录是一行。工艺数据是模型看到的信息，Y 是做完预测后用来核对的标签。

## 在 PyCharm 里运行

用 PyCharm 的 **Open** 打开整个 **Case2_Lab_源码包** 文件夹。到 **Settings → Python → Interpreter** 选择已经装好依赖的解释器。项目内的 data/Cut.csv 要指向获准使用的原始数据。

在窗口顶部的运行选项里选 **Case 2 - Reproduce results**，点绿色三角。底下的 Run 窗口会显示随机测试的 121、117、76，也会显示文件末段的结果。详细表格在 results_local/model_comparison.csv。

如果下拉菜单里没有这项，到 **Run → Edit Configurations** 新建 Python 配置。脚本选 src/run_analysis.py，工作目录选项目文件夹，参数填 --input data/Cut.csv --output results_local。

## 怎么运行

安装 Python 和 requirements.txt 里的依赖，把获准使用的原始 CSV 放在本地的 data 文件夹里。终端进入源码包文件夹，逐行运行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/run_analysis.py --input data/Cut.csv --output results_local
python src/plot_results.py --results results_local/results.json --output figures_local
```

需要中文图时，在最后一条命令后加上 `--language zh --fontfile /path/to/chinese-font.ttf`，并替换成电脑上的中文字体文件路径。两种语言使用同一套分析程序和同一份汇总结果。

## 每个文件做什么

- src/run_analysis.py 负责去重、划分数据、给记录打分和核对标签。
- src/plot_results.py 生成复查流程图与五幅汇总结果图。
- results/model_comparison.csv 可以用 Excel 打开。fixed_budget 表示只查前 128 条。found 表示其中找到了多少条标签为 1 的记录。missed 表示有多少条标签为 1 的记录没进名单。other_flags 是同时进了名单的标签 0 记录数。
- results/results.json 还保存了原始和去重后的条数、随机划分和模型权重。

随机测试时，全部字段、只用磨盘计数、去掉磨盘计数三组各查 128 条，分别找到 121、117、76 条标签为 1 的记录。文件末段另做检验。原始数据和老师的案例材料只在获准的本地位置使用。
