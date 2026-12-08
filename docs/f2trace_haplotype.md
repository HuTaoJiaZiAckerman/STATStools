# f2trace_haplotype

## 功能说明

利用 SHAPEIT2 定相结果和系谱追溯 F2 在每个 SNP 继承的 F1 单倍型，复现 R 脚本的 F2RecodedByF1。

## 输入要求

haps 是单条染色体的 SHAPEIT2 haps 文件。sample 文件提供样本编号和系谱。程序利用世代关系识别 F2 及其 F1 父母。

## 参数表

| 参数 | 必需 | 含义 |
| --- | --- | --- |
| `--haps` | 是 | 单染色体 haps 文件 |
| `--sample` | 是 | 对应 sample 文件 |
| `--output` | 否 | 输出目录，默认为 output |
| `--chrom` | 是 | 整数染色体编号 |
| `--min-frag-len` | 否 | 短片段翻转的 SNP 数上限，包含两端，默认为 50 |
| `--min-diff-snps` | 否 | 低信息片段翻转的亲本两条单倍型差异 SNP 数上限，默认为 10 |

## 运行示例

```shell
statstools f2trace_haplotype --haps chr10.haps --sample cohort.sample --output trace --chrom 10
```

## 输出说明

在 chr{chrom}_individuals 目录中为每个 F2 个体生成一个 Parquet 文件。字段为 F2_ID、CHR、POS、PAT_HAP 和 MAT_HAP。PAT_HAP 的 5/6 分别指 F1 父亲的第一、第二条原始单倍型。MAT_HAP 的 11/12 分别指 F1 母亲的第一、第二条原始单倍型。R 的未判定位点编码及缺失值会保留。

## 注意事项

* 默认按原 R 脚本的 3/50/10 阈值依次校正。短片段反复翻转到已出现的编码时，程序报告染色体和个体并退出。此时输出目录可能含有先前写出的部分结果。
* 计算 F1→F2 重组率时可以直接统计这些来源编码的切换。用于 LW/MIN 祖源分析前，需先按亲本和染色体把 F1 列号映射到品种祖源。
* 程序每次运行前会清理对应个体目录中的 Parquet 文件，其他类型文件保留。建议按单条染色体运行。
