<div align="center">

[English](README.en.md) | 简体中文

<img alt="image" src="./static/img/STATStools_mark.png" style="width: 200px;" />​

<img src="./static/img/ApacheArrow.png" alt="Apache Arrow" style="width: 250px; height: 54px;">

</div>

<div align="center">
<a href="https://scholar.google.com/citations?user=zfonu1kAAAAJ&hl=en">
  <img src="./static/img/googlecholar.svg" alt="Google Scholar" width="20" />
</a>
<a href="https://orcid.org/0009-0003-2969-0551">
  <img src="./static/img/orcid.svg" alt="Google Scholar" width="20" />
</a>
<a href="https://github.com/HuTaoJiaZiAckerman">
  <img src="./static/img/github.svg" alt="Google Scholar" width="20" />
</a>
</div>

## 待办事项
>English version README is not comleted.
>

## 1 工具说明

首先查看工具列表：`statstools -h`，专为科学计算设计，全面处理 `AppchrArrow` 数据格式的工具包，支持:

>1、`F0-F1-F2` 三世代群体定相后芯片数据的祖源传递路径解析；  
>2、 单窗口划分、与表型的聚合计算；  
>3、 双窗口聚合、与表型的聚合计算；  
>4、 单、双窗口杂交效应的定量计算；  
>5、 sex-specific 重组率的计算；  
>6、 parental-of-origin 杂交效应的计算；  
>7、 杂交效应（表型、群体大小）的方差、可重复性（R=组间方差/组内方差）计算；  
>8、 附加：数据的按列合并，添加固定值列，修改字段名等等小工具；  

举个例子：这个工具可以查看parquet格式的文件：`statstools show_parquet -i stat.parquet -n 10`

<img alt="image" src="./static/img/statstools_show_parquet-h.png" style="width: 849px;" />​

## 2. 安装说明

* 首先克隆本项目到本地：
* 其次创建conda环境；
* 然后进入文件夹安装软件。
```shell
git clone git@github.com:HuTaoJiaZiAckerman/STATStools.git
cd STATStools
conda create -n statstools python=3.10 -y
conda activate statstools
python -m pip install --upgrade pip
python -m pip install -e .
```
项目依赖由 `pyproject.toml` 统一管理。执行 `python -m pip install -e .` 时会自动安装全部运行依赖。



查看说明书：
`statstools -h`

## 3. 帮助页面

请查看[本地工具文档](docs/README.md)。GitHub Wiki 只保留文档导航。

## 4. 联系我
`xueshengcaominghao@163.com` 或者 `caominghao@kiz.mail.ac.cn` 。