# 人民日报知识问答

[在线预览](https://cskong-ruc.github.io/projects/news-qa/demo/) · [返回主页](https://cskong-ruc.github.io/#projects)

根据 2024 年的项目经历重新实现。给定一批新闻和一个中文问题，先用 BM25 找出最多 100 篇候选，再用 TF-IDF 余弦相似度选出最多 10 篇。离线模式显示原文摘录和来源，生成模式把问题和证据片段交给指定的对话模型。

仓库只含 12 篇原创虚构短讯和一份模拟 HTML。下载后可直接打开 [检索回放](demo/index.html)，切换四个预设问题，查看实际排名、得分与缺少证据时的提示。页面不联网。自定义问题请使用命令行。

## 获取代码

从[独立仓库](https://github.com/CSKong-ruc/news-qa)克隆项目。下文的命令均在项目根目录执行。

```sh
git clone https://github.com/CSKong-ruc/news-qa.git
cd news-qa
```

## 运行

在本目录使用 Python 3.12 创建并激活虚拟环境。仅运行离线检索和回放生成时，安装 `rank-bm25==0.2.2` 即可。爬虫和完整测试需要两项依赖。

```sh
python -m pip install -r requirements.txt
python newsqa.py "松湾图书馆夜读开放到几点？" --trace
python newsqa.py "松湾图书馆夜读有哪些配套服务？" --mode open
python newsqa.py "火星探测器何时抵达？"
python -m unittest -v
python make_demo.py
```

第一问在示例库召回 5 篇。排第一的文章说明周三、周五延长开放至晚上九点。第二问展示三条相关摘录，第三问返回材料不足。单元测试另用 120 篇合成文本验证 100 篇候选和 10 篇重排结果的上限，包括只将 10 篇提交给模型的请求构造。模拟 API 测试验证请求格式、空引用和越界编号，不评估真实模型的回答质量。

## 建立本地语料

```sh
python crawl.py --fixture --out local-demo.jsonl
python newsqa.py "图书馆开放到几点？" --data local-demo.jsonl
```

第一步通过 Scrapy 的异步入口读取本地模拟 HTML，经管道清洗、正文去重后写入 UTF-8 JSONL。请使用新文件名。也可直接提供自备数据，每行包含 `title`、`date`、`url`、`text` 四个非空字符串，格式参见 [sample.jsonl](sample.jsonl)。

如有权访问并处理相应内容，可以只采集指定日期的一个公开版面。先检查[版面及使用说明](https://paper.people.com.cn/rmrb/pc/layout/202506/01/node_01.html)与站点规则。请妥善保管本地文章，不要将其提交到仓库，也不要把未经授权的文本发送给外部接口。

```sh
python crawl.py --date 2025-06-01 --page 1 --limit 3 --out local-news.jsonl
```

爬虫开启 robots 检查，限制在同日同站的文章路径，禁用重定向和重试，单域名并发为 1，间隔 2 秒，单版最多取 30 条链接。只适配新版静态 HTML，页面结构变化、访问限制或缺失正文都可能导致采集不全。请核对输出和日志，不支持登录或绕过限制。

## 可选生成模式

仅在显式开启 `--generate` 时，程序才会将问题和重排后最多 10 篇文章的标题、日期、各自不超过 800 字符的原文片段提交给配置的 Chat Completions 兼容接口。用环境变量指定 `NEWS_ENDPOINT` 的完整地址和 `NEWS_MODEL`，远程 HTTPS 接口另需 `NEWS_API_KEY`。不要将密钥直接写进代码。下面的命令假定已有无需认证的本机模型服务，按实际服务调整地址和模型名。

```sh
export NEWS_ENDPOINT=http://127.0.0.1:8000/v1/chat/completions
export NEWS_MODEL=local-model
python newsqa.py "松湾图书馆夜读有哪些配套服务？" --mode open --generate
```

事实题要求直接回答，开放题要求区分事实与推论。模型应输出 JSON 对象，包含 `answer` 和整数列表 `sources`。程序检查引用范围，再按原始记录显示来源。空回答、无引用或编号越界时拒答。网络故障或无法解析的返回值会报错。引用编号有效并不能证明每个结论都被原文支持。

## 检索细节与局限

- 文本经 NFKC 归一化，中文取相邻双字，英文和数字按连续词切分。使用 `rank_bm25.BM25Plus(delta=0)`，以正 IDF 处理小样本库，只保留正分文档。
- 重排采用全库文档频率。每个词项的权重为 `(1 + ln tf) × (1 + ln((N + 1)/(df + 1)))`，向量归一化后取内积。余弦分数相同则保留 BM25 顺序。
- 问题去除常见疑问词后，若最佳候选余弦分数低于 0.07 或词项覆盖率低于 35%，程序直接拒答。这两个启发式阈值未在大规模真实语料上标定。语义改写、单字查询以及只有主题重合的问题可能出现漏检或误检。
- 每次运行命令都会在内存重建索引，适用于小型实验。示例数据和回放只用于说明流程，不能作为新闻事实或原项目性能指标。
