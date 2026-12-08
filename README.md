# blog-rag

给自己的博客做检索增强问答（RAG）——**纯本地、零索引文件、单脚本**。

对 [bayshier.github.io/GYZApp](https://bayshier.github.io/GYZApp/) 的全部博客文章做语义检索：每次运行现场提取正文、按 h2 章节切块、bge-small-zh 嵌入，余弦 Top-K 输出片段 JSON（供任意 LLM 拼接 Prompt 生成带引用回答）。

## 用法

```bash
pip install fastembed numpy          # 唯一依赖（ONNX 本地推理，无 torch）
python3 rag_ask.py "怎么解决蒲公英上传时的验证码拦截"
```

- stderr 输出检索过程（命中文章/章节/相似度）
- stdout 输出 Top-K 片段 JSON（含原文 URL），供上层拼接 Prompt 或人工阅读

## 设计决策

- **按 h2 章节切块**，而非固定字数滑窗——技术文章的章节本来就是天然语义单元；
- **16 篇 / 142 chunks 不需要向量库**：numpy 暴力余弦毫秒级出结果，Milvus/FAISS 是规模上百倍之后的事；
- **无索引文件**：语料只有十几篇，每次现场嵌入几秒跑完，省掉索引持久化与失效问题；
- **检索与生成分离**：本脚本零网络请求、离线可跑；生成层接任意 chat API，回答强制带引用。

## 已知弱点

语义重叠的新旧章节会互相竞争（新章节可能被老文章压住）——下一步补 reranker 与时间加权。

## 相关

- 博客原文：《我给自己的博客做了个 RAG》（bayshier.github.io/GYZApp/blog-blog-rag.html）
- Harness Engineering（Kotlin 多 Agent 参考实现）：github.com/bayshier/harness-engineering
