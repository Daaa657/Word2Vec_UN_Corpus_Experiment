# Word2Vec_UN_Corpus_Experiment
基于Gensim Word2Vec(Skip-Gram)实现联合国中文分词词嵌入完整实验
## 功能清单
1. 文本预处理：清洗、去停用词、无效文本过滤
2. Word2Vec词向量训练，输出本地模型文件
3. 词语相似度查询，获取Top10近义词
4. A-B+C 向量语义类比计算
5. 全文句向量余弦相似度检索

## 运行环境
Python 3.13
依赖：gensim, pandas, jieba, re, openpyxl

## 文件执行顺序
01数据预处理.py → 02Word2Vec.py → 03相似度测试.py → 04类比推理模型.py → 05向量匹配.py

## 数据说明
本仓库不上传原始数据集与超大分词语料，执行01数据预处理.py可自行生成`data/分词后语料.csv`；
训练生成的`model/`词向量文件本地保存，无需提交至仓库。

## 训练参数
vector_size=100
window=5
min_count=5
sg=1（Skip-Gram模式）
epochs=10
workers=4
