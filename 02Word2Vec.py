from gensim.models import Word2Vec
import pandas as pd

# 读取预处理分词数据
df = pd.read_csv("../data/分词后语料.csv", encoding="utf-8-sig")
# 字符串转回列表
import ast
df["seg_words"] = df["seg_words"].apply(ast.literal_eval)
sentences = df["seg_words"].tolist()

# =================可修改调参区域（实验重点记录）================
vector_size = 100   # 词向量维度
window = 5          # 上下文窗口
min_count = 5       # 最低出现频次
sg = 1              # 1=Skip-gram 适合小众专业词汇；0=CBOW
epochs = 10
# ==============================================================

# 训练模型
model = Word2Vec(
    sentences=sentences,
    vector_size=vector_size,
    window=window,
    min_count=min_count,
    sg=sg,
    epochs=epochs,
    workers=4
)

# 保存模型到model文件夹
model.save("../model/w2v_model.model")
print(f"训练结束，词汇总数：{len(model.wv)}")