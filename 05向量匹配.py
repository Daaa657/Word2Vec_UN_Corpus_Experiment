from gensim.models import Word2Vec
import pandas as pd
import jieba
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import ast

# 加载模型与语料
model = Word2Vec.load("../model/w2v_model.model")
df = pd.read_csv("../data/分词后语料.csv", encoding="utf-8-sig")
df["seg_words"] = df["seg_words"].apply(ast.literal_eval)

# 停用词复用
stop_words = {"的", "地", "得", "了", "在", "和", "与", "是", "此", "该"}

# 生成句子均值向量
def get_sent_vec(word_list):
    valid = [w for w in word_list if w in model.wv]
    if len(valid) == 0:
        return None
    vecs = np.array([model.wv[w] for w in valid])
    return np.mean(vecs, axis=0)

# 处理目标句子
target_sent = "中华人民共和国中央人民政府今天成立了。"
target_cut = jieba.lcut(target_sent)
target_words = [w for w in target_cut if w not in stop_words and len(w)>=2]
target_vec = get_sent_vec(target_words)

# 遍历全部句子计算相似度
sim_result = []
for idx, row in df.iterrows():
    words = row["seg_words"]
    s_vec = get_sent_vec(words)
    if s_vec is None:
        continue
    sim = cosine_similarity(target_vec.reshape(1,-1), s_vec.reshape(1,-1))[0][0]
    sim_result.append( (row["raw_text"], sim) )

# 排序取前10最相似
sim_result.sort(key=lambda x:x[1], reverse=True)
top10 = sim_result[:10]

print("====与目标句子最相似文本TOP10====")
# 修复报错行：增加括号包裹(text, score)
for i, (text, score) in enumerate(top10, 1):
    print(f"{i} 相似度：{score:.4f} 句子：{text}")

# 保存结果到result文件夹
out_df = pd.DataFrame(top10, columns=["句子","相似度"])
out_df.to_excel("../result/句子相似度结果.xlsx", index=False)