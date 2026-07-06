from gensim.models import Word2Vec
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

model = Word2Vec.load("../model/w2v_model.model")

def analogy(model, A, B, C, top=5):
    try:
        # 判断词汇是否存在
        miss = []
        if A not in model.wv:
            miss.append(A)
        if B not in model.wv:
            miss.append(B)
        if C not in model.wv:
            miss.append(C)
        if len(miss) > 0:
            return f"缺失词汇：{miss}"
        target_vec = model.wv[A] - model.wv[B] + model.wv[C]
        res = []
        for w in model.wv.index_to_key:
            if w in [A,B,C]:
                continue
            sim = cosine_similarity(target_vec.reshape(1,-1), model.wv[w].reshape(1,-1))[0][0]
            res.append((w, sim))
        res.sort(key=lambda x:x[1], reverse=True)
        return res[:top]
    except Exception as e:
        return f"计算异常：{str(e)}"

# 4组类比组合（适配联合国语料）
print("====词语类比实验====")
# 组合1：总统-男性+女性
print("\n1. 总统 - 男性 + 女性")
print(analogy(model, "总统", "男性", "女性"))

# 组合2：战争-暴力+和平
print("\n2. 战争 - 暴力 + 和平")
print(analogy(model, "战争", "暴力", "和平"))  

# 组合3：国内-本国+国际
print("\n3. 国内 - 本国 + 国际")
print(analogy(model, "国内", "本国", "国际"))  

# 组合4：难民 - 个人 + 国家
print("\n4. 难民 - 个人 + 国家")
print(analogy(model, "难民", "个人", "国家"))  