from gensim.models import Word2Vec

# 加载训练好的模型
model = Word2Vec.load("../model/w2v_model.model")

# 自选8个语料高频词汇（满足5-10个要求）
test_words = ["卢旺达", "联合国", "决议", "和平", "冲突", "援助", "安全", "人道主义"]

print("========词汇相似度结果========")
for word in test_words:
    print(f"\n目标词：{word}")
    similar = model.wv.most_similar(word, topn=10)
    for w, score in similar:
        print(f"{w} 相似度：{score:.4f}")