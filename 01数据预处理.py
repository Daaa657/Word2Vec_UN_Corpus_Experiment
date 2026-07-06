import pandas as pd
import jieba
import re

# 1.读取原始语料（已修正相对路径../）
df = pd.read_csv("../data/corpus.csv", encoding="gbk")
df["raw_text"] = df.iloc[:,0].astype(str)
# 去除空行（修复strip报错，加上.str）
df = df[df["raw_text"].str.strip() != ""].reset_index(drop=True)
print(f"原始文本数量：{len(df)}")

# 停用词（包含的地得，实验要求测试去除效果）
stop_words = {"的", "地", "得", "了", "在", "和", "与", "是", "此", "该", "这", "那", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "个", "各", "均", "将", "已", "可", "有", "无", "不", "亦", "及", "以", "于", "为", "则", "应", "并", "而"}

# 清洗文本：只保留中文
def clean_content(text):
    text = re.sub(r"[^\u4e00-\u9fa5]", "", text)
    return text.strip()

# 分词+过滤停用词
def seg_sentence(text):
    clean_txt = clean_content(text)
    word_list = jieba.lcut(clean_txt)
    # 过滤停用词、单字
    words = [w for w in word_list if w not in stop_words and len(w) >= 2]
    return words

# 批量处理全部文本
df["seg_words"] = df["raw_text"].apply(seg_sentence)
# 删除分词后空白数据
df = df[df["seg_words"].apply(len) > 0]
print(f"预处理完成，有效文本：{len(df)}")
print("分词示例：", df["seg_words"][0])

# 保存预处理文件到data（路径同步修改为../data）
df.to_csv("../data/分词后语料.csv", encoding="utf-8-sig", index=False)